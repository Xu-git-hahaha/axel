#!/usr/bin/env python3
"""Run one 32-step Axel training benchmark. CSV to stdout, metadata to stderr."""
import argparse
import csv
import hashlib
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
STEPS = 32
SKIP = 5
RECIPES = {
    "resnet50": ("resnet50", ("adamw", "sgd"), 128, "images",
                 "cee916563c9f80d84e3cc88e17fdc0941787f1244f00a67874d45b261883ada5"),
    "qwen4": ("pretrain", ("adamw", "muon"), 1024, "tokens",
              "317ddba10a98ec0cd46bc0853a87078cbc8dec7c7b6e717e712f1c2693340293"),
}


def parse(stdout, steps):
    rows = []
    for line in stdout.splitlines():
        fields = line.split()
        if not fields or not fields[0].isdigit():
            continue
        if len(fields) != 5 or int(fields[0]) != len(rows) + 1:
            raise ValueError("Unexpected step sequence")
        loss, norm, lr, elapsed = map(float, fields[1:])
        if not all(map(math.isfinite, (loss, norm, lr, elapsed))) or min(norm, lr, elapsed) <= 0:
            raise ValueError(f"Invalid metrics at step {fields[0]}")
        rows.append(fields)
    if len(rows) != steps:
        raise ValueError(f"Expected {steps} steps, got {len(rows)}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=RECIPES)
    parser.add_argument("optimizer", choices=["adamw", "sgd", "muon"])
    parser.add_argument("data", type=Path, help="CIFAR binary batch or little-endian int32 token stream")
    parser.add_argument("--steps", type=int, default=STEPS, help="Number of training steps (default: 32)")
    parser.add_argument("--initial", help="FP32 initialization file or '-' for a pipe. Default: C++ seed 42")
    args = parser.parse_args()
    if args.steps <= SKIP:
        parser.error(f"--steps must exceed warmup ({SKIP})")
    program, methods, units, unit, expected = RECIPES[args.task]
    if args.optimizer not in methods:
        parser.error(f"{args.task} supports {', '.join(methods)}")
    exe = ROOT / "build" / program
    if not exe.is_file():
        parser.error("Run bash build.sh at the project root first.")
    data = args.data.resolve(strict=True)
    vision = args.task == "resnet50"
    count = 3073 * 10000 if vision else 4 * (args.steps * units + 1)
    cmd = [str(exe), args.optimizer]
    if vision:
        cmd.extend([str(data), str(args.steps), str(units)])
    else:
        cmd.append(str(args.steps))
    with data.open("rb") as source:
        digest = hashlib.sha256(source.read(count)).hexdigest()
        source.seek(0)
        print("Input SHA-256:", digest, file=sys.stderr)
        if args.steps == STEPS and digest != expected:
            print("Input differs from the published fixture.", file=sys.stderr)
        inherited = ()
        if args.initial == "-":
            inherited = (os.dup(sys.stdin.fileno()),)
            cmd.append(f"/proc/self/fd/{inherited[0]}")
        elif args.initial:
            cmd.append(str(Path(args.initial).resolve(strict=True)))
        print("Initialization:", "external FP32" if args.initial else "C++ seed 42", file=sys.stderr)
        try:
            result = subprocess.run(cmd, cwd=ROOT, stdin=subprocess.DEVNULL if vision else source,
                                    stdout=subprocess.PIPE, text=True, pass_fds=inherited, check=True)
        finally:
            for fd in inherited:
                os.close(fd)
    rows = parse(result.stdout, args.steps)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["step", "loss", "grad_norm", "learning_rate", "train_ms"])
    writer.writerows(rows)
    timed = rows[SKIP:]
    ms = sum(float(row[-1]) for row in timed) / len(timed)
    print(f"{args.task} {args.optimizer}  steps {SKIP + 1}–{args.steps}  {ms:.4f} ms/step  "
          f"{units * 1000 / ms:.2f} {unit}/s", file=sys.stderr)


if __name__ == "__main__":
    main()
