#!/usr/bin/env python3
"""Recalculate Axel's tables and loss plots using only the Python standard library."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
DATA = HERE / "results"
TASKS = {
    "resnet50": ("ResNet-50 / CIFAR-10", ("adamw", "sgd"), 128, "images", 3, "dev15"),
    "qwen4": ("Qwen4 1B / FineWeb", ("adamw", "muon"), 1024, "tokens", 1, "dev14"),
}
LABELS = {"adamw": "AdamW", "sgd": "SGD", "muon": "Muon"}
STEPS, WARMUP = 32, 5


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    with path.open(encoding="utf-8") as stream:
        rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]
    require(len(rows) == STEPS, f"{path}: expected {STEPS} rows")
    for i, row in enumerate(rows, 1):
        require(i == row["step"] and all(map(math.isfinite, row.values())), f"{path} step {i}")
        require(min(row[k] for k in ("grad_norm", "train_ms", "learning_rate")) > 0, f"{path} step {i}")
        if "index_kl" in row:
            expected = row["cross_entropy"] + .01 * row["index_kl"]
            require(abs(expected - row["loss"]) < 1e-10, f"{path} objective at {i}")
            require(row["with_data_wait_ms"] >= row["train_ms"], f"{path} timing at {i}")
    return rows


def signature(rows):
    return [(r["loss"], r["grad_norm"], r["learning_rate"]) for r in rows]


def collect(task, optimizer):
    _, _, units, _, repeats, prev = TASKS[task]
    folder = DATA / task / optimizer
    runs = [load(folder / f"b70-{n}.csv") for n in range(1, repeats + 1)]
    old = load(folder / f"b70-{prev}.csv")
    ref = load(folder / "rtx4090.csv")
    for run in runs:
        require(signature(run) == signature(old), f"Axel replay mismatch in {folder}")
    for x, y in zip(runs[0], ref):
        require(math.isclose(x["learning_rate"], y["learning_rate"], rel_tol=1e-6),
                f"Learning rate mismatch in {folder}")
    # Pool times across runs before taking the reciprocal.
    def speed(parts, column="train_ms"):
        return units * 1000 / mean(r[column] for rows in parts for r in rows[WARMUP:])

    a = [r["loss"] for r in runs[0]]
    b = [r["loss"] for r in ref]
    diff = [x - y for x, y in zip(a, b)]
    result = dict(a=a, b=b, diff=diff, mae=mean(map(abs, diff)), peak=max(map(abs, diff)),
                  native=speed(runs), ref=speed([ref]), old=speed([old]),
                  runs=[speed([r]) for r in runs])
    if task == "resnet50":
        result["xpu"] = speed([load(folder / "b70-pytorch.csv")])
    else:
        result["wall"] = speed([ref], "with_data_wait_ms")
    return result


def summary(results):
    out = ["# Recorded training runs", "",
           "Rates use steps 6–32. Loss differences use all 32 steps. "
           "Each link opens the step records for that configuration.", ""]
    for task, (title, opts, _, unit, _, prev) in TASKS.items():
        out += [f"## {title}", "",
                f"Throughput in {unit}/s. The ratio divides Axel on B70 by the RTX 4090 reference.", "",
                "| Optimizer | B70 dev.17 | RTX 4090 | Ratio | Individual B70 runs |",
                "|:--|--:|--:|--:|--:|"]
        for opt in opts:
            r = results[task][opt]
            rates = " · ".join(f"{v:,.2f}" for v in r["runs"])
            out.append(f"| [{LABELS[opt]}]({task}/{opt}/) | {r['native']:,.2f} | {r['ref']:,.2f} | "
                       f"{100 * r['native'] / r['ref']:.2f}% | {rates} |")
        out += ["", "| Optimizer | B70 final loss | RTX final loss | Mean absolute gap | Max absolute gap |",
                "|:--|--:|--:|--:|--:|"]
        for opt in opts:
            r = results[task][opt]
            out.append(f"| {LABELS[opt]} | {r['a'][-1]:.6f} | {r['b'][-1]:.6f} | "
                       f"{r['mae']:.6f} | {r['peak']:.6f} |")
        out += ["", f"![Per-step loss and signed difference for {title}]({task}.svg)", "",
                f"All dev.17 trials match B70 dev.{prev[3:]} on every logged loss, gradient norm and learning rate.", ""]
        if task == "resnet50":
            out += ["| Optimizer | B70 dev.15 | B70 PyTorch XPU | B70 dev.17 |",
                    "|:--|--:|--:|--:|"]
            for opt in opts:
                r = results[task][opt]
                out.append(f"| {LABELS[opt]} | {r['old']:,.2f} | {r['xpu']:,.2f} | {r['native']:,.2f} |")
        else:
            rates = ", ".join(f"{LABELS[o]} {results[task][o]['wall']:,.2f}" for o in opts)
            out += [f"The older RTX timer included input wait ({rates} tokens/s). "
                    "The table above uses training time on both devices."]
        out.append("")
    out += ["[Protocol and interpretation](../README.md)", ""]
    return "\n".join(out)


def plot(task, series):
    """Every vertex is a measured step, with an independent zero-centered gap scale."""
    title, opts, *_ = TASKS[task]
    scales = {
        ("resnet50", "adamw"): (1.8, 3.8, .7),
        ("resnet50", "sgd"): (2.3, 2.9, .3),
        ("qwen4", "adamw"): (5, 13, .012),
        ("qwen4", "muon"): (9, 13, .005),
    }
    mint, gold, white, muted, grid = "#62f2ce", "#ffb65e", "#f2f6ff", "#b7c6e3", "#2a3c59"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="588" viewBox="0 0 1200 588" '
           'role="img" aria-labelledby="title description">',
           f'<title id="title">{title} · training loss</title>',
           '<desc id="description">All 32 training steps. Solid mint shows Axel on B70. '
           'Dashed orange shows RTX 4090. Lower panels subtract RTX loss from B70 loss.</desc>',
           '<rect width="1200" height="588" rx="18" fill="#0c162b"/>',
           '<g font-family="DejaVu Sans,Arial,sans-serif" fill="#f2f6ff">']

    def text(x, y, label, size=16, fill=muted, weight=400, anchor="start"):
        svg.append(f'<text x="{x:g}" y="{y:g}" text-anchor="{anchor}" font-size="{size}" '
                   f'font-weight="{weight}" fill="{fill}">{escape(str(label))}</text>')

    def line(x1, y1, x2, y2, color=grid, width=1, dash="none"):
        svg.append(f'<line x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" stroke="{color}" '
                   f'stroke-width="{width}" stroke-dasharray="{dash}"/>')

    text(36, 48, title, 26, white, 700)
    text(36, 78, "Training loss   /   32 steps   /   no smoothing", 17)
    for x, name, color, dash in [(703, "B70 · Axel", mint, "none"), (932, "RTX 4090", gold, "8 5")]:
        line(x, 45, x + 48, 45, color, 3.5, dash)
        text(x + 61, 51, name, 18, white, 600)
    line(36, 99, 1164, 99)
    for index, opt in enumerate(opts):
        data = series[opt]
        lo, hi, bound = scales[task, opt]
        require(min(data["a"] + data["b"]) >= lo and max(data["a"] + data["b"]) <= hi
                and data["peak"] <= bound, f"Plot limits for {opt} need updating")
        left = 95 + index * 585
        width = 478
        right = left + width
        x = lambda i: left + i * width / (STEPS - 1)
        y = lambda value: 345 - 177 * (value - lo) / (hi - lo)
        gap = lambda value: 459 - 48 * value / bound
        text(left, 136, LABELS[opt], 22, white, 700)
        text(right, 135, f"Mean |gap|  {data['mae']:.5f}", 16, muted, 400, "end")
        for j in range(5):
            value = lo + j * (hi - lo) / 4
            line(left, y(value), right, y(value))
            text(left - 14, y(value) + 5, f"{value:g}", anchor="end")
        for i in (0, 7, 15, 23, 31):
            line(x(i), 168, x(i), 345)
            line(x(i), 411, x(i), 507)
            text(x(i), 539, i + 1, anchor="middle")
        for key, color, dash in [("a", mint, "none"), ("b", gold, "7 5")]:
            pts = " ".join(f"{x(i):.2f},{y(v):.2f}" for i, v in enumerate(data[key]))
            svg.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="3.2" '
                       f'stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="{dash}"/>')
        text(left, 386, "Loss gap   /   B70 − RTX 4090", 17, white, 600)
        for value in (bound, 0, -bound):
            line(left, gap(value), right, gap(value), "#849abb" if value == 0 else grid)
            text(left - 14, gap(value) + 5, f"{value:+g}" if value else "0", 15, anchor="end")
        for i, value in enumerate(data["diff"]):
            line(x(i), 459, x(i), gap(value), mint if value >= 0 else gold, 7)
        text(left + width / 2, 568, "Training step", anchor="middle")
    return "\n".join(svg + ["</g></svg>", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if committed reports are out of date")
    args = parser.parse_args()
    results = {t: {o: collect(t, o) for o in vals[1]} for t, vals in TASKS.items()}
    artifacts = {"README.md": summary(results)}
    for task, series in results.items():
        artifacts[task + ".svg"] = plot(task, series)
    for name, text in artifacts.items():
        path = DATA / name
        if args.check:
            require(path.read_bytes() == text.encode("utf-8"), f"{path} is out of date")
        else:
            path.write_bytes(text.encode("utf-8"))
    print("Checked all measured steps, optimizer schedules and native replay traces.")


if __name__ == "__main__":
    main()
