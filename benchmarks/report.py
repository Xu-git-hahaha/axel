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
    "resnet50": ("ResNet-50 / CIFAR-10", ("adamw", "sgd"), 128, "images", 3),
    "qwen4": ("Qwen4 1B / FineWeb", ("adamw", "muon"), 1024, "tokens", 1),
}
LABELS = {"adamw": "AdamW", "sgd": "SGD", "muon": "Muon"}
STEPS, LONG_STEPS, WARMUP = 32, 1024, 5


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path, expected_steps=STEPS):
    with path.open(encoding="utf-8") as stream:
        rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]
    require(len(rows) == expected_steps, f"{path}: expected {expected_steps} rows")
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
    _, _, units, _, repeats = TASKS[task]
    folder = DATA / task / optimizer
    runs = [load(folder / f"b70-{n}.csv") for n in range(1, repeats + 1)]
    long_run = load(folder / "b70-1024.csv", LONG_STEPS)
    ref = load(folder / "rtx4090.csv")
    for run in runs[1:]:
        require(signature(run) == signature(runs[0]), f"Axel replay mismatch in {folder}")
    require(signature(long_run[:STEPS]) == signature(runs[0]),
            f"1024-step prefix mismatch in {folder}")
    for x, y in zip(runs[0], ref):
        require(math.isclose(x["learning_rate"], y["learning_rate"], rel_tol=1e-6),
                f"Learning rate mismatch in {folder}")

    # Pool times across runs before taking the reciprocal.
    def speed(parts, column="train_ms"):
        return units * 1000 / mean(r[column] for rows in parts for r in rows[WARMUP:])

    a = [r["loss"] for r in runs[0]]
    b = [r["loss"] for r in ref]
    long_losses = [r["loss"] for r in long_run]
    long_ms = mean(r["train_ms"] for r in long_run[WARMUP:])
    diff = [x - y for x, y in zip(a, b)]
    result = dict(a=a, b=b, diff=diff, mae=mean(map(abs, diff)), peak=max(map(abs, diff)),
                  native=speed(runs), ref=speed([ref]),
                  runs=[speed([r]) for r in runs],
                  long_losses=long_losses, long_ms=long_ms, long_speed=speed([long_run]))
    if task == "resnet50":
        result["xpu"] = speed([load(folder / "b70-pytorch.csv")])
    else:
        result["wall"] = speed([ref], "with_data_wait_ms")
    return result


def summary(results):
    out = ["# Recorded training runs", "",
           "32-step cross-device comparisons use steps 6–32. "
           "1,024-step sustained B70 runs use steps 6–1,024. "
           "Each link opens the step records for that configuration.", "",
           "## 1,024-step sustained B70 runs", "",
           "| Workload | Optimizer | Sustained rate (steps 6–1,024) | Mean step | Step 1 loss | Step 512 loss | Step 1,024 loss |",
           "|:--|:--|--:|--:|--:|--:|--:|"]
    for task, (title, opts, _, unit, _) in TASKS.items():
        for opt in opts:
            r = results[task][opt]
            ll = r["long_losses"]
            out.append(f"| {title} | [{LABELS[opt]}]({task}/{opt}/b70-1024.csv) | "
                       f"{r['long_speed']:,.2f} {unit}/s | {r['long_ms']:.2f} ms | "
                       f"{ll[0]:.6f} | {ll[511]:.6f} | {ll[-1]:.6f} |")
    out += ["", "![1,024-step sustained training loss on B70](long1024.svg)", ""]
    for task, (title, opts, _, unit, repeats) in TASKS.items():
        out += [f"## {title} (32-step reference window)", "",
                f"Throughput in {unit}/s. The ratio divides Axel 1.1 on B70 by the RTX 4090 reference.", "",
                "| Optimizer | B70 · Axel 1.1 | RTX 4090 | Ratio | Individual B70 runs |",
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
        out += ["", f"![Per-step loss and signed difference for {title}]({task}.svg)", ""]
        if repeats > 1:
            out += ["All repeated B70 trials and the 1,024-step trace prefix match on every logged loss, gradient norm and learning rate.", ""]
        if task == "resnet50":
            out += ["| Optimizer | B70 PyTorch XPU | B70 · Axel 1.1 |",
                    "|:--|--:|--:|"]
            for opt in opts:
                r = results[task][opt]
                out.append(f"| {LABELS[opt]} | {r['xpu']:,.2f} | {r['native']:,.2f} |")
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
    blue, orange = "#003F88", "#C6530B"
    ink, muted, grid = "#18202B", "#475569", "#DCE3EB"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="588" viewBox="0 0 1200 588" '
           'role="img" aria-labelledby="title description">',
           f'<title id="title">{title} · training loss</title>',
           '<desc id="description">All 32 training steps. Solid blue shows Axel on B70. '
           'Dashed orange shows RTX 4090. Lower panels subtract RTX loss from B70 loss.</desc>',
           '<rect width="1200" height="588" rx="18" fill="#FFFFFF"/>',
           '<g font-family="DejaVu Sans,Arial,sans-serif">']

    def text(x, y, label, size=16, fill=muted, weight=400, anchor="start"):
        svg.append(f'<text x="{x:g}" y="{y:g}" text-anchor="{anchor}" font-size="{size}" '
                   f'font-weight="{weight}" fill="{fill}">{escape(str(label))}</text>')

    def line(x1, y1, x2, y2, color=grid, width=1, dash="none"):
        svg.append(f'<line x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" stroke="{color}" '
                   f'stroke-width="{width}" stroke-dasharray="{dash}"/>')

    text(36, 48, title, 26, ink, 700)
    text(36, 78, "Training loss   /   32 steps   /   no smoothing", 17)
    for x, name, color, dash in [(703, "B70 · Axel", blue, "none"), (932, "RTX 4090", orange, "8 5")]:
        line(x, 45, x + 48, 45, color, 3.5, dash)
        text(x + 61, 51, name, 18, ink, 600)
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
        text(left, 136, LABELS[opt], 22, ink, 700)
        text(right, 135, f"Mean |gap|  {data['mae']:.5f}", 16, muted, 400, "end")
        for j in range(5):
            value = lo + j * (hi - lo) / 4
            line(left, y(value), right, y(value))
            text(left - 14, y(value) + 5, f"{value:g}", anchor="end")
        for i in (0, 7, 15, 23, 31):
            line(x(i), 168, x(i), 345)
            line(x(i), 411, x(i), 507)
            text(x(i), 539, i + 1, anchor="middle")
        for key, color, dash in [("a", blue, "none"), ("b", orange, "7 5")]:
            pts = " ".join(f"{x(i):.2f},{y(v):.2f}" for i, v in enumerate(data[key]))
            svg.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="3.2" '
                       f'stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="{dash}"/>')
        text(left, 386, "Loss gap   /   B70 − RTX 4090", 17, ink, 600)
        for value in (bound, 0, -bound):
            line(left, gap(value), right, gap(value), "#8494A7" if value == 0 else grid)
            text(left - 14, gap(value) + 5, f"{value:+g}" if value else "0", 15, anchor="end")
        for i, value in enumerate(data["diff"]):
            line(x(i), 459, x(i), gap(value), blue if value >= 0 else orange, 7)
        text(left + width / 2, 568, "Training step", anchor="middle")
    return "\n".join(svg + ["</g></svg>", ""])


def plot_long(results):
    """Plot all 1,024 measured steps on B70 for ResNet-50 and Qwen4 1B."""
    blue, teal = "#003F88", "#0F766E"
    ink, muted, grid = "#18202B", "#475569", "#DCE3EB"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="460" viewBox="0 0 1200 460" '
           'role="img" aria-labelledby="title description">',
           '<title id="title">Intel Arc Pro B70 · 1,024-step sustained training loss</title>',
           '<desc id="description">All 1,024 training steps on B70 for ResNet-50 / CIFAR-10 '
           'and Qwen4 1B / FineWeb without smoothing.</desc>',
           '<rect width="1200" height="460" rx="18" fill="#FFFFFF"/>',
           '<g font-family="DejaVu Sans,Arial,sans-serif">']

    def text(x, y, label, size=16, fill=muted, weight=400, anchor="start"):
        svg.append(f'<text x="{x:g}" y="{y:g}" text-anchor="{anchor}" font-size="{size}" '
                   f'font-weight="{weight}" fill="{fill}">{escape(str(label))}</text>')

    def line(x1, y1, x2, y2, color=grid, width=1):
        svg.append(f'<line x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" stroke="{color}" '
                   f'stroke-width="{width}"/>')

    text(36, 48, "Intel Arc Pro B70 · 1,024-step sustained training", 26, ink, 700)
    text(36, 78, "All 1,024 steps   /   Axel 1.1   /   no smoothing", 17)
    line(36, 99, 1164, 99)

    panels = [
        ("resnet50", "ResNet-50 / CIFAR-10", 0.0, 4.0, (("adamw", blue), ("sgd", teal))),
        ("qwen4", "Qwen4 1B / FineWeb", 5.0, 13.0, (("adamw", blue), ("muon", teal))),
    ]
    for idx, (task, title, lo, hi, pairs) in enumerate(panels):
        left = 95 + idx * 585
        width = 478
        right = left + width
        x = lambda i: left + i * width / (LONG_STEPS - 1)
        y = lambda value: 380 - 216 * (value - lo) / (hi - lo)
        text(left, 134, title, 21, ink, 700)
        for lx, (opt, color) in enumerate(pairs):
            ox = right - (len(pairs) - lx) * 118
            line(ox, 128, ox + 26, 128, color, 3.2)
            text(ox + 34, 133, LABELS[opt], 15, ink, 600)
        for j in range(5):
            val = lo + j * (hi - lo) / 4
            line(left, y(val), right, y(val))
            text(left - 14, y(val) + 5, f"{val:g}", anchor="end")
        for i in (0, 255, 511, 767, 1023):
            line(x(i), 164, x(i), 380)
            text(x(i), 408, i + 1, anchor="middle")
        for opt, color in pairs:
            vals = results[task][opt]["long_losses"]
            require(min(vals) >= lo and max(vals) <= hi, f"1024-step plot bounds exceeded for {task} {opt}")
            pts = " ".join(f"{x(i):.2f},{y(v):.2f}" for i, v in enumerate(vals))
            svg.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.0" '
                       f'stroke-linecap="round" stroke-linejoin="round"/>')
        text(left + width / 2, 438, "Training step", anchor="middle")
    return "\n".join(svg + ["</g></svg>", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if committed reports are out of date")
    args = parser.parse_args()
    results = {t: {o: collect(t, o) for o in vals[1]} for t, vals in TASKS.items()}
    artifacts = {"README.md": summary(results), "long1024.svg": plot_long(results)}
    for task, series in results.items():
        artifacts[task + ".svg"] = plot(task, series)
    for name, text in artifacts.items():
        path = DATA / name
        if args.check:
            require(path.read_bytes() == text.encode("utf-8"), f"{path} is out of date")
        else:
            path.write_bytes(text.encode("utf-8"))
    print("Checked all measured steps, optimizer schedules and Axel replay traces.")


if __name__ == "__main__":
    main()
