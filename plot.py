"""Plot the checkpoint-sweep results from results/metrics.csv.

Uses matplotlib when available; otherwise falls back to self-contained SVG
charts written by a tiny built-in renderer, so the experiment never depends
on a plotting library being installed.

Outputs (results/plots/):
    kurtosis_vs_layer.{png,svg}   crystallization curves across depth
    metrics_vs_step.{png,svg}     each metric against training step
    crystallization_vs_loss.{png,svg}  metrics against held-out loss
    summary.md                    machine-readable table
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import experiment_config as cfg


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model",
        choices=sorted(cfg.MODELS),
        default=cfg.DEFAULT_MODEL,
        help="which checkpointed model's results to plot",
    )
    return p.parse_args()


def read_rows() -> list[dict]:
    with cfg.metrics_csv().open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def step_key(row: dict) -> int | str:
    s = row.get("step", "")
    try:
        return int(s)
    except (TypeError, ValueError):
        return s


def numeric(row: dict, key: str) -> float:
    try:
        return float(row.get(key))
    except (TypeError, ValueError):
        return float("nan")


def load_curves() -> dict[str, dict[str, dict[str, float]]]:
    out: dict[str, dict[str, dict[str, float]]] = {}
    for path in sorted(cfg.curves_dir().glob("*.json")):
        out[path.stem] = json.loads(path.read_text(encoding="utf-8"))
    return out


def curve_signal(curve: dict[str, dict[str, float]], key: str, control_key: str) -> list[tuple[int, float]]:
    pts = []
    for layer in sorted(curve, key=int):
        pts.append((int(layer), curve[layer][key] - curve[layer][control_key]))
    return pts


# ---------------------------------------------------------------------------
# Minimal SVG fallback renderer
# ---------------------------------------------------------------------------

PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
           "#e377c2", "#7f7f7f", "#bcbd22", "#17becf", "#393b79", "#ff9896"]


def _fmt(v: float) -> str:
    if abs(v) < 1e-3 or abs(v) >= 1e5:
        return f"{v:.1e}"
    return f"{v:.3f}"


def _tick_range(lo: float, hi: float, n: int = 6):
    if not math.isfinite(lo) or not math.isfinite(hi) or hi <= lo:
        return [0.0]
    step = (hi - lo) / n
    return [lo + step * i for i in range(n + 1)]


def svg_plot(
    path: Path,
    *,
    title: str,
    xlabel: str,
    ylabel: str,
    series: list[tuple[str, list[tuple[float, float]]]],
    logx: bool = False,
    scatter: bool = False,
    annotate: dict[tuple[float, float], str] | None = None,
) -> None:
    W, H, L, R, T, B = 960, 520, 70, 30, 40, 50
    xs = [x for _, s in series for x, _ in s]
    ys = [y for _, s in series for _, y in s]
    if logx:
        xs = [x for x in xs if x > 0]
    xlo, xhi = (min(xs), max(xs)) if xs else (0.0, 1.0)
    ylo, yhi = (min(ys), max(ys)) if ys else (0.0, 1.0)
    if yhi - ylo < 1e-9:
        yhi = ylo + 1.0
    pad = (yhi - ylo) * 0.08
    ylo, yhi = ylo - pad, yhi + pad

    if logx:
        a, b = math.log10(xlo), math.log10(xhi)
        if b - a < 1e-9:
            b = a + 1.0

        def X(x: float) -> float:
            v = math.log10(max(x, xlo))  # step0 (x=0) plots at the left edge
            return L + (v - a) / (b - a) * (W - L - R)
    else:
        denom = xhi - xlo if xhi > xlo else 1.0

        def X(x: float) -> float:
            return L + (x - xlo) / denom * (W - L - R)

    def Y(y: float) -> float:
        return H - B - (y - ylo) / (yhi - ylo) * (H - T - B)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}">',
        f'<rect width="{W}" height="{H}" fill="white"/>',
        f'<text x="{W / 2}" y="22" text-anchor="middle" font-size="16" '
        f'font-family="sans-serif">{title}</text>',
        f'<text x="{W / 2}" y="{H - 10}" text-anchor="middle" font-size="13" '
        f'font-family="sans-serif">{xlabel}</text>',
        f'<text x="16" y="{H / 2}" text-anchor="middle" font-size="13" '
        f'font-family="sans-serif" transform="rotate(-90 16 {H / 2})">{ylabel}</text>',
    ]
    for t in _tick_range(ylo, yhi):
        parts.append(
            f'<line x1="{L}" y1="{Y(t):.1f}" x2="{W - R}" y2="{Y(t):.1f}" '
            f'stroke="#e8e8e8" stroke-width="1"/>'
            f'<text x="{L - 6}" y="{Y(t) + 4:.1f}" text-anchor="end" font-size="11" '
            f'font-family="sans-serif">{_fmt(t)}</text>'
        )
    tick_vals = (
        [10 ** v for v in _tick_range(a, b)] if logx else _tick_range(xlo, xhi)
    )
    for t in tick_vals:
        label = f"{t:.0f}" if t >= 100 else f"{t:.3g}"
        parts.append(
            f'<line x1="{X(t):.1f}" y1="{T}" x2="{X(t):.1f}" y2="{H - B}" '
            f'stroke="#e8e8e8" stroke-width="1"/>'
            f'<text x="{X(t):.1f}" y="{H - B + 16}" text-anchor="middle" '
            f'font-size="11" font-family="sans-serif">{label}</text>'
        )
    if annotate:
        for (x, y), label in annotate.items():
            if xlo <= x <= xhi:
                parts.append(
                    f'<text x="{X(x):.1f}" y="{Y(y) - 6:.1f}" text-anchor="middle" '
                    f'font-size="10" font-family="sans-serif" fill="#555">{label}</text>'
                )
    for i, (label, pts) in enumerate(series):
        color = PALETTE[i % len(PALETTE)]
        valid = [(x, y) for x, y in pts if math.isfinite(y)]
        if scatter:
            for x, y in valid:
                parts.append(
                    f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="3.2" '
                    f'fill="{color}" opacity="0.85"/>'
                )
            parts.append(
                f'<text x="{L}" y="{T + 14 * (i + 1)}" font-size="11" '
                f'font-family="sans-serif" fill="{color}">{label}</text>'
            )
        else:
            d = " ".join(
                f'{"M" if j == 0 else "L"}{X(x):.1f} {Y(y):.1f}'
                for j, (x, y) in enumerate(valid)
            )
            parts.append(
                f'<path d="{d}" stroke="{color}" stroke-width="1.8" fill="none"/>'
                f'<text x="{L}" y="{T + 14 * (i + 1)}" font-size="11" '
                f'font-family="sans-serif" fill="{color}">{label}</text>'
            )
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------


def kurtosis_vs_layer(rows: list[dict], curves: dict) -> None:
    series: list[tuple[str, list[tuple[float, float]]]] = []
    for row in rows:
        label = row["step"]
        curve = curves.get(str(label))
        if not curve:
            continue
        series.append((str(label), curve_signal(curve, "kurtosis", "kurtosis_control")))
    if not series:
        return
    annotate = None
    svg_plot(
        cfg.plots_dir() / "kurtosis_vs_layer.svg",
        title="J-lens readout kurtosis (signal vs random-direction control) by layer",
        xlabel="layer",
        ylabel="excess kurtosis (signal)",
        series=series,
        annotate=annotate,
    )


def metrics_vs_step(rows: list[dict]) -> None:
    panels = [
        ("kurtosis_signal", "kurtosis signal"),
        ("occupancy_signal", "occupancy signal (effective tokens)"),
        ("occupancy_gp", "gradient-pursuit occupancy (K)"),
        ("gp_ev_signal", "GP explained-variance signal"),
        ("autocorr_signal", "autocorrelation signal"),
        ("nexttok_top1", "next-token match (top-1)"),
        ("eval_loss", "held-out eval loss (nats/tok)"),
    ]
    for key, ylabel in panels:
        pts = []
        for row in rows:
            s = step_key(row)
            if isinstance(s, int):
                pts.append((float(s), numeric(row, key)))
        svg_plot(
            cfg.plots_dir() / f"metric_{key}_vs_step.svg",
            title=f"{ylabel} vs training step (Pythia-160m)",
            xlabel="training step",
            ylabel=ylabel,
            series=[(ylabel, pts)],
            logx=True,
        )


def crystallization_vs_loss(rows: list[dict]) -> None:
    keys = [
        ("kurtosis_signal", "kurtosis signal"),
        ("occupancy_signal", "occupancy signal"),
        ("occupancy_gp", "gradient-pursuit occupancy"),
        ("autocorr_signal", "autocorrelation signal"),
    ]
    for key, ylabel in keys:
        pts = []
        annotate = {}
        for row in rows:
            s = step_key(row)
            x, y = numeric(row, "eval_loss"), numeric(row, key)
            if math.isfinite(x) and math.isfinite(y):
                pts.append((x, y))
                if isinstance(s, int) and s in (0, 1000, 8000, 143000):
                    annotate[(x, y)] = str(s)
        svg_plot(
            cfg.plots_dir() / f"{key}_vs_loss.svg",
            title=f"{ylabel} vs held-out loss",
            xlabel="held-out eval loss (nats/tok)",
            ylabel=ylabel,
            series=[(ylabel, pts)],
            scatter=True,
            annotate=annotate,
        )


def write_summary(rows: list[dict]) -> None:
    lines = ["# Checkpoint sweep summary", "", "| step | eval_loss | ppl | "
             "kurt_sig | occ_sig | occ_gp | gp_ev_sig | auto_sig | nt_top1 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        lines.append(
            f"| {row.get('step', '')} | {numeric(row, 'eval_loss'):.3f} | "
            f"{numeric(row, 'perplexity'):.1f} | "
            f"{numeric(row, 'kurtosis_signal'):.3f} | "
            f"{numeric(row, 'occupancy_signal'):.2f} | "
            f"{numeric(row, 'occupancy_gp'):.1f} | "
            f"{numeric(row, 'gp_ev_signal'):.4f} | "
            f"{numeric(row, 'autocorr_signal'):.4f} | "
            f"{numeric(row, 'nexttok_top1'):.3f} |"
        )
    (cfg.plots_dir() / "summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    args = parse_args()
    cfg.select_model(args.model)
    if not cfg.metrics_csv().exists():
        raise SystemExit(
            f"{cfg.metrics_csv()} not found -- run fit_checkpoints.py first"
        )
    cfg.plots_dir().mkdir(parents=True, exist_ok=True)
    rows = read_rows()
    curves = load_curves()
    write_summary(rows)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        _plot_with_matplotlib(rows, curves, plt)
        print(f"matplotlib plots written to {cfg.plots_dir()}")
    except ImportError:
        kurtosis_vs_layer(rows, curves)
        metrics_vs_step(rows)
        crystallization_vs_loss(rows)
        print(f"matplotlib not installed; SVG plots written to {cfg.plots_dir()}")


def _plot_with_matplotlib(rows: list[dict], curves: dict, plt) -> None:
    import numpy as np

    steps = [step_key(r) for r in rows]
    int_steps = [s for s in steps if isinstance(s, int)]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    cmap = plt.cm.viridis
    norm = plt.Normalize(vmin=0, vmax=max(int_steps, default=1))
    for row in rows:
        label = row["step"]
        curve = curves.get(str(label))
        if not curve:
            continue
        pts = curve_signal(curve, "kurtosis", "kurtosis_control")
        ax.plot([p[0] for p in pts], [p[1] for p in pts],
                color=cmap(norm(int(label)) if label.isdigit() else 0.0),
                linewidth=1.4, label=f"step {label}")
    ax.set_xlabel("layer"); ax.set_ylabel("excess kurtosis (signal)")
    ax.set_title("J-lens readout kurtosis by layer (signal vs random-direction control)")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    fig.colorbar(sm, ax=ax, label="training step")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(cfg.plots_dir() / "kurtosis_vs_layer.png", dpi=150)
    plt.close(fig)

    panels = [
        ("kurtosis_signal", "kurtosis signal"),
        ("occupancy_signal", "occupancy signal"),
        ("autocorr_signal", "autocorrelation signal"),
        ("nexttok_top1", "next-token match (top-1)"),
        ("eval_loss", "held-out eval loss (nats/tok)"),
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.6))
    for ax, (key, ylabel) in zip(axes, panels, strict=True):
        pts = [(s, numeric(r, key)) for s, r in zip(steps, rows) if isinstance(s, int)]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=3)
        ax.set_xscale("log"); ax.set_xlabel("training step"); ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
    fig.tight_layout()
    fig.savefig(cfg.plots_dir() / "metrics_vs_step.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, (key, ylabel) in zip(axes, [
        ("kurtosis_signal", "kurtosis signal"),
        ("occupancy_signal", "occupancy signal"),
        ("autocorr_signal", "autocorrelation signal"),
    ], strict=True):
        xs, ys, labels = [], [], []
        for row in rows:
            x, y = numeric(row, "eval_loss"), numeric(row, key)
            if np.isfinite(x) and np.isfinite(y):
                xs.append(x); ys.append(y); labels.append(str(step_key(row)))
        ax.scatter(xs, ys, s=22)
        for (x, y, lab) in zip(xs, ys, labels, strict=True):
            if lab in ("0", "1000", "8000", "143000"):
                ax.annotate(lab, (x, y), fontsize=8, textcoords="offset points",
                            xytext=(4, 4))
        ax.set_xlabel("held-out eval loss (nats/tok)"); ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
    fig.tight_layout()
    fig.savefig(cfg.plots_dir() / "crystallization_vs_loss.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
