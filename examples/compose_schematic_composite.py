"""Example: Nature-style schematic-led composite combining protocol_timeline + volcano_plot + diverging_bars.

Run:
    python examples/compose_schematic_composite.py --theme white --venue nature --audit
    python examples/compose_schematic_composite.py --theme warm --font times --audit
    python examples/compose_schematic_composite.py --schema
    python examples/compose_schematic_composite.py --dump-data my_composite.json
    python examples/compose_schematic_composite.py --data my_composite.json --theme white --audit
"""
import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figkit import charts, io, schematics as sch, style


DATA_SCHEMA = {
    "stages": {"type": "list[dict]", "required": True, "desc": "Panel (a) protocol stages [{time, label, sub?, highlight?}]"},
    "brackets": {"type": "list", "required": False, "non_empty": False, "desc": "Panel (a) phase brackets [[label, start, end]]"},
    "volcano_x": {"type": "list[float]", "required": True, "desc": "Panel (b) signed feature effect sizes"},
    "volcano_p": {"type": "list[float]", "required": True, "desc": "Panel (b) positive p-values"},
    "volcano_labels": {"type": "list[str]", "required": False, "desc": "Panel (b) feature names"},
    "div_tasks": {"type": "list[str]", "required": True, "desc": "Panel (c) benchmark names"},
    "div_deltas": {"type": "list[float]", "required": True, "desc": "Panel (c) signed benchmark deltas"},
    "titles": {"type": "list[str]", "required": False, "desc": "Three panel titles [(a), (b), (c)]"},
}


def default_data() -> dict:
    rng = np.random.default_rng(108)
    x = np.concatenate([rng.normal(0.0, 0.7, 70), np.array([2.2, 1.75, -2.1, -1.65])])
    p = np.concatenate([10.0 ** (-rng.uniform(0.1, 1.5, 70)), np.array([2e-6, 8e-5, 5e-6, 2e-4])])
    labs = [f"F{i}" for i in range(70)] + ["Gate-16", "Attn-9", "Bias-3", "Noise-2"]
    return {
        "stages": [
            {"time": "Step 0", "label": "Pre-train", "sub": "base", "highlight": False},
            {"time": "Step 10k", "label": "SFT", "sub": "pairs", "highlight": False},
            {"time": "Step 25k", "label": "Align (Ours)", "sub": "counterfactual", "highlight": True},
            {"time": "Step 40k", "label": "Evaluate", "sub": "OOD + ECE", "highlight": False},
        ],
        "brackets": [["Training", 0, 2], ["Audit", 3, 3]],
        "volcano_x": io.json_ready(x),
        "volcano_p": io.json_ready(p),
        "volcano_labels": labs,
        "div_tasks": ["Math", "Code", "QA", "OOD", "Latency"],
        "div_deltas": [7.2, 5.4, 4.1, 3.0, -2.4],
        "titles": ["(a) Experimental protocol", "(b) Differential attribution", "(c) Benchmark deltas"],
    }


def _normalize(d: dict) -> dict:
    if len(d["volcano_x"]) < 2 or len(d["volcano_x"]) != len(d["volcano_p"]):
        raise ValueError("volcano_x and volcano_p must have equal length >= 2")
    if d.get("volcano_labels") is not None and len(d["volcano_labels"]) != len(d["volcano_x"]):
        raise ValueError("volcano_labels length must match volcano_x")
    if len(d["div_tasks"]) == 0 or len(d["div_tasks"]) != len(d["div_deltas"]):
        raise ValueError("div_tasks and div_deltas must have equal non-zero length")
    if d.get("titles") is not None and len(d["titles"]) != 3:
        raise ValueError("titles must contain 3 strings")
    return d


def adapt_data(raw=None) -> dict:
    return io.adapt_template_data(raw, default_data, DATA_SCHEMA, normalizer=_normalize)


def draw(data=None):
    """Compose top protocol_timeline + bottom volcano_plot & diverging_bars from `data`."""
    d = adapt_data(data)
    titles = d.get("titles") or [
        "(a) Experimental protocol", "(b) Differential attribution", "(c) Benchmark deltas"
    ]

    fig = plt.figure(figsize=style.figsize(4.75))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.78, 1.35], hspace=0.46, wspace=0.42)
    fig.subplots_adjust(left=0.11, right=0.96, bottom=0.11, top=0.92)

    # (a) Top full-width deterministic protocol schematic
    ax_top = fig.add_subplot(gs[0, :])
    stages = [dict(s) for s in d["stages"]]
    brackets = [(str(b[0]), int(b[1]), int(b[2])) for b in (d.get("brackets") or [])]
    sch.protocol_timeline(
        ax_top, stages, arrows=True,
        brackets=brackets if brackets else None, fontsize=7.0,
    )
    ax_top.set_title(titles[0], pad=4)

    # (b) Bottom-left volcano differential attribution
    ax_b = fig.add_subplot(gs[1, 0])
    x = np.asarray(d["volcano_x"], dtype=float)
    p = np.asarray(d["volcano_p"], dtype=float)
    vol = charts.volcano_plot(
        ax_b, x, p, labels=d.get("volcano_labels"),
        x_thresh=1.0, p_thresh=0.05, top_k=4, fontsize=6.6,
    )
    ax_b.set_title(titles[1])

    # (c) Bottom-right signed diverging benchmark deltas
    ax_c = fig.add_subplot(gs[1, 1])
    deltas = np.asarray(d["div_deltas"], dtype=float)
    div = charts.diverging_bars(ax_c, d["div_tasks"], deltas, orient="h", fmt_nd=1, fontsize=6.8)
    ax_c.set_xlabel(r"$\Delta$ vs. baseline (pp)")
    ax_c.set_title(titles[2])

    style.align_xlabels(fig, [ax_b, ax_c])
    stats = dict(
        n_up=vol["n_up"], n_down=vol["n_down"], n_pos=div["n_pos"],
        bottom_row_misalignment_pt=style.check_row(fig, [ax_b, ax_c]),
    )
    return fig, stats


def main(argv=None):
    p = argparse.ArgumentParser(description="Nature-style schematic-led composite example.")
    p.add_argument("--data", type=Path, default=None, help="Path to .json or .npz input data")
    p.add_argument("--dump-data", nargs="?", const="-", default=None, metavar="PATH")
    p.add_argument("--schema", action="store_true")
    p.add_argument("--name", type=str, default=None)
    p.add_argument("--theme", default="white", choices=tuple(style.THEMES))
    p.add_argument("--font", default="cm", choices=("cm", "times"))
    p.add_argument("--venue", type=str.lower, choices=tuple(style.VENUE_W))
    p.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "build")
    p.add_argument("--svg", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--audit", action="store_true")
    args = p.parse_args(argv)
    if args.schema:
        print(io.format_schema("compose_schematic_composite", DATA_SCHEMA))
        return
    if args.dump_data is not None:
        out_p = None if args.dump_data == "-" else Path(args.dump_data)
        txt = io.save_data(default_data(), path=out_p)
        print(txt if out_p is None else f"wrote {out_p}")
        return
    plt.switch_backend("Agg")
    style.apply(args.theme, venue=args.venue, font=args.font)
    fig, stats = draw(data=args.data)
    stem = args.name or f"compose_schematic_composite_{args.theme}"
    rep = style.save(
        fig, stem, args.out_dir, svg=args.svg, venue=args.venue,
        audit=args.audit, check_wcag=args.audit, strict=args.audit, close=True,
    )
    if rep is not None:
        stats["audit_pass"] = rep["PASS"]
    for k, v in stats.items():
        print(k, v)


if __name__ == "__main__":
    main()
