"""Example: freely compose 3 atomic figkit.charts primitives on standard plt.subplots(1, 3).

Run:
    python examples/compose_atomic.py --theme white --venue acl --audit
    python examples/compose_atomic.py --theme warm --font times --audit
    python examples/compose_atomic.py --schema
    python examples/compose_atomic.py --dump-data my_data.json
    python examples/compose_atomic.py --data my_data.json --theme white --audit
"""
import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figkit import charts, io, style


DATA_SCHEMA = {
    "raincloud_labels": {"type": "list[str]", "required": True, "desc": "Panel (a) method labels"},
    "raincloud_groups": {"type": "list[list[float]]", "required": True, "desc": "Panel (a) sample arrays per method"},
    "sig_p": {"type": "float", "required": False, "desc": "Panel (a) significance bracket p-value"},
    "forest_labels": {"type": "list[str]", "required": True, "desc": "Panel (b) subgroup labels"},
    "forest_est": {"type": "list[float]", "required": True, "desc": "Panel (b) point estimates"},
    "forest_ci": {"type": "list[float]", "required": True, "desc": "Panel (b) symmetric 95% CI half-widths"},
    "forest_ref_idx": {"type": "int", "required": False, "desc": "Panel (b) isolated reference row index"},
    "cal_conf": {"type": "list[float]", "required": True, "desc": "Panel (c) predicted confidence bin centers"},
    "cal_curves": {"type": "list[dict]", "required": True, "desc": "Panel (c) calibration curve dicts [{label, acc}]"},
    "titles": {"type": "list[str]", "required": False, "desc": "Three panel titles [(a), (b), (c)]"},
}


def default_data() -> dict:
    rng = np.random.default_rng(42)
    return {
        "raincloud_labels": ["Base", "DPO", "Ours"],
        "raincloud_groups": [
            io.json_ready(rng.normal(73.0, 2.2, 20)),
            io.json_ready(rng.normal(77.5, 1.9, 20)),
            io.json_ready(rng.normal(82.4, 1.6, 20)),
        ],
        "sig_p": 0.0004,
        "forest_labels": ["All", "Long", "Short", "Ref†"],
        "forest_est": [8.4, 9.6, 6.2, 5.5],
        "forest_ci": [1.3, 1.6, 1.5, 1.9],
        "forest_ref_idx": 3,
        "cal_conf": [0.15, 0.35, 0.55, 0.75, 0.92],
        "cal_curves": [
            {"label": "Ours", "acc": [0.16, 0.34, 0.54, 0.74, 0.90]},
            {"label": "Base", "acc": [0.13, 0.27, 0.43, 0.61, 0.78]},
        ],
        "titles": ["(a) Distribution", "(b) Effect sizes", "(c) Calibration"],
    }


def _normalize(d: dict) -> dict:
    if len(d["raincloud_labels"]) != len(d["raincloud_groups"]):
        raise ValueError("raincloud_labels and raincloud_groups must have equal length")
    for idx, grp in enumerate(d["raincloud_groups"]):
        if len(grp) < 2:
            raise ValueError(f"raincloud_groups[{idx}] must have >= 2 samples")
    nf = len(d["forest_labels"])
    if len(d["forest_est"]) != nf or len(d["forest_ci"]) != nf:
        raise ValueError("forest_labels, forest_est, and forest_ci must have equal length")
    nc = len(d["cal_conf"])
    for idx, c in enumerate(d["cal_curves"]):
        if "acc" not in c or len(c["acc"]) != nc:
            raise ValueError(f"cal_curves[{idx}].acc length must match cal_conf ({nc})")
    if d.get("titles") is not None and len(d["titles"]) != 3:
        raise ValueError("titles must contain 3 strings")
    return d


def adapt_data(raw=None) -> dict:
    return io.adapt_template_data(raw, default_data, DATA_SCHEMA, normalizer=_normalize)


def draw(data=None):
    """Compose raincloud + forest CI + calibration reliability panels from `data`."""
    d = adapt_data(data)
    titles = d.get("titles") or ["(a) Distribution", "(b) Effect sizes", "(c) Calibration"]

    fig, axes = plt.subplots(1, 3, figsize=style.figsize(2.55), gridspec_kw=dict(wspace=0.46))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.21, top=0.86)

    # (a) Raincloud + significance bracket
    groups = [np.asarray(g, dtype=float) for g in d["raincloud_groups"]]
    rc_cols = [style.REDS[1], style.GRAY, style.BLUE, style.TEAL, style.PURPLE]
    rc = charts.raincloud(
        axes[0], groups,
        colors=[rc_cols[i % len(rc_cols)] for i in range(len(groups))],
        seed=42, jitter=0.04,
    )
    n_g = len(groups)
    axes[0].set_xticks(range(n_g))
    axes[0].set_xticklabels(d["raincloud_labels"])
    axes[0].tick_params(axis="x", length=0)
    axes[0].grid(axis="x", visible=False)
    axes[0].set_xlim(-0.5, n_g - 0.45)
    all_v = np.concatenate(groups)
    v_lo, v_hi = float(all_v.min()), float(all_v.max())
    if v_lo >= 66.0 and v_hi <= 87.5:
        axes[0].set_ylim(66.0, 91.5)
        sig_y = 86.2
    else:
        span = max(v_hi - v_lo, 1.0)
        axes[0].set_ylim(v_lo - 0.12 * span, v_hi + 0.34 * span)
        sig_y = v_hi + 0.08 * span
    if n_g >= 2 and d.get("sig_p") is not None:
        charts.sig_bracket(axes[0], n_g - 2, n_g - 1, sig_y, charts.p_stars(float(d["sig_p"])), fontsize=7.0)
    axes[0].set_ylabel("accuracy (%)")
    axes[0].set_xlabel("method")
    axes[0].set_title(titles[0])

    # (b) Subgroup forest CI plot
    est = np.asarray(d["forest_est"], dtype=float)
    ci = np.asarray(d["forest_ci"], dtype=float)
    ref_idx = d.get("forest_ref_idx")
    f_cols = [
        style.NAVY if (ref_idx is not None and i == ref_idx) else (style.BLUES[2] if i == 0 else style.BLUE)
        for i in range(len(est))
    ]
    charts.forest_plot(
        axes[1], d["forest_labels"], est, est - ci, est + ci,
        colors=f_cols, ref=0.0, ref_idx=ref_idx,
    )
    if float((est - ci).min()) >= -0.5 and float((est + ci).max()) <= 12.5:
        axes[1].set_xlim(-1.0, 13.0)
        axes[1].set_xticks([0, 4, 8, 12])
    axes[1].set_xlabel(r"gain $\Delta$ (pp)")
    axes[1].set_title(titles[1])

    # (c) Calibration reliability diagram
    conf = np.asarray(d["cal_conf"], dtype=float)
    cal_cols = [style.BLUE, style.ORANGE, style.TEAL, style.PURPLE]
    cal_specs = [
        dict(label=c["label"], acc=c["acc"], color=cal_cols[i % len(cal_cols)])
        for i, c in enumerate(d["cal_curves"])
    ]
    cal = charts.calibration_panel(
        axes[2], conf, cal_specs,
        shade_gap_idx=1 if len(cal_specs) > 1 else 0,
        xlabel="confidence", ylabel="accuracy", fontsize=6.6,
    )
    axes[2].set_title(titles[2])

    style.align_xlabels(fig, axes)
    stats = dict(
        ours_mean=rc["means"][-1],
        ece_ours=style.r_half(cal[0]["ece"], 3),
        row_misalignment_pt=style.check_row(fig, axes),
    )
    return fig, stats


def main(argv=None):
    p = argparse.ArgumentParser(description="Compose 3 atomic figkit primitives on plt.subplots(1, 3).")
    p.add_argument("--data", type=Path, default=None, help="Path to .json or .npz input data")
    p.add_argument("--dump-data", nargs="?", const="-", default=None, metavar="PATH")
    p.add_argument("--schema", action="store_true")
    p.add_argument("--name", type=str, default=None)
    p.add_argument("--theme", default="warm", choices=tuple(style.THEMES))
    p.add_argument("--font", default="cm", choices=("cm", "times"))
    p.add_argument("--venue", type=str.lower, choices=tuple(style.VENUE_W))
    p.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "build")
    p.add_argument("--svg", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--audit", action="store_true")
    args = p.parse_args(argv)
    if args.schema:
        print(io.format_schema("compose_atomic", DATA_SCHEMA))
        return
    if args.dump_data is not None:
        out_p = None if args.dump_data == "-" else Path(args.dump_data)
        txt = io.save_data(default_data(), path=out_p)
        print(txt if out_p is None else f"wrote {out_p}")
        return
    plt.switch_backend("Agg")
    style.apply(args.theme, venue=args.venue, font=args.font)
    fig, stats = draw(data=args.data)
    stem = args.name or f"compose_atomic_{args.theme}"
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
