"""T23 · Atomic multi-model milestone dumbbell matrix.
Single-concept template wrapping figkit.charts.dumbbell_matrix(): grouped row shading,
two-segment interval bands (alpha -> beta_D -> beta), inverted beta_D < alpha dashed cue,
macro summary row, and hollow/dashed isolated reference row."""
if __package__:
    from ._render import io, run_cli, style
else:
    from _render import io, run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from figkit import charts

DATA_SCHEMA = {
    "models": {"type": "list[str]", "required": True, "desc": "Model labels for each row"},
    "segments": {"type": "list[list[float]]", "required": True, "desc": "Per-model [alpha, beta_D, beta] triples"},
    "iqr": {"type": "list", "required": False, "non_empty": False, "desc": "Optional per-model [[a_lo, a_hi], [b_lo, b_hi]] IQR pairs"},
    "groups": {"type": "list[dict]", "required": False, "non_empty": False, "desc": "Optional row shading groups [{label, start, end}]"},
    "summary_row": {"type": "dict", "required": False, "desc": "Optional summary row {label, segment:[a, bD, b]}"},
    "ref_row": {"type": "dict", "required": False, "desc": "Optional isolated reference {label, segment:[a, bD, b], iqr}"},
    "xlabel": {"type": "str", "required": False, "desc": "X-axis label"},
    "title": {"type": "str", "required": False, "desc": "Figure title"},
    "legend_labels": {"type": "list[str]", "required": False, "desc": "Four legend labels [alpha, beta_D, beta, ref]"},
}


def default_data() -> dict:
    return {
        "models": [
            "Model-A 7B",
            "Model-B 8B",
            "Model-C 9B",
            "Model-D 14B",
            "Model-E 27B",
            "Model-F 32B",
        ],
        "segments": [
            [36.0, 62.0, 84.0],
            [42.0, 58.0, 81.0],
            [48.0, 41.0, 79.0],  # inverted beta_D < alpha example
            [32.0, 66.0, 88.0],
            [38.0, 71.0, 91.0],
            [29.0, 64.0, 86.0],
        ],
        "iqr": [
            [[31.0, 41.0], [79.0, 88.0]],
            [[37.0, 47.0], [76.0, 86.0]],
            [[43.0, 53.0], [74.0, 84.0]],
            [[27.0, 37.0], [83.0, 92.0]],
            [[33.0, 43.0], [87.0, 94.0]],
            [[24.0, 34.0], [82.0, 90.0]],
        ],
        "groups": [
            {"label": "Small", "start": 0, "end": 3},
            {"label": "Large", "start": 3, "end": 6},
        ],
        "summary_row": {"label": "Macro mean", "segment": [37.5, 60.3, 84.8]},
        "ref_row": {"label": "Ref-V4†", "segment": [45.0, 68.0, 89.0], "iqr": [[40.0, 50.0], [85.0, 93.0]]},
        "xlabel": "relative depth (% of layers)",
        "title": "Milestone layer progression across models",
        "legend_labels": [r"onset $\alpha$", r"decision $\beta_D$", r"saturation $\beta$", "ref. † (isolated)"],
    }


def _csv_adapter(path):
    cols = io.load_csv_columns(path)
    m_col = next((k for k in ("model", "models", "name") if k in cols), None)
    bD_col = next((k for k in ("beta_D", "decision", "beta_d") if k in cols), None)
    if m_col is None or "alpha" not in cols or bD_col is None or "beta" not in cols:
        raise ValueError("t23_dumbbell_matrix CSV requires 'model', 'alpha', 'beta_D', and 'beta' columns")
    models = [str(v) for v in cols[m_col]]
    segments = [
        [float(a), float(bd), float(b)]
        for a, bd, b in zip(cols["alpha"], cols[bD_col], cols["beta"])
    ]
    mean_seg = [round(float(v), 1) for v in np.mean(segments, axis=0)]
    out = {
        "models": models,
        "segments": segments,
        "iqr": None,
        "groups": None,
        "summary_row": {"label": "Macro mean", "segment": mean_seg},
        "ref_row": None,
    }
    if all(k in cols for k in ("alpha_lo", "alpha_hi", "beta_lo", "beta_hi")):
        out["iqr"] = [
            [[float(al), float(ah)], [float(bl), float(bh)]]
            for al, ah, bl, bh in zip(cols["alpha_lo"], cols["alpha_hi"], cols["beta_lo"], cols["beta_hi"])
        ]
    return out


def _normalize(d: dict) -> dict:
    n = len(d["models"])
    if n < 1 or len(d["segments"]) != n:
        raise ValueError("t23_dumbbell_matrix: 'models' and 'segments' must match in length (>= 1)")
    for i, seg in enumerate(d["segments"]):
        if len(seg) != 3:
            raise ValueError(f"t23_dumbbell_matrix: segment[{i}] must have 3 values [alpha, beta_D, beta]")
    if d.get("iqr") is not None and len(d["iqr"]) != n:
        raise ValueError("t23_dumbbell_matrix: 'iqr' length must match 'models' length")
    if d.get("summary_row") is not None and len(d["summary_row"].get("segment", [])) != 3:
        raise ValueError("t23_dumbbell_matrix: 'summary_row.segment' must have 3 values")
    if d.get("ref_row") is not None and len(d["ref_row"].get("segment", [])) != 3:
        raise ValueError("t23_dumbbell_matrix: 'ref_row.segment' must have 3 values")
    if len(d["legend_labels"]) != 4:
        raise ValueError("t23_dumbbell_matrix: 'legend_labels' must contain 4 labels")
    return d


def adapt_data(raw=None) -> dict:
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_adapter, normalizer=_normalize
    )


def draw(data=None):
    """Multi-model milestone dumbbell matrix with summary and isolated reference row."""
    d = adapt_data(data)
    models = d["models"]
    segments = [tuple(float(v) for v in seg) for seg in d["segments"]]
    iqr = (
        [(tuple(pair[0]), tuple(pair[1])) for pair in d["iqr"]]
        if d.get("iqr") is not None else None
    )
    groups = (
        [(g["label"], int(g["start"]), int(g["end"])) for g in d["groups"]]
        if d.get("groups") else None
    )
    sr = d.get("summary_row")
    summary = (sr["label"], tuple(float(v) for v in sr["segment"])) if sr else None
    rr = d.get("ref_row")
    ref = (rr["label"], tuple(float(v) for v in rr["segment"])) if rr else None
    ref_iqr = (
        (tuple(rr["iqr"][0]), tuple(rr["iqr"][1]))
        if (rr and rr.get("iqr") is not None) else None
    )

    fig, ax = plt.subplots(figsize=style.figsize(3.15))
    fig.subplots_adjust(left=0.18, right=0.97, bottom=0.19, top=0.83)

    stats = charts.dumbbell_matrix(
        ax,
        models,
        segments,
        groups=groups,
        summary_row=summary,
        ref_row=ref,
        iqr=iqr,
        ref_iqr=ref_iqr,
    )
    ax.set_xlabel(d["xlabel"])
    ax.set_title(d["title"])
    ll = d["legend_labels"]
    handles = [
        Line2D([], [], **style.dot(style.PURPLE, marker="o", ms=4.5), label=ll[0]),
        Line2D([], [], **style.dot(style.GOLD, marker="D", ms=4.2), label=ll[1]),
        Line2D([], [], **style.dot(style.TEAL, marker="s", ms=4.3), label=ll[2]),
    ]
    if ref is not None:
        handles.append(Line2D([], [], **style.hollow_dot(style.GRAY, marker="o", ms=4.5, mew=1.0), label=ll[3]))
    ax.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.09),
        ncol=len(handles), fontsize=6.9, columnspacing=1.0, handlelength=1.2,
    )
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
