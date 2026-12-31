"""T31 · Atomic statistical raincloud distribution with significance brackets.
Single-concept template wrapping figkit.charts.raincloud(), sig_bracket(), and p_stars():
half-violin pure-NumPy KDE + IQR box + jittered raw points + mean diamond + p-value brackets."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from figkit import charts, io


DATA_SCHEMA = {
    "group_labels": {"type": "list[str]", "required": True, "desc": "Method/group names along the x-axis"},
    "groups": {
        "type": "list[list[float]]",
        "required": True,
        "desc": "Per-group raw sample arrays (one numeric list per group)",
    },
    "colors": {"type": "list[str]", "required": False, "desc": "Optional custom hex/color list matching group_labels"},
    "brackets": {
        "type": "list[dict]",
        "required": False,
        "non_empty": False,
        "desc": "Optional significance brackets: [{i, j, p, y?, label?}]",
    },
    "ylabel": {"type": "str", "required": False, "desc": "Y-axis label"},
    "xlabel": {"type": "str", "required": False, "desc": "X-axis label (defaults to method + sample count)"},
    "title": {"type": "str", "required": False, "desc": "Axes title"},
    "note": {"type": "str", "required": False, "desc": "Optional legend/summary note in lower-right corner"},
    "seed": {"type": "int", "required": False, "desc": "Deterministic jitter RNG seed"},
    "ylim": {"type": "list[float]", "required": False, "desc": "Optional [ymin, ymax] override"},
}


def default_data() -> dict:
    """Return canonical JSON-ready default data for T31."""
    rng = np.random.default_rng(22)
    n = 24
    g_base = np.clip(rng.normal(73.2, 2.4, n), 66.0, 81.0)
    g_reg = np.clip(rng.normal(76.4, 2.0, n), 70.0, 83.0)
    g_ours = np.clip(rng.normal(81.5, 1.7, n), 76.0, 87.0)
    return {
        "group_labels": ["Baseline", "Reg. only", "Ours"],
        "groups": [io.json_ready(g_base), io.json_ready(g_reg), io.json_ready(g_ours)],
        "colors": None,
        "brackets": [
            {"i": 0, "j": 1, "y": 84.5, "p": 0.008},
            {"i": 1, "j": 2, "y": 88.6, "p": 0.0002},
        ],
        "ylabel": "accuracy (%)",
        "xlabel": None,
        "title": "Sample-level distribution and statistical significance",
        "note": "diamond = mean\nbar = median (IQR)",
        "seed": 22,
        "ylim": None,
    }


def _csv_to_data(path) -> dict:
    cols = io.load_csv_columns(path)
    names = list(cols.keys())
    if len(names) < 2:
        raise ValueError(f"T31 tidy CSV requires group and value columns, got {names}")
    g_col = next((k for k in ("method", "group", "condition", "category", "label") if k in cols), names[0])
    v_col = next((k for k in ("value", "score", "accuracy", "acc", "y") if k in cols and k != g_col),
                 next(k for k in names if k != g_col))
    grouped = io.load_csv_groups(path, g_col, v_col)
    return {
        "group_labels": list(grouped.keys()),
        "groups": list(grouped.values()),
        "colors": None,
        "brackets": [],
        "xlabel": None,
        "ylim": None,
    }


def _normalize(d: dict) -> dict:
    labels = [str(v) for v in d.get("group_labels", [])]
    groups = d.get("groups", [])
    k = len(labels)
    if k < 1 or len(groups) != k:
        raise ValueError(f"groups ({len(groups)}) must be non-empty and match group_labels ({k})")
    clean_groups = []
    for idx, g in enumerate(groups):
        arr = np.asarray(g, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            raise ValueError(f"groups[{idx}] must contain at least one finite numeric value")
        clean_groups.append(arr.tolist())
    if d.get("colors") is not None and len(d["colors"]) != k:
        raise ValueError(f"colors length ({len(d['colors'])}) must match group_labels ({k})")
    brackets = d.get("brackets")
    if brackets is not None:
        clean_br = []
        for bi, br in enumerate(brackets):
            if not isinstance(br, dict) or "i" not in br or "j" not in br:
                raise ValueError(f"brackets[{bi}] must be a dict with 'i' and 'j'")
            i, j = int(br["i"]), int(br["j"])
            if not (0 <= i < k and 0 <= j < k):
                raise ValueError(f"brackets[{bi}] indices ({i}, {j}) out of bounds for {k} groups")
            item = {"i": i, "j": j}
            if br.get("y") is not None:
                item["y"] = float(br["y"])
            if br.get("p") is not None:
                p_val = float(br["p"])
                if not np.isfinite(p_val) or p_val < 0:
                    raise ValueError(f"brackets[{bi}]['p'] must be finite and non-negative")
                item["p"] = p_val
            if br.get("label") is not None:
                item["label"] = str(br["label"])
            clean_br.append(item)
        d["brackets"] = clean_br
    d["group_labels"] = labels
    d["groups"] = clean_groups
    d["seed"] = int(d.get("seed", 22))
    return d


def adapt_data(raw=None) -> dict:
    """Adapt user data (None, dict, JSON, NPZ, CSV/TSV) into validated T31 data."""
    if isinstance(raw, dict):
        raw = dict(raw)
        if "group_labels" in raw and len(raw["group_labels"]) != len(default_data()["group_labels"]):
            raw.setdefault("colors", None)
            raw.setdefault("brackets", [])
        elif "groups" in raw and "brackets" not in raw:
            # Drop default fixed y-heights when sample scale shifts significantly
            raw_vals = [float(v) for g in raw["groups"] for v in g]
            if raw_vals and (max(raw_vals) > 87.0 or min(raw_vals) < 62.0):
                raw["brackets"] = [
                    {"i": b["i"], "j": b["j"], "p": b["p"]}
                    for b in default_data()["brackets"]
                    if b["i"] < len(raw["groups"]) and b["j"] < len(raw["groups"])
                ]
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_to_data, normalizer=_normalize,
    )


def _format_bracket_label(br: dict) -> str:
    if br.get("label"):
        return str(br["label"])
    p = br.get("p")
    if p is None:
        return "***"
    stars = charts.p_stars(p)
    if p < 0.001:
        return f"{stars} ($p<0.001$)"
    return f"{stars} ($p={p:.3g}$)"


def draw(data=None):
    """Raincloud distributions with sample-level spread and significance brackets."""
    d = adapt_data(data)
    groups = [np.asarray(g, dtype=float) for g in d["groups"]]
    labels = d["group_labels"]
    k = len(groups)

    default_cols = [style.REDS[1], style.GRAY, style.BLUE, style.TEAL, style.PURPLE]
    colors = d["colors"] if d.get("colors") is not None else [default_cols[i % len(default_cols)] for i in range(k)]

    fig, ax = plt.subplots(figsize=style.figsize(2.75))
    fig.subplots_adjust(left=0.11, right=0.96, bottom=0.19, top=0.87)

    summary = charts.raincloud(
        ax,
        groups,
        colors=colors,
        width=0.56,
        seed=d["seed"],
        jitter=0.045,
    )
    ax.set_xticks(list(range(k)))
    ax.set_xticklabels(labels)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)
    ax.set_xlim(-0.52, k - 0.42)

    all_vals = np.concatenate(groups)
    vmin, vmax = float(all_vals.min()), float(all_vals.max())
    span = max(vmax - vmin, 1.0)
    brackets = d.get("brackets") or []

    # Resolve bracket y heights dynamically when not pinned
    resolved_br = []
    cur_top = vmax + 0.06 * span
    step_br = 0.19 * span
    for br in brackets:
        by = br["y"] if br.get("y") is not None else cur_top
        cur_top = max(cur_top, by) + step_br
        resolved_br.append((br["i"], br["j"], by, _format_bracket_label(br)))

    if d.get("ylim") is not None:
        ax.set_ylim(float(d["ylim"][0]), float(d["ylim"][1]))
    elif vmin >= 66.0 and vmax <= 87.0 and all(by <= 89.5 for _, _, by, _ in resolved_br):
        ax.set_ylim(64.5, 93.0)
    else:
        top_need = max([vmax + 0.15 * span] + [by + 0.22 * span for _, _, by, _ in resolved_br])
        ax.set_ylim(vmin - 0.22 * span, top_need)

    for i, j, by, blab in resolved_br:
        charts.sig_bracket(ax, i, j, by, blab, fontsize=6.8)

    ax.set_ylabel(d.get("ylabel", "accuracy (%)"))
    if d.get("xlabel") is not None:
        ax.set_xlabel(d["xlabel"])
    else:
        counts = set(summary["n"])
        if len(counts) == 1:
            ax.set_xlabel(f"method ($n={next(iter(counts))}$ seeds)")
        else:
            ax.set_xlabel("method")
    ax.set_title(d.get("title", "Sample-level distribution and statistical significance"))

    if d.get("note"):
        ax.text(
            0.97, 0.05, d["note"],
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=6.8, color=style.INK2, bbox=style.infobox(),
        )
    return fig, summary


if __name__ == "__main__":
    run_cli(draw, __file__)
