"""T50 · Atomic deterministic vector experimental / training protocol timeline.
Single-concept template wrapping figkit.schematics.protocol_timeline(): ordered protocol stages
with time tags, highlighted intervention stage, directional arrows, and bottom phase brackets."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import matplotlib.pyplot as plt
from figkit import io, schematics as sch


DATA_SCHEMA = {
    "stages": {"type": "list[dict]", "required": True, "desc": "Ordered stage dicts [{time, label, sub?, highlight?}]"},
    "brackets": {"type": "list", "required": False, "non_empty": False, "desc": "Bottom phase brackets [[label, start_idx, end_idx]]"},
    "arrows": {"type": "bool", "required": False, "desc": "Draw arrows between stages (default: True)"},
    "xlabel": {"type": "str", "required": False, "desc": "Bottom caption / x-axis label"},
    "title": {"type": "str", "required": False, "desc": "Panel title"},
}


def default_data() -> dict:
    return {
        "stages": [
            {"time": "Step 0", "label": "Pre-train", "sub": "base weights", "highlight": False},
            {"time": "Step 10k", "label": "SFT", "sub": "curated pairs", "highlight": False},
            {"time": "Step 25k", "label": "Align (Ours)", "sub": "counterfactual", "highlight": True},
            {"time": "Step 35k", "label": "Calibrate", "sub": "temp. scaling", "highlight": False},
            {"time": "Step 40k", "label": "Audit", "sub": "OOD + ECE", "highlight": False},
        ],
        "brackets": [
            ["Foundation", 0, 1],
            ["Post-training & Verification", 2, 4],
        ],
        "arrows": True,
        "xlabel": "sequential pipeline milestones (blue = proposed intervention)",
        "title": "Deterministic training and evaluation protocol timeline",
    }


def _csv_adapter(path):
    cols = io.load_csv_columns(path)
    lower = {k.lower(): k for k in cols}
    tk = next((lower[c] for c in ("time", "step", "day", "week") if c in lower), None)
    lk = next((lower[c] for c in ("label", "stage", "name", "title") if c in lower), None)
    sk = next((lower[c] for c in ("sub", "subtitle", "detail", "note") if c in lower), None)
    hk = next((lower[c] for c in ("highlight", "ours", "accent") if c in lower), None)
    if tk is None or lk is None:
        raise ValueError(f"Protocol timeline CSV requires 'time' and 'label' columns; got {list(cols)}")
    stages = []
    for i in range(len(cols[tk])):
        st = {"time": str(cols[tk][i]), "label": str(cols[lk][i])}
        if sk is not None and str(cols[sk][i]).strip():
            st["sub"] = str(cols[sk][i])
        if hk is not None:
            raw_h = cols[hk][i]
            st["highlight"] = str(raw_h).strip().lower() in ("1", "true", "yes", "1.0")
        stages.append(st)
    return {"stages": stages, "brackets": []}


def _normalize(d: dict) -> dict:
    n = len(d["stages"])
    if n == 0:
        raise ValueError("stages must be non-empty")
    for idx, st in enumerate(d["stages"]):
        if "time" not in st or "label" not in st:
            raise ValueError(f"stages[{idx}] must contain 'time' and 'label'")
    for idx, br in enumerate(d.get("brackets") or []):
        if len(br) != 3:
            raise ValueError(f"brackets[{idx}] must be [label, start_idx, end_idx]")
        i0, i1 = int(br[1]), int(br[2])
        if not (0 <= i0 <= i1 < n):
            raise ValueError(f"brackets[{idx}] indices ({i0}, {i1}) out of range for {n} stages")
    return d


def adapt_data(raw=None) -> dict:
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_adapter, normalizer=_normalize
    )


def draw(data=None):
    """Deterministic vector experimental / training protocol timeline with phase brackets."""
    d = adapt_data(data)
    stages = [dict(s) for s in d["stages"]]
    brackets = [(str(b[0]), int(b[1]), int(b[2])) for b in (d.get("brackets") or [])]

    fig, ax = plt.subplots(figsize=style.figsize(2.35))
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.14, top=0.86)

    res = sch.protocol_timeline(
        ax,
        stages,
        arrows=bool(d.get("arrows", True)),
        brackets=brackets if brackets else None,
        fontsize=7.2,
    )
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_edgecolor(style.THEME["edge"])
        ax.spines[sp].set_linewidth(0.75)
    ax.set_title(d["title"])
    if d.get("xlabel"):
        ax.set_xlabel(d["xlabel"])

    stats = {"n_stages": res["n_stages"], "n_brackets": len(brackets)}
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
