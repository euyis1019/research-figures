"""T40 · Atomic deterministic pure-vector method & pipeline schematic.
Single-concept template wrapping all figkit.schematics primitives (`setup_canvas`, `stage_band`,
`flow_box`, `flow_node`, `tensor_stack`, `flow_arrow`): three-stage architecture diagram with
automatic WCAG-AA text contrast, live theme palette tokens, zero arrow/box crossings, and
0-raster editable vector PDF/SVG export."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from figkit import io, schematics as sch


DATA_SCHEMA = {
    "title": {"type": "str", "required": True, "desc": "Schematic title"},
    "xlabel": {"type": "str", "required": False, "desc": "Bottom caption / x-axis label"},
    "stages": {"type": "list[dict]", "required": True, "desc": "Stage band dicts {x, y, w, h, title, accent?}"},
    "boxes": {"type": "list[dict]", "required": True, "desc": "Flow box dicts {id, x, y, w, h, text, subtext?, role?}"},
    "stack": {"type": "dict", "required": False, "desc": "Optional tensor_stack dict {id, x, y, w, h, n, dx, dy, label}"},
    "node": {"type": "dict", "required": False, "desc": "Optional flow_node dict {id, x, y, text, radius}"},
    "logits_label": {"type": "str", "required": False, "desc": "Vertical head-to-loss arrow label"},
    "feedback_label": {"type": "str", "required": False, "desc": "Bottom dashed gradient feedback arrow label"},
    "legend_labels": {"type": "list[str]", "required": False, "desc": "Three legend labels [neutral, proposed, contrast]"},
}


def default_data() -> dict:
    return {
        "title": "Deterministic vector architecture schematic (three-stage counterfactual alignment)",
        "xlabel": "forward information flow (solid) and alignment gradient feedback (dashed)",
        "stages": [
            {"x": 0.25, "y": 0.72, "w": 2.95, "h": 3.25, "title": "Stage 1: Dual Encoding", "accent": False},
            {"x": 3.62, "y": 0.72, "w": 4.25, "h": 3.25, "title": "Stage 2: Counterfactual Alignment (Ours)", "accent": True},
            {"x": 8.28, "y": 0.72, "w": 2.87, "h": 3.25, "title": "Stage 3: Decoding", "accent": False},
        ],
        "boxes": [
            {"id": "txt", "x": 0.48, "y": 2.48, "w": 2.48, "h": 0.88,
             "text": "Text Encoder", "subtext": r"prompt states $z_t$", "role": "neutral"},
            {"id": "bl", "x": 3.86, "y": 2.48, "w": 2.38, "h": 0.88,
             "text": "Blind Prior", "subtext": r"masked $z_v^{\emptyset}$", "role": "contrast_soft"},
            {"id": "cf", "x": 3.86, "y": 1.02, "w": 2.38, "h": 0.88,
             "text": "Visual Gate", "subtext": "grounded attention", "role": "proposed"},
            {"id": "dec", "x": 8.52, "y": 2.48, "w": 2.40, "h": 0.88,
             "text": "Calibrated Head", "subtext": "logit re-weighting", "role": "blue_soft"},
            {"id": "loss", "x": 8.52, "y": 1.02, "w": 2.40, "h": 0.88,
             "text": "Contrastive Loss",
             "subtext": r"$\mathcal{L}_{\mathrm{align}} + \lambda\mathcal{L}_{\mathrm{KL}}$",
             "role": "contrast"},
        ],
        "stack": {
            "id": "vis", "x": 0.48, "y": 1.00, "w": 2.24, "h": 0.76,
            "n": 3, "dx": 0.11, "dy": 0.09,
            "label": "Patch Tokens\n" + r"$z_v \in \mathbb{R}^{N\times d}$",
        },
        "node": {"id": "fus", "x": 7.18, "y": 2.36, "text": r"$\oplus$", "radius": 0.28},
        "logits_label": "logits",
        "feedback_label": r"$\nabla\theta$ update",
        "legend_labels": [
            "Frozen / shared backbone",
            "Proposed module (ours)",
            "Counterfactual / contrast signal",
        ],
    }


def _normalize(d: dict) -> dict:
    if not d["stages"]:
        raise ValueError("stages must be non-empty")
    if not d["boxes"]:
        raise ValueError("boxes must be non-empty")
    for idx, st in enumerate(d["stages"]):
        for key in ("x", "y", "w", "h", "title"):
            if key not in st:
                raise ValueError(f"stages[{idx}] missing required key '{key}'")
    for idx, bx in enumerate(d["boxes"]):
        for key in ("id", "x", "y", "w", "h", "text"):
            if key not in bx:
                raise ValueError(f"boxes[{idx}] missing required key '{key}'")
    if d.get("legend_labels") is not None and len(d["legend_labels"]) != 3:
        raise ValueError("legend_labels must contain exactly 3 labels")
    return d


def adapt_data(raw=None) -> dict:
    return io.adapt_template_data(raw, default_data, DATA_SCHEMA, normalizer=_normalize)


def _role_style(role: str):
    neutral_fc = style.THEME["legend_face"]
    mapping = {
        "neutral": (neutral_fc, style.INK),
        "proposed": (style.BLUES[2], style.BLUES[2]),
        "blue_soft": (style.PALE_BLUE, style.BLUES[2]),
        "contrast_soft": (style.PALE_ORANGE, style.REDS[2]),
        "contrast": (style.REDS[2], style.REDS[2]),
    }
    return mapping.get(role, (neutral_fc, style.INK))


def draw(data=None):
    """Deterministic pure-vector method pipeline schematic."""
    d = adapt_data(data)

    fig, ax = plt.subplots(figsize=style.figsize(2.95))
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.14, top=0.90)
    sch.setup_canvas(
        ax, xlim=(0.0, 11.4), ylim=(0.0, 4.25),
        facecolor=style.THEME["face"], frame=True, equal=False,
    )

    neutral_fc = style.THEME["legend_face"]
    blue_soft = style.PALE_BLUE
    orange_soft = style.PALE_ORANGE

    for st in d["stages"]:
        ec = style.BLUES[2] if st.get("accent") else None
        sch.stage_band(ax, st["x"], st["y"], st["w"], st["h"], title=st["title"], ec=ec, zorder=1)

    anchors = {}
    for bx in d["boxes"]:
        fc, ec = _role_style(bx.get("role", "neutral"))
        fs = 7.6 if bx.get("id") == "loss" else 7.8
        anchors[bx["id"]] = sch.flow_box(
            ax, bx["x"], bx["y"], bx["w"], bx["h"], bx["text"],
            subtext=bx.get("subtext"), fc=fc, ec=ec, fontsize=fs, sub_fontsize=6.6,
        )

    n_stacks = 0
    if d.get("stack"):
        sk = d["stack"]
        anchors[sk["id"]] = sch.tensor_stack(
            ax, sk["x"], sk["y"], sk["w"], sk["h"],
            n=int(sk.get("n", 3)), dx=float(sk.get("dx", 0.11)), dy=float(sk.get("dy", 0.09)),
            fc=blue_soft, ec=style.BLUES[2], label=sk["label"],
            fontsize=7.2, fontweight="normal",
        )
        n_stacks = 1

    n_nodes = 0
    if d.get("node"):
        nd = d["node"]
        anchors[nd["id"]] = sch.flow_node(
            ax, nd["x"], nd["y"], nd["text"], radius=float(nd.get("radius", 0.28)),
            fc=blue_soft, ec=style.BLUES[2], fontsize=9.0,
        )
        n_nodes = 1

    # Standard forward & feedback arrows when canonical anchors are present
    if {"txt", "bl", "cf", "vis", "fus", "dec", "loss"} <= set(anchors):
        b_txt, b_bl, b_cf = anchors["txt"], anchors["bl"], anchors["cf"]
        t_vis, n_fus = anchors["vis"], anchors["fus"]
        b_dec, b_loss = anchors["dec"], anchors["loss"]
        sch.flow_arrow(ax, b_txt["right"], b_bl["left"], color=style.INK)
        sch.flow_arrow(
            ax, (b_txt["right"][0], b_txt["right"][1] - 0.16),
            (b_cf["left"][0], b_cf["left"][1] + 0.16), color=style.INK2, ls=style.DASH_S,
        )
        sch.flow_arrow(ax, t_vis["right"], b_cf["left"], color=style.INK)
        sch.flow_arrow(
            ax, (b_bl["right"][0], b_bl["right"][1] - 0.08),
            (n_fus["left"][0], n_fus["left"][1] + 0.08), color=style.REDS[2], lw=1.05, ls=style.DASH,
        )
        sch.flow_arrow(
            ax, (b_cf["right"][0], b_cf["right"][1] + 0.14),
            (n_fus["left"][0], n_fus["left"][1] - 0.12), color=style.BLUES[2], lw=1.15,
        )
        sch.flow_arrow(
            ax, (n_fus["right"][0], n_fus["right"][1] + 0.06),
            (b_dec["left"][0], b_dec["left"][1] - 0.08), color=style.BLUES[2], lw=1.15,
        )
        sch.flow_arrow(
            ax, b_dec["bottom"], b_loss["top"], label=d.get("logits_label", "logits"),
            color=style.INK, label_offset=(0.42, 0.0), fontsize=6.6,
        )
        sch.flow_arrow(
            ax,
            (b_loss["left"][0], b_loss["left"][1] - 0.12),
            (b_cf["right"][0], b_cf["right"][1] - 0.12),
            label=d.get("feedback_label", r"$\nabla\theta$ update"),
            color=style.REDS[2],
            ls=style.DASH,
            lw=1.0,
            rad=-0.16,
            label_offset=(0.0, -0.34),
            fontsize=6.6,
        )

    ax.set_title(d["title"])
    if d.get("xlabel"):
        ax.set_xlabel(d["xlabel"])

    leg_labs = d.get("legend_labels")
    if leg_labs:
        handles = [
            Patch(facecolor=neutral_fc, edgecolor=style.INK, lw=0.8, label=leg_labs[0]),
            Patch(facecolor=style.BLUES[2], edgecolor=style.BLUES[2], lw=0.8, label=leg_labs[1]),
            Patch(facecolor=orange_soft, edgecolor=style.REDS[2], lw=0.8, label=leg_labs[2]),
        ]
        ax.legend(
            handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.02),
            ncol=3, fontsize=6.8, columnspacing=1.1, handlelength=1.3,
        )

    stats = {
        "stages": len(d["stages"]),
        "modules": len(d["boxes"]),
        "stacks": n_stacks,
        "nodes": n_nodes,
    }
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
