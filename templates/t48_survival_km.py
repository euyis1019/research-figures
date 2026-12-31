"""T48 · Atomic Kaplan-Meier stepwise survival / retention curve.
Single-concept template wrapping figkit.charts.km_survival(): exact pure-NumPy product-limit
step curves (`where='post'`), Greenwood 95% confidence ribbons, `+` censoring marks, and
log-rank p-value infobox."""
if __package__:
    from ._render import run_cli, style
else:
    from _render import run_cli, style

import numpy as np
import matplotlib.pyplot as plt
from figkit import charts, io


DATA_SCHEMA = {
    "groups": {"type": "list[dict]", "required": True, "desc": "Cohort dicts [{label, times, events}]"},
    "p_value": {"type": "float", "required": False, "desc": "Optional log-rank p-value for infobox"},
    "at_risk_times": {"type": "list[float]", "required": False, "desc": "Time points for x-ticks and at-risk counts"},
    "xlim": {"type": "list[float]", "required": False, "desc": "Optional [xmin, xmax] axis limits"},
    "show_ci": {"type": "bool", "required": False, "desc": "Show Greenwood 95% CI ribbons (default: True)"},
    "show_censor": {"type": "bool", "required": False, "desc": "Show '+' censoring ticks (default: True)"},
    "xlabel": {"type": "str", "required": False, "desc": "X-axis label"},
    "ylabel": {"type": "str", "required": False, "desc": "Y-axis label"},
    "title": {"type": "str", "required": False, "desc": "Panel title"},
}


def default_data() -> dict:
    rng = np.random.default_rng(39)
    n = 60
    t_ours = np.clip(rng.exponential(18.0, n), 1.0, 24.0)
    e_ours = t_ours < 21.5
    t_dpo = np.clip(rng.exponential(11.5, n), 0.8, 24.0)
    e_dpo = t_dpo < 21.0
    t_base = np.clip(rng.exponential(6.8, n), 0.5, 24.0)
    e_base = t_base < 20.5

    return {
        "groups": [
            {"label": "Ours", "times": io.json_ready(t_ours), "events": io.json_ready(e_ours)},
            {"label": "DPO", "times": io.json_ready(t_dpo), "events": io.json_ready(e_dpo)},
            {"label": "Baseline", "times": io.json_ready(t_base), "events": io.json_ready(e_base)},
        ],
        "p_value": 0.0003,
        "at_risk_times": [0.0, 6.0, 12.0, 18.0, 24.0],
        "xlim": [0.0, 24.5],
        "show_ci": True,
        "show_censor": True,
        "xlabel": "follow-up steps (k)",
        "ylabel": "retention probability",
        "title": "Stepwise retention curve (Kaplan-Meier, 95% CI)",
    }


def _csv_adapter(path):
    cols = io.load_csv_columns(path)
    lower = {k.lower(): k for k in cols}
    gk = next((lower[c] for c in ("group", "cohort", "label", "arm") if c in lower), None)
    tk = next((lower[c] for c in ("time", "times", "t", "duration", "step") if c in lower), None)
    ek = next((lower[c] for c in ("event", "events", "status", "observed") if c in lower), None)
    if gk is None or tk is None or ek is None:
        raise ValueError(f"Survival CSV requires group, time, and event columns; got {list(cols)}")
    grouped: dict[str, dict] = {}
    for g, t, e in zip(cols[gk], cols[tk], cols[ek]):
        key = str(g)
        bucket = grouped.setdefault(key, {"label": key, "times": [], "events": []})
        bucket["times"].append(float(t))
        bucket["events"].append(bool(int(float(e))) if not isinstance(e, bool) else e)
    max_t = max(max(b["times"]) for b in grouped.values())
    ticks = np.linspace(0.0, max_t, 5).tolist()
    return {
        "groups": list(grouped.values()),
        "p_value": None,
        "at_risk_times": ticks,
        "xlim": [0.0, max_t * 1.03],
    }


def _normalize(d: dict) -> dict:
    if not d["groups"]:
        raise ValueError("groups must be non-empty")
    for idx, g in enumerate(d["groups"]):
        for req in ("label", "times", "events"):
            if req not in g:
                raise ValueError(f"groups[{idx}] missing required key '{req}'")
        ts = np.asarray(g["times"], dtype=float)
        ev = np.asarray(g["events"], dtype=bool)
        if ts.size == 0 or ts.shape != ev.shape:
            raise ValueError(f"groups[{idx}] times and events must be non-empty arrays of equal length")
        if np.any(~np.isfinite(ts)) or np.any(ts < 0):
            raise ValueError(f"groups[{idx}] times must be finite and non-negative")
    return d


def adapt_data(raw=None) -> dict:
    return io.adapt_template_data(
        raw, default_data, DATA_SCHEMA, csv_adapter=_csv_adapter, normalizer=_normalize
    )


def draw(data=None):
    """Kaplan-Meier step retention curves with 95% CI ribbons, censors, and log-rank p."""
    d = adapt_data(data)
    color_cycle = [style.BLUE, style.TEAL, style.RED, style.PURPLE, style.GOLD]
    groups = []
    for idx, g in enumerate(d["groups"]):
        groups.append(dict(
            label=str(g["label"]),
            times=np.asarray(g["times"], dtype=float),
            events=np.asarray(g["events"], dtype=bool),
            color=color_cycle[idx % len(color_cycle)],
        ))

    fig, ax = plt.subplots(figsize=style.figsize(2.80))
    fig.subplots_adjust(left=0.11, right=0.96, bottom=0.19, top=0.87)

    res = charts.km_survival(
        ax,
        groups,
        show_ci=bool(d.get("show_ci", True)),
        show_censor=bool(d.get("show_censor", True)),
        p_value=d.get("p_value"),
        at_risk_times=d.get("at_risk_times"),
        xlabel=d["xlabel"],
        ylabel=d["ylabel"],
    )
    if d.get("xlim") is not None:
        ax.set_xlim(float(d["xlim"][0]), float(d["xlim"][1]))
    if d.get("at_risk_times") is not None:
        ax.set_xticks(d["at_risk_times"])
    ax.set_title(d["title"])

    first_lab = groups[0]["label"]
    ar_vals = res.get("at_risk", {}).get(first_lab, [])
    mid_idx = min(2, len(ar_vals) - 1) if ar_vals else 0
    stats = {
        "ours_final_surv": style.r_half(float(res["curves"][0]["surv"][-1]), 3),
        "base_final_surv": style.r_half(float(res["curves"][-1]["surv"][-1]), 3),
        "at_risk_t12_ours": int(ar_vals[mid_idx]) if ar_vals else 0,
    }
    return fig, stats


if __name__ == "__main__":
    run_cli(draw, __file__)
