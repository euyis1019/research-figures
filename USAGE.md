# `figkit` v0.8.0 Usage & Real-Data Injection Guide

[Back to README](README.md) · [SKILL.md](SKILL.md) · [Chart Type Atlas](references/chart_type_atlas.md) · [Landscapes](references/landscapes.md) · [Diagrams](references/diagrams.md)

Every template in `research-figures` (`T0`–`T60`, 61 runnable scripts) and both composition examples (`examples/compose_atomic.py`, `examples/compose_schematic_composite.py`) share a **single standardized data-driven interface** and a **2 × 3 Style×Theme engine**:

- **`--style {classic,modern}` × `--theme {warm,cool,white}`** (or shorthand `classic_warm`, `classic_cool`, `classic_white`, `modern_warm`, `modern_cool`, `modern_white`).
- `DATA_SCHEMA` — declarative schema describing every field, type, and requirement.
- `default_data()` — pure JSON-ready default dataset reproducing the verified showcase figure.
- `adapt_data(raw=None)` — validates and merges full/partial overrides (`dict`, `.json`, `.npz`, `.csv`, `.tsv`).
- `draw(data=None)` — draws strictly from adapted data and returns `(fig, stats)`.

---

## 30-Second Real-Data Workflow (`schema` → `dump-data` → `render`)

Turn any of the 61 templates (`t0`–`t60`) into a publication-ready figure from your own experimental numbers in 3 commands:

```bash
# 1. Discover templates (optionally filter by family: starter, curves, bars, comparison,
#    distribution, matrix, composition, diagnostics, evolution, landscape, schematic)
python -m figkit list
python -m figkit list --family landscape

# 2. Inspect a template's expected data fields, then export its default JSON as a starting point
python -m figkit schema t54
python -m figkit dump-data t54 -o my_matrix.json

# 3. Edit my_matrix.json (or supply your own .json / .csv / .tsv / .npz) and render with strict QA!
python -m figkit render t54 --data my_matrix.json \
  --style modern --theme white --font times --venue acl --name fig3_matrix --out-dir ./figs --audit --print-sim
```

> **Editable install (optional)**: Run `pip install -e ".[qa]"` once to also invoke `figkit list ...` directly on your PATH instead of `python -m figkit ...`.

---

## 2 Style Families × 3 Background Palettes (6 Presets)

| Style Family | Frame & Palette | `warm` | `cool` | `white` |
|---|---|---|---|---|
| **`classic`** *(default)* | Full 4-side crisp box (`spines_top_right=True`), classic Hägele/Song editorial red/blue hues | `classic_warm` (`#eee7dd`) | `classic_cool` (`#eaeaf2`) | `classic_white` (`#ffffff`, `#2466d6` blue) |
| **`modern`** *(Brewing)* | Open top/right Tufte spines (`spines_top_right=False`), `#172E45` ink + 5 low-glare academic hues | `modern_warm` (`#f7f3ec`) | `modern_cool` (`#f1f5f9`) | `modern_white` (`#ffffff`, `#7490a9` spines) |

Pass either explicit flags (`--style modern --theme white` / `style.apply("white", style="modern")`) or shorthand (`--theme modern_white` / `style.apply("modern_white")`). Conflicting shorthand + `--style` raises `ValueError`. All 6 presets include tailored 4-stop monotonic `landscape_stops` (for `T18`–`T20` and `figkit.landscape.loss_scale()`) and crisp `valley_fill` (for `T21`).

---

## Entry Point 1: Unified CLI (`python -m figkit`)

All templates accept short IDs (`t18`, `T18`, `18`, `t54`) or full stems (`t54_paired_bar_matrix`).

| Command | Purpose & Common Flags |
|---|---|
| `python -m figkit list [--family NAME]` | Print all 61 templates (`t0`–`t60`) across 11 families with descriptions. |
| `python -m figkit schema <tpl>` | Print formatted `DATA_SCHEMA` (types, required flags, descriptions). |
| `python -m figkit dump-data <tpl> [-o PATH]` | Export `default_data()` as clean JSON (stdout or file). |
| `python -m figkit render <tpl> [options]` | Render PNG + editable PDF + editable SVG (default `--svg`). Key flags: `--data PATH`, `--style classic\|modern` (default `classic`), `--theme warm\|cool\|white` (or `classic_*`/`modern_*`, default `warm`), `--font cm\|times` (default `cm`), `--venue acl\|emnlp\|icml\|neurips\|iclr\|aaai\|cvpr\|nature\|science`, `--out-dir DIR`, `--name STEM`, `--svg`/`--no-svg`, `--audit`, `--print-sim`. |
| `python -m figkit gallery [options]` | Rebuild contact sheet(s) across `T1`–`T60` (30×2 grid): `--style`, `--theme` or `--all-themes`, `--font`, `--venue`, `--out-dir`, `--svg`/`--no-svg`, `--audit`. |

---

## Entry Point 2: Standalone Per-Template CLI

Every script in `templates/t0_skeleton.py`–`templates/t60_layer_diagnostics.py` runs directly with the same data and styling flags:

```bash
# Inspect schema or export a starter JSON directly from a template file
python templates/t41_benchmark_heatmap.py --schema
python templates/t41_benchmark_heatmap.py --dump-data bench.json

# Render directly from JSON, CSV, TSV, or NPZ in any of the 6 presets
python templates/t41_benchmark_heatmap.py --data bench.csv --style modern --theme white --venue acl --name fig2_table --out-dir ./figs --audit --print-sim
python templates/t19_dual_slice_3d.py --data my_slices.npz --style modern --theme white --venue icml --audit
python templates/t60_layer_diagnostics.py --data my_blocks.csv --style modern --theme white --venue cvpr --audit
python templates/t59_directed_change.py --data deltas.csv --theme modern_warm --font times --venue nature --audit
```

Positional theme (`python templates/t23_dumbbell_matrix.py white --audit` or `python templates/t23_dumbbell_matrix.py modern_white --audit`) remains 100% supported.

---

## Entry Point 3: One-Line Python API & Custom Multi-Panel Composition

### 3A. Render Any Template in One Call (`figkit.registry`)

```python
import figkit

# Discover templates and inspect schema / defaults
templates = figkit.list_templates(family="matrix")
schema = figkit.template_schema("t41")
defaults = figkit.template_default_data("t41")

# Partial override: only change the keys you want (merge_data fills the rest!)
result = figkit.render_template(
    "t41",
    data={
        "methods": ["Baseline A", "Baseline B", "Ours"],
        "cols": ["Acc ↑", "F1 ↑", "Latency ↓"],
        "values": [[78.4, 71.2, 42.5], [81.6, 74.8, 36.1], [85.9, 79.4, 24.8]],
        "higher_better": [True, True, False],
        "hero_rows": [2],
        "summary_row": [5.3, 6.1, 31.3],
    },
    style="modern",
    theme="white",
    font="cm",
    venue="acl",
    out_dir="figs",
    stem="fig2_bench",
    svg=True,
    audit=True,
    print_sim=True,
)
print(result["paths"], result["stats"], result["audit"]["PASS"])
```

`data=` accepts:
- `None` → canonical `default_data()`;
- a full or partial Python `dict` (recursively merged over `default_data()` via `figkit.merge_data()`; pass `{"_replace": True, ...}` inside any nested dict to replace it outright);
- a `str` or `Path` pointing to `.json`, `.npz`, `.csv`, or `.tsv`.

### 3B. Custom Multi-Panel Composition (`figkit.style` + `figkit.charts` + `figkit.schematics` + `figkit.landscape`)

```python
import matplotlib.pyplot as plt
from figkit import style, charts, schematics as sch, landscape

style.apply("white", venue="nature", font="cm", style="modern")  # or style.apply("modern_white", venue="nature")
fig, axes = plt.subplots(1, 2, figsize=style.figsize(2.5, col="full"), gridspec_kw=dict(wspace=0.42))
# Call any of the 44 charts.*, 16 schematics.*, or 5 landscape.* primitives on axes[0], axes[1]...
style.align_xlabels(fig, axes)
style.check_row(fig, axes)
style.save(fig, "fig_custom", outdir="figs", svg=True, audit=True, venue="nature", check_wcag=True, strict=True, close=True)
```

See runnable full scripts:
- [`examples/compose_atomic.py`](examples/compose_atomic.py) (`raincloud` + `forest_plot` + `calibration_panel`)
- [`examples/compose_schematic_composite.py`](examples/compose_schematic_composite.py) (`protocol_timeline` + `volcano_plot` + `diverging_bars`)
- [`references/landscapes.md`](references/landscapes.md) (`figkit.landscape` 2D/3D slicing & `.npz` workflow)

---

## Supported Input Formats & Adapters (`figkit.io`)

| Format | Loader Helper | Structure & Coverage (across all 61 templates `t0`–`t60`) |
|---|---|---|
| **Python `dict`** | `io.merge_data(defaults, override)` | All **61 / 61** templates. Full or partial recursive merge over `default_data()`; nested dicts merge key-by-key unless `"_replace": True` is set. |
| **JSON (`.json`)** | `io.load_data(path)` / `io.save_data(data, path)` | All **61 / 61** templates. Exact 1-to-1 match with `DATA_SCHEMA` (generate a valid starter file via `dump-data`). |
| **NumPy archive (`.npz`)** | `io.load_data(path)` | All **61 / 61** templates (primary format for 2D/3D grids `t18`, `t19`, `t20` and `t1`, `t3`, `t15`, `t51`, `t52`). Stores arrays by key; optional `"__meta__"` JSON string carries labels and metadata. |
| **CSV / TSV — Flat Columns** | `io.load_csv_columns(path)` | **41** column-oriented templates (`t0`, `t2`, `t4`–`t6`, `t8`–`t12`, `t14`, `t16`, `t17`, `t22`–`t28`, `t30`–`t35`, `t37`, `t38`, `t43`–`t48`, `t50`, `t54`, `t55`, `t57`–`t60`). Header row = column names, auto-casts ints/floats/bools. |
| **CSV / TSV — Tidy Groups** | `io.load_csv_groups(path, group_col, value_col)` | **2** distribution templates (`t31_raincloud_sig`, `t45_ridgeline_density` — both also support flat-column CSV). Two-column long format (`group,value`) → `{group_name: [values...]}`. |
| **CSV / TSV — Labeled Matrix** | `io.load_csv_matrix(path)` | **7** matrix/stacked templates (`t13`, `t29`, `t36`, `t39`, `t41`, `t42`, `t56`). First column = `row_labels`, header columns = `col_labels`, numeric body = 2D `values`. |

Total unique CSV/TSV-capable templates: **48 / 61**. Every template's `adapt_data()` runs `io.adapt_template_data(...)` with strict shape, length, and domain checks — malformed input raises a clear `ValueError` before plotting.
