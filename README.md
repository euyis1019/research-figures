# research-figures

One unified, publication-quality Matplotlib figure & deterministic vector schematic toolkit for ML/scientific papers and technical blogs — powered by **`figkit` v0.8.0** (109 exports across `style`, `charts`, `schematics`, `landscape`, `io`, `registry`, `qa`). Ships **61 runnable data-driven templates (`T0` starter + `T1`–`T60` symmetrical 30×2 showcase gallery)**, a **2×3 symmetric Style×Theme engine** (`classic` retro editorial [default] and `modern` low-glare academic Brewing × `warm` / `cool` / `white`), native **2D & 3D loss-landscape slicing (`figkit.landscape`)**, Computer Modern (`cm`) + optional `Times New Roman + STIX`, 9 exact venue widths, universal CSV/JSON/NPZ/dict data adapters, and automated dual-engine Matplotlib + PyMuPDF + WCAG 2.1 AA QA.

[Gallery](#gallery--23-style-system) · [2×3 Style Presets](#two-style-families--three-palettes) · [All 60 Templates](#complete-template-catalog-t1t60) · [Highlights](#highlights-2d3d-loss-landscapes--22-layer-diagnostics) · [How to Use](#how-to-use) · [Use on Your Own Data](#how-to-use-on-your-own-data) · [Agent Skill](SKILL.md) · [References](#quality-assurance-agent-skill-references--license)

---

## Gallery & 2×3 Style System

### Two Style Families × Three Palettes

`style.apply(theme, venue=..., font=..., style=...)` switches **only** the axes frame, background, monotonic landscape stops, and semantic color palette while preserving the exact same lightweight `plt.subplots` layout across all 6 presets (shorthand names `classic_warm`..`modern_white` also work):

![2x3 Style x Theme Showcase](templates/figs/gallery_styles.png)

| Style Family | Axes Frame & Palette Identity | `warm` | `cool` | `white` |
|---|---|---|---|---|
| **`classic`** *(default)* | Full 4-side crisp box (`spines_top_right=True`), Hägele/Song editorial red/blue hues (`#d83611`, `#3879e0`, `#262626` ink) | `#eee7dd` panel, white grid (`classic_warm`) | `#eaeaf2` panel, white grid (`classic_cool`) | `#ffffff` panel, `#dce4ee` grid, `#2466d6` blue (`classic_white`) |
| **`modern`** *(Brewing academic)* | Open top/right Tufte spines (`spines_top_right=False`), slate-navy ink (`#172E45`) & 5 low-glare colors (`#215D9C`, `#B64C20`, `#03776F`, `#7852A0`, `#C08A1E`) | `#f7f3ec` warm paper, `#e6dfd3` grid (`modern_warm`) | `#f1f5f9` cool slate, `#dde6ef` grid (`modern_cool`) | `#ffffff` pure canvas, `#e3ebf2` grid, `#7490a9` spines (`modern_white`) |

### Full 60-Template Gallery (`T1`–`T60`, 30×2 Grid)

![Classic warm 60-template gallery](templates/figs/gallery.png)

> Need a pure-white low-glare proceedings palette? Browse the full **[Modern Academic White Gallery (`modern / white`, `T1`–`T60`)](templates/figs/gallery_white.png)**.

### Highlights: 2D/3D Loss Landscapes & 2×2 Layer Diagnostics

- **2D & 3D Parameter-Space Loss Landscapes (`T18`–`T21`, [`references/landscapes.md`](references/landscapes.md))**: Orthogonal floor/wall contour maps (`T18`), intersecting 3D dual slices with verified seam checks (`T19`), 2D contour + 3D loss-height surface (`T20`), and valley geometry schematics (`T21`) — all powered by [`figkit/landscape.py`](figkit/landscape.py) with tailored 4-stop monotonic `landscape_stops` across all 6 presets and automatic 3D rotated-label bbox protection in `style.save()`.
- **Shared-Depth 2×2 Layer Diagnostics & Symlog Gap ([`T60`](templates/t60_layer_diagnostics.py))**: Unified multi-panel diagnostic template (inspired by Fig. 2 of Guo et al., *IF-Merge*, [arXiv:2612.32898](https://arxiv.org/abs/2612.32898)) pairing subspace overlap, fitting residuals, output curvature, and `charts.symlog_gap_panel()` across transformer depth — natively accepting CSV/JSON/NPZ block summaries for any block count $n \ge 2$ across all 6 presets:

| Classic Editorial Warm (`classic / warm`, default) | Modern Academic White (`modern / white`, Brewing palette) |
|---|---|
| [![T60 layer diagnostics classic warm](templates/figs/t60_layer_diagnostics.png)](templates/t60_layer_diagnostics.py) | [![T60 layer diagnostics modern white](templates/figs/white/t60_layer_diagnostics.png)](templates/t60_layer_diagnostics.py) |

---

## Complete Template Catalog (`T1`–`T60`)

Every template (`T0`–`T60`) runs out of the box on synthetic data, exposes `DATA_SCHEMA` / `default_data()` / `adapt_data()` / `draw(data=None)`, supports all 6 `(style, theme)` presets + `--font cm|times` + 9 venue widths, and passes strict dual-engine QA (`--audit`). Upstream IDs `T0`–`T22` are preserved verbatim; atomic, mechanistic & diagnostic templates occupy `T23`–`T60`.

### 1. Curves, Sweeps, Scaling & Trajectories

| ID | Template | Purpose | Native Input |
|---|---|---|---|
| **T1** | [`t1_curve_row.py`](templates/t1_curve_row.py) | 1×3 training curves: noisy trace + rolling mean, optimum with direct labels, and log-log scaling | `JSON / NPZ / dict` |
| **T2** | [`t2_interp.py`](templates/t2_interp.py) | Linear checkpoint interpolation loss vs. chord (blue gain below, red/orange barrier above) | `CSV / JSON / NPZ` |
| **T7** | [`t7_schedule.py`](templates/t7_schedule.py) | Shared-y learning-rate schedule, active window bands, and branching trajectories | `JSON / NPZ / dict` |
| **T10** | [`t10_theory_vs_sim.py`](templates/t10_theory_vs_sim.py) | Closed-form theory curves (dashed/dotted) overlaid with empirical simulation error bars | `CSV / JSON / NPZ` |
| **T11** | [`t11_step_and_compare.py`](templates/t11_step_and_compare.py) | Piecewise constant step function (`where="post"`) beside a right-axis log-log residual sweep | `CSV / JSON / NPZ` |
| **T14** | [`t14_gain_and_share.py`](templates/t14_gain_and_share.py) | Opposing gain vs. denominator-explicit share curves across a shared hyperparameter sweep | `CSV / JSON / NPZ` |
| **T17** | [`t17_scaling_laws.py`](templates/t17_scaling_laws.py) | Multi-group trends on a common axis paired with log-log scaling-law fits | `CSV / JSON / NPZ` |
| **T24** | [`t24_lowrank_recovery.py`](templates/t24_lowrank_recovery.py) | Rank/budget recovery curves with IQR band, plateau, optional traces/events & `†` ref (`recovery_curves`) | `CSV / JSON / NPZ` |
| **T26** | [`t26_crossing_feedback.py`](templates/t26_crossing_feedback.py) | Two competing state-feedback trajectories crossing over a control knob with CIs (`crossing_curves`) | `CSV / JSON / NPZ` |
| **T47** | [`t47_dual_y_tradeoff.py`](templates/t47_dual_y_tradeoff.py) | Color-locked WCAG-safe dual-Y trade-off (`twinx()`) with equivalence band & top readouts (`dual_y_curves`) | `CSV / JSON / NPZ` |
| **T48** | [`t48_survival_km.py`](templates/t48_survival_km.py) | Stepwise Kaplan-Meier survival / retention curves with 95% CIs, `+` censors & log-rank $p$ (`km_survival`) | `CSV / JSON / NPZ` |
| **T55** | [`t55_paired_divergence.py`](templates/t55_paired_divergence.py) | Paired minimal-edit trajectory divergence with shaded gap, checkpoints & `Δ` callouts (`paired_divergence`) | `CSV / JSON / NPZ` |

### 2. 2D & 3D Loss Landscapes

| ID | Template | Purpose | Native Input |
|---|---|---|---|
| **T3** | [`t3_landscape_row.py`](templates/t3_landscape_row.py) | Equal-aspect 2D loss contours + trajectory average diamonds aligned beside an ordinary curve | `JSON / NPZ / dict` |
| **T18** | [`t18_orthogonal_slices.py`](templates/t18_orthogonal_slices.py) | Floor ($z=0$) and wall ($x=\text{cut}$) orthogonal loss slices sharing one `loss_scale()` & seam | `NPZ / JSON / dict` |
| **T19** | [`t19_dual_slice_3d.py`](templates/t19_dual_slice_3d.py) | Two intersecting 3D parameter-space loss slices with manual depth order & seam verification (`dual_slices`) | `NPZ / JSON / dict` |
| **T20** | [`t20_loss_surface.py`](templates/t20_loss_surface.py) | One 2D loss grid rendered side-by-side as an equal-aspect contour map and a 3D loss-height surface | `NPZ / JSON / dict` |
| **T21** | [`t21_valley_schematic.py`](templates/t21_valley_schematic.py) | Frameless symmetric/asymmetric valley cross-sections & oblique schematic (`valley_fill`) | `JSON / dict` |

### 3. Comparisons, Ablations, Rankings & Distributions

| ID | Template | Purpose | Native Input |
|---|---|---|---|
| **T4** | [`t4_slope.py`](templates/t4_slope.py) | Paired before/after slope chart with bounded repelled labels and leader lines | `CSV / JSON / NPZ` |
| **T5** | [`t5_paper_numbers.py`](templates/t5_paper_numbers.py) | Paper table redraw: same-family light→dark bars paired with a checkpoint sweep | `CSV / JSON / NPZ` |
| **T6** | [`t6_lollipop_broken.py`](templates/t6_lollipop_broken.py) | Ordered lollipop chart paired with a broken-y-axis distant reference dot plot | `CSV / JSON / NPZ` |
| **T9** | [`t9_category_log.py`](templates/t9_category_log.py) | Positive category dot plot spanning multiple orders of magnitude on a zoned log axis | `CSV / JSON / NPZ` |
| **T12** | [`t12_grouped_bars.py`](templates/t12_grouped_bars.py) | Multi-benchmark grouped bars ($N$ methods × $M$ tasks) paired with a sorted horizontal leaderboard | `CSV / JSON / NPZ` |
| **T16** | [`t16_gap_and_bound.py`](templates/t16_gap_and_bound.py) | Stacked positive error components beside an independent distance/reweighting bound | `CSV / JSON / NPZ` |
| **T22** | [`t22_crossover_and_peaks.py`](templates/t22_crossover_and_peaks.py) | Factorial crossover curves paired with each method's best sampled peak setting | `CSV / JSON / NPZ` |
| **T23** | [`t23_dumbbell_matrix.py`](templates/t23_dumbbell_matrix.py) | Multi-model two-segment milestone interval matrix + summary row + `†` ref (`dumbbell_matrix`) | `CSV / JSON / NPZ` |
| **T27** | [`t27_polarity_dumbbell.py`](templates/t27_polarity_dumbbell.py) | Zero-crossing paired polarity-reversal intervals with 95% CIs & `†` ref (`polarity_dumbbell`) | `CSV / JSON / NPZ` |
| **T30** | [`t30_paired_group_slope.py`](templates/t30_paired_group_slope.py) | Faded individual paired trajectories behind bold group-mean slopes (`group_slope`) | `CSV / JSON / NPZ` |
| **T31** | [`t31_raincloud_sig.py`](templates/t31_raincloud_sig.py) | Raincloud / violin / box / strip distributions (pure-NumPy KDE) + significance brackets (`raincloud`) | `CSV (col/grp) / JSON` |
| **T32** | [`t32_forest_ci.py`](templates/t32_forest_ci.py) | Subgroup effect-size 95% CI forest plot (linear or log HR/OR) + `†` ref (`forest_plot`) | `CSV / JSON / NPZ` |
| **T33** | [`t33_radar_profile.py`](templates/t33_radar_profile.py) | Normalized polygonal polar radar (≥5 heterogeneous benchmarks) + `†` ref (`radar_axes`, `radar_plot`) | `CSV / JSON / NPZ` |
| **T34** | [`t34_pareto_frontier.py`](templates/t34_pareto_frontier.py) | Efficiency (log-cost) vs. accuracy Pareto frontier with dominated shading & `†` ref (`pareto_frontier`) | `CSV / JSON / NPZ` |
| **T35** | [`t35_ablation_deltas.py`](templates/t35_ablation_deltas.py) | Alpha-graduated component ablation bars with full-model baseline & `−Δ` drop arrows (`ablation_deltas`) | `CSV / JSON / NPZ` |
| **T44** | [`t44_diverging_bars.py`](templates/t44_diverging_bars.py) | Signed `+/−` diverging delta / attribution bars extending from an explicit `0` spine (`diverging_bars`) | `CSV / JSON / NPZ` |
| **T45** | [`t45_ridgeline_density.py`](templates/t45_ridgeline_density.py) | Stacked overlapping pure-NumPy KDE ridgelines across 4–12 layers, epochs, or cohorts (`ridgeline`) | `CSV (col/grp) / JSON` |
| **T52** | [`t52_peak_kde_grouped_summary.py`](templates/t52_peak_kde_grouped_summary.py) | 3-family focus+context peak KDE (`peak_kde_curves`) over grouped trend bars & violins with target band | `JSON / NPZ / dict` |
| **T56** | [`t56_component_bars.py`](templates/t56_component_bars.py) | Horizontal stacked count bars with row totals & WCAG interior segment values (`component_bars`) | `CSV (matrix) / JSON` |
| **T57** | [`t57_threshold_swarm.py`](templates/t57_threshold_swarm.py) | 1D vertical-dodged exact beeswarm against a threshold with pass-rate callout (`threshold_swarm`) | `CSV / JSON / NPZ` |
| **T58** | [`t58_benchmark_tracks.py`](templates/t58_benchmark_tracks.py) | Slim horizontal benchmark tracks with target ticks and honest near-zero dots (`benchmark_tracks`) | `CSV / JSON / NPZ` |
| **T59** | [`t59_directed_change.py`](templates/t59_directed_change.py) | Before→after directed displacement arrows with signed `±Δ` callouts (`directed_change`) | `CSV / JSON / NPZ` |

### 4. Matrices, Composition & Layer Evolution

| ID | Template | Purpose | Native Input |
|---|---|---|---|
| **T8** | [`t8_layers.py`](templates/t8_layers.py) | Layered hypothesis / evidence status bars with WCAG-contrasted interior status text | `CSV / JSON / NPZ` |
| **T13** | [`t13_heatmap_scatter.py`](templates/t13_heatmap_scatter.py) | Pure-vector `pcolormesh` signed/unsigned heatmap paired with a 2D linear regression scatter | `CSV (matrix) / JSON` |
| **T15** | [`t15_update_weights.py`](templates/t15_update_weights.py) | Binary/continuous inclusion matrix paired with its row-mean update-weight staircase | `JSON / NPZ / dict` |
| **T25** | [`t25_alluvial_ribbon.py`](templates/t25_alluvial_ribbon.py) | Pure-vector cubic Bezier alluvial ribbons linking left shares to right shares (`alluvial_ribbon`) | `CSV / JSON / NPZ` |
| **T28** | [`t28_area_product.py`](templates/t28_area_product.py) | Unit-area square decomposition visualizing multiplicative probabilities $P = M \times q$ (`area_product_panel`) | `CSV / JSON / NPZ` |
| **T29** | [`t29_trajectory_raster.py`](templates/t29_trajectory_raster.py) | Multi-trajectory discrete state occupancy vector raster via `broken_barh` (`state_raster`) | `CSV (matrix) / JSON` |
| **T36** | [`t36_hatched_composition.py`](templates/t36_hatched_composition.py) | Print-safe 100% stacked composition bars combining color, hatch & WCAG `%` labels (`stacked_composition`) | `CSV (matrix) / JSON` |
| **T41** | [`t41_benchmark_heatmap.py`](templates/t41_benchmark_heatmap.py) | Column-normalized dual-polarity (`↑`/`↓`) benchmark heatmap table + hero outline + `% Gain` (`benchmark_heatmap`) | `CSV (matrix) / JSON` |
| **T42** | [`t42_dot_matrix.py`](templates/t42_dot_matrix.py) | 2D bubble/dot matrix encoding frequency/significance (area) and effect size (color) (`dot_matrix`) | `CSV (matrix) / JSON` |
| **T46** | [`t46_event_area_timeline.py`](templates/t46_event_area_timeline.py) | Print-safe hatched cumulative / 100% share / stream area timeline + milestones (`stacked_area`) | `CSV / JSON / NPZ` |
| **T51** | [`t51_perspective_ridge_waterfall.py`](templates/t51_perspective_ridge_waterfall.py) | 2D oblique 3D-projected dual-series layered probability waterfall + `FPCL`/`FJC` + ✓/✗ badge (`ridge_waterfall_3d`) | `JSON / NPZ / dict` |
| **T54** | [`t54_paired_bar_matrix.py`](templates/t54_paired_bar_matrix.py) | Model × task small-multiples matrix stacking paired upper/lower bars + 50% rule & `†` ref (`paired_bar_matrix`) | `CSV / JSON / NPZ` |

### 5. Diagnostics & Statistical Discovery

| ID | Template | Purpose | Native Input |
|---|---|---|---|
| **T37** | [`t37_roc_pr_curves.py`](templates/t37_roc_pr_curves.py) | ROC / PR discrimination curves with 95% CI ribbons, chance diagonal, AUC & `†` ref (`roc_panel`) | `CSV / JSON / NPZ` |
| **T38** | [`t38_calibration_reliability.py`](templates/t38_calibration_reliability.py) | Calibration reliability diagram (confidence vs. accuracy) with ECE gap shading (`calibration_panel`) | `CSV / JSON / NPZ` |
| **T39** | [`t39_confusion_matrix.py`](templates/t39_confusion_matrix.py) | Pure-vector `pcolormesh` count or row-normalized confusion matrix + optional `(n=...)` margins (`confusion_matrix`) | `CSV (matrix) / JSON` |
| **T43** | [`t43_volcano_plot.py`](templates/t43_volcano_plot.py) | Differential volcano plot ($\log_2$ FC vs. $-\log_{10} p$) with cutoffs & repelled top-$k$ halo labels (`volcano_plot`) | `CSV / JSON / NPZ` |
| **T60** | [`t60_layer_diagnostics.py`](templates/t60_layer_diagnostics.py) | 2×2 shared-depth diagnostic grid (overlap, residual, curvature, symlog suboptimality gap via `symlog_gap_panel`) | `CSV / JSON / NPZ` |

### 6. Deterministic Pure-Vector Schematics & Geometric Diagrams

| ID | Template | Purpose | Native Input |
|---|---|---|---|
| **T40** | [`t40_method_schematic.py`](templates/t40_method_schematic.py) | Anchor-linked ML architecture / pipeline schematic (boxes, tensor stacks, trapezoids, MLPs) (`figkit.schematics`) | `JSON / dict` |
| **T49** | [`t49_manifold_schematic.py`](templates/t49_manifold_schematic.py) | 2D pure-NumPy dual-manifold KDE contours + curved grounded path vs. dashed shortcut (`manifold_contour`) | `JSON / NPZ / dict` |
| **T50** | [`t50_protocol_timeline.py`](templates/t50_protocol_timeline.py) | Horizontal experimental / training protocol timeline with milestone nodes & phase brackets (`protocol_timeline`) | `CSV / JSON / NPZ` |
| **T53** | [`t53_subspace_projection.py`](templates/t53_subspace_projection.py) | 3D oblique linear subspace plane $S$, orthogonal normal $S^\perp$, drop projections & operator $T$ (`subspace_projection`) | `JSON / dict` |

---

## How to Use

### Install

Python 3.9+, `matplotlib >= 3.8`, `numpy >= 1.24` (optional dual-engine QA extras: `PyMuPDF >= 1.23`, `Pillow >= 10.0`). LaTeX is **not** required.

```bash
# Editable install (also registers `figkit` console entry point alongside `python -m figkit`)
pip install -e ".[qa]"
```

### Quickstart, Unified CLI & Galleries

```bash
# List all 61 templates (t0–t60), optionally filtered by family (bars, curves, comparison,
# distribution, matrix, composition, diagnostics, evolution, landscape, schematic, starter)
python -m figkit list
python -m figkit list --family landscape

# Render any template in any of the 6 (style, theme) presets + optional font & venue width
python -m figkit render t18 --style classic --theme warm --out-dir ./preview --audit
python -m figkit render t54 --style modern --theme white --font times --venue acl --out-dir ./preview --audit --print-sim
python -m figkit render t60 --style modern --theme white --venue cvpr --out-dir ./preview --audit
python -m figkit render t53 --theme modern_cool --venue nature --out-dir ./preview --audit

# Run any template script directly
python templates/t59_directed_change.py --style modern --theme white --venue acl --audit --out-dir ./preview

# Rebuild 60-template contact sheets (30×2 grid) and the 2×3 style showcase
python -m figkit gallery --style classic --theme warm --audit --out-dir templates/figs
python -m figkit gallery --style modern --theme white --audit --out-dir templates/figs/white
python templates/make_gallery.py --styles-sheet --out-dir templates/figs

# Run the full regression & QA test suite
python -m unittest discover -s tests -v
```

Supported `--venue` widths (`VENUE_W`, 9 presets): `neurips`, `iclr`, `icml`, `acl`, `emnlp`, `aaai`, `cvpr`, `nature`, `science`.

---

## How to Use On Your Own Data

Every template (`T0`–`T60`) and both composition examples share one data contract (`DATA_SCHEMA`, `default_data()`, `adapt_data()`, `draw(data=None)`). Pick the workflow matching your artifact:

### 1. Tabular Benchmarks, Ablations, Sweeps & Layer Diagnostics (`.csv` / `.tsv`)

**48 of 61 templates** load `.csv`/`.tsv` directly (`41` flat-column adapters like `t14`/`t16`/`t17`/`t22`/`t54`/`t59`/`t60`, `2` tidy-group distribution adapters `t31`/`t45`, and `7` labeled-matrix adapters `t13`/`t29`/`t36`/`t39`/`t41`/`t42`/`t56`):

```bash
# Step 1: Inspect the expected schema
python -m figkit schema t60
# Step 2: Export default JSON as a reference (or prepare a CSV matching column names)
python -m figkit dump-data t60 -o my_blocks.json
# Step 3: Inject your CSV/JSON and render with strict QA + grayscale print simulation
python -m figkit render t60 --data my_blocks.csv \
  --style modern --theme white --font times --venue acl --name fig2_diag --out-dir ./figs --audit --print-sim
```

### 2. Experimental Trajectories & Partial Overrides (`.json` / Python `dict`)

Pass a full or **partial** Python `dict` (recursively merged over `default_data()` via `figkit.merge_data()`) directly to `figkit.render_template()`:

```python
import figkit

res = figkit.render_template(
    "t59",
    data={
        "labels": ["Math", "Code", "QA", "Safety"],
        "before": [61.2, 54.0, 72.5, 81.0],
        "after": [68.4, 61.8, 76.1, 84.5],
    },
    style="modern",
    theme="white",
    venue="acl",
    out_dir="figs",
    stem="fig4_change",
    svg=True,
    audit=True,
    print_sim=True,
)
print(res["paths"], res["audit"]["PASS"])
```

### 3. 2D & 3D Loss Landscapes & Hessian Slices (`.npz` / NumPy arrays)

Save your evaluated 2D grids `xy[ny, nx]` (at $z=0$) and `yz[nz, ny]` (at $x=\text{cut}$) along with `x`, `y`, `z`, `cut` (and optional trajectories `path`, `tail`, `decay`) into an `.npz` archive and render directly, or call `figkit.landscape` in Python:

```bash
python -m figkit render t19 --data my_slices.npz --style modern --theme white --venue icml --out-dir ./figs --audit
```

```python
import matplotlib.pyplot as plt
from figkit import landscape, style
from templates._landscape_demo import x, y, z, xy, yz, cut

style.apply("white", style="modern")        # monotonic Brewing landscape_stops
scale = landscape.loss_scale(xy, yz)
fig = plt.figure(figsize=(6.4, 4.6))
ax = fig.add_subplot(projection="3d", computed_zorder=False)
seam_err = landscape.dual_slices(ax, x, y, z, xy, yz, cut, scale, atol=1e-12)
ax.set(xlabel="Direction x", ylabel="Direction y", zlabel="Direction z")
fig.colorbar(scale, cax=fig.add_axes([0.88, 0.25, 0.02, 0.5]), label="Loss (nats)")
style.save(fig, "my_dual_slices", outdir="figs", svg=True, audit=True, close=True)
```

### 4. Custom Multi-Panel Paper Figures & Pure-Vector Schematics

- **New paper script**: Copy [`templates/t0_skeleton.py`](templates/t0_skeleton.py) alongside `figkit/`.
- **Free atomic composition**: Combine any of the **44 `figkit.charts.*`**, **16 `figkit.schematics.*`**, or **5 `figkit.landscape.*`** primitives on standard `plt.subplots` / `GridSpec` — see [`examples/compose_atomic.py`](examples/compose_atomic.py) and [`examples/compose_schematic_composite.py`](examples/compose_schematic_composite.py).
- **Live palette rule**: Always call `style.apply(theme, venue=..., font=..., style=...)` **before** reading `style.BLUE` / `style.RED` / `style.INK` / `style.palette()` so all 6 `(style, theme)` presets stay in sync.
- **Deterministic schematics & diagrams**: Read [`references/diagrams.md`](references/diagrams.md) for the 16 anchor-linked `figkit.schematics` primitives, TikZ/Mermaid conventions, and conceptual diagram prompts.

---

## Quality Assurance, Agent Skill, References & License

- **Dual-Engine Automated QA (`figkit.qa`)**: Passing `--audit` (or `style.save(..., svg=True, audit=True, venue=..., check_wcag=True, strict=True)`) checks Matplotlib bounding boxes, PyMuPDF PDF glyph spans, clipped words, Type 3 fonts (`0`), unexpected raster images (`0`), minimum printed font size (`>= 6.3 pt`), editable SVG text (`svg.fonttype="none"`), 3D rotated-label bbox inclusion, and WCAG 2.1 AA contrast (`>= 4.5:1`), plus optional grayscale print simulation (`--print-sim`).
- **Use as an AI Coding Agent Skill**: Point your agent at [`SKILL.md`](SKILL.md) (progressive-disclosure trigger gate, Figure Contract, `T1`–`T60` routing, 109-export API reference, and mandatory QA checklist) backed by 16 behavioral test cases in [`evals/evals.json`](evals/evals.json).

| File | Purpose |
|---|---|
| [`SKILL.md`](SKILL.md) | Progressive-disclosure Agent Skill entry: trigger gate, Figure Contract, `T1`–`T60` routing & full 109-export API |
| [`USAGE.md`](USAGE.md) | Complete CLI flags, `figkit.io` format/adapter rules (CSV/JSON/NPZ/dict), and 2×3 preset guide |
| [`references/chart_type_atlas.md`](references/chart_type_atlas.md) | Complete 10-family decision tree across `T1`–`T60` + bonus helpers (`bar_strip`, `waterfall_bars`, `cluster_scatter`, `density_shift`) |
| [`references/landscapes.md`](references/landscapes.md) | 2D & 3D loss-landscape coordinate conventions, seam checks, 6-preset `landscape_stops` & `.npz` workflow |
| [`references/diagrams.md`](references/diagrams.md) | Deterministic vector schematics (16 `figkit.schematics` primitives + `T40`/`T49`/`T50`/`T53`), TikZ, Mermaid & prompts |
| [`references/external_skills_synthesis.md`](references/external_skills_synthesis.md) | Clean-room technical synthesis of `figures4papers` & `nature-figure` methodologies and adoption ledger |
| [`evals/evals.json`](evals/evals.json) | 16 declarative behavioral evaluation cases for AI coding agents |

**Credits & License**: Editorial visual style follows Hägele et al. 2024 ([arXiv:2405.18392](https://arxiv.org/abs/2405.18392)) and Song et al. 2025 ([arXiv:2507.09846](https://arxiv.org/abs/2507.09846)); [`T60`](templates/t60_layer_diagnostics.py) draws visual inspiration from Fig. 2 of Guo et al., *IF-Merge* ([arXiv:2612.32898](https://arxiv.org/abs/2612.32898)). Built atop Yifu Guo's `research-figures` (MIT), with diagram prompt conventions adapted from Orchestra Research's `academic-plotting` (MIT, see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)), clean-room methodological synthesis of `lex8777/nature-skill` (MIT) and `ChenLiu-1996/figures4papers` (CC BY-NC 4.0 — concepts studied only, zero verbatim code copied), and Brewing low-glare academic palette integration. Released under the **MIT License** ([`LICENSE`](LICENSE)).
