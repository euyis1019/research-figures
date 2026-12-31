# External Skills Technical Synthesis: `figures4papers` & `nature-figure` (v0.4)

[Back to README](../README.md) · [SKILL.md](../SKILL.md) · [Chart Type Atlas](chart_type_atlas.md) · [Landscapes](landscapes.md) · [Diagrams](diagrams.md)

This self-contained synthesis distills our figure-by-figure and chart-by-chart methodological study of two open-source scientific plotting skill repositories (`ChenLiu-1996/figures4papers` — 30 Python scripts across 9 paper suites + 10 hybrid plates — and `lex8777/nature-skill/skills/nature-figure` — 10 Chart Type Atlas sheets, 5 gallery plates, 11 reference docs, and behavioral evals) unified with the Brewing white-background low-glare academic palette, and tracks the adoption ledger into `research-figures`.

> **Provenance & License Boundary**
> - **`ChenLiu-1996/figures4papers`** — Licensed under **CC BY-NC 4.0**. Studied strictly for chart taxonomies, layout idioms, and empirical ML/biomedical visualization recipes; **zero verbatim code or assets** were copied into `research-figures`.
> - **`lex8777/nature-skill` (`skills/nature-figure`)** — Licensed under **MIT License** (Copyright © 2026 Yuan Yizhe). Studied for its Figure Contract, 10-family Chart Type Atlas, 2026 *Nature* page archetypes, anti-redundancy architecture, QA contract, behavioral evals, and progressive-disclosure skill UX.
> - All new code (`figkit/{style,charts,schematics,qa}.py`, `T14`–`T41`, `examples/`) and documentation in `research-figures` are clean-room implementations natively built for our lightweight `plt.subplots` layout, 3-theme engine (`warm` / `cool` / Brewing `white`), optional `font="cm"|"times"`, and dual-engine Matplotlib + PyMuPDF + WCAG AA QA pipeline.

---

## 1. Key Findings from Both Exhaustive Audits

### 1.1 `ChenLiu-1996/figures4papers` (30 Scripts + 10 Hybrid Plates)
- **Scorecard vs. v0.3**: `6 COVERED` · `14 UPGRADE_EXISTING` · `10 MISSING_ATOMIC` (+ 4 hybrid schematic motifs).
- **Highest-value idioms extracted**:
  1. **Column-normalized dual-polarity benchmark heatmap tables** (`RNAGenScape`, `ophthal_review`): per-column `[vmin_j, vmax_j]` normalization with `↑`/`↓` polarity, hero row highlight, unshaded `% Gain` summary row, and marginal `(n=...)` counts.
  2. **Dual-Y trade-off curves** (`VIGIL`, `Dispersion`) with color-locked spines and top-strip composite readouts.
  3. **Event-annotated cumulative hatched area timelines** (`ophthal_review`) with staggered milestone arrows.
  4. **Conceptual ML & geometry schematics** (`VIGIL`, `ImmunoStruct`, `Dispersion`): 1D distribution shift + `<->` divergence gap, 2D dual-manifold KDE contours + trajectory vs. shortcut, and deterministic ML architecture icons (`trapezoid_box`, `mlp_icon`, `feature_bar`, `matrix_icon`, `token_strip`).
  5. **Ergonomic micro-idioms**: per-spoke heterogeneous radar ticks, `yerr`-aware / unified top-row bar labels (`align_y`), log-y multiplicative offsets, horizontal ablations, dual Color × Hatch legend handles, outer-edge-only grid labels, shared bottom legends, hierarchical group brackets, and `data_*.py` separation.

### 1.2 `lex8777/nature-skill/skills/nature-figure` (10 Atlas Sheets + 5 Gallery Plates + 11 Refs)
- **Scorecard vs. v0.3 (46 unique subtypes)**: `18 COVERED` · `12 UPGRADE_EXISTING` · `16 MISSING_ATOMIC`.
- **Highest-value idioms extracted**:
  1. **2D Bubble / Dot Matrix** (`atlas-10` Col 1, `Fig 4g`): simultaneous area (frequency/significance) + color (effect size) encoding.
  2. **Volcano Plot** (`atlas-04` Col 3, `Fig 4e`): signed effect vs. $-\log_{10}(p)$ with dashed cutoffs and repelled halo top-$k$ labels.
  3. **Signed Diverging Bars** (`atlas-01` Col 4, `Fig 4f/4k`): `+/−` delta/NES bars extending from an explicit `0` spine.
  4. **Ridgeline / Joyplot** (`atlas-06` Col 4): stacked overlapping pure-NumPy KDE densities across 4–12 ordered layers/epochs/cohorts.
  5. **Unified Stacked Area** (`atlas-08` Cols 2–4): 100% share, cumulative hatched, or stream area + direct labels & events.
  6. **Kaplan-Meier Step Survival** (`r-workflow.md`): `where="post"` + 95% CI ribbon + `+` censor ticks + log-rank $p$ `infobox()`.
  7. **Experimental / Training Protocol Timeline** (`Fig 3a, 5a`) + **Schematic-Led Composite** (`Fig 1a`) + bonus `bar_strip`, `waterfall_bars`, `cluster_scatter` (with ROI gate).
  8. **Skill UX & Rigor**: explicit "When to use / When NOT to load" gate, copy-pasteable 8-line Figure Contract + ML Statistics Minimum, 4-row Anti-Redundancy Trap→Fix table, Unified Method-Family Hue Ramp policy (`BLUES[0..2]` vs. `SLATE`/`REDS[0..2]`), and declarative `evals/evals.json`.
- **Competitive Moat Confirmed**: Direct visual inspection of `nature-figure`'s own gallery PNGs (`fig1`–`fig5`) and `atlas-03` exposed text/legend/axis collisions and `-0.0` bugs — proving why `research-figures`'s native `VENUE_W`, pure-vector `pcolormesh`, `fmt_num()`, and strict `figkit.qa` gate must never be relaxed.

---

## 2. Complete v0.4 Adoption Ledger (`research-figures`)

| External Source & Concept | Adopted Into `research-figures` v0.4 | Exact API / File |
|---|---|---|
| **Brewing low-glare white palette** | Dynamic `theme="white"` switching background, spines/grid & full palette cleanly + optional `font="times"` | `figkit/style.py` (`apply`, `palette`, `tint_cmap`, `diverging_cmap`, `contrast_text`) |
| **Brewing mechanistic idioms** | 8 pure atomic primitives (`T14`–`T21`) | `figkit/charts.py` (`dumbbell_matrix`..`group_slope`) + [`T23`](../templates/t23_dumbbell_matrix.py)–[`T30`](../templates/t30_paired_group_slope.py) |
| **Nature/Science widths + Phase 2–3 statistical & diagnostic plots** | 9 `VENUE_W` presets (`nature`, `science` + 7 ML venues) + 10 pure atomic templates (`T22`–`T31`) | `figkit/qa.py`, `figkit/charts.py`, `figkit/schematics.py`, [`T31`](../templates/t31_raincloud_sig.py)–[`T40`](../templates/t40_method_schematic.py) |
| **Column-normalized dual-polarity benchmark table** (`f4p` #22, `nature` T4) | `charts.benchmark_heatmap()` (0-raster `pcolormesh`, `↑`/`↓` polarity, hero outline, WCAG-checked `% Gain` row, margins) | `figkit/charts.py` + [`T41`](../templates/t41_benchmark_heatmap.py) |
| **2D Bubble / Dot Matrix** (`nature` `atlas-10` Col 1, `Fig 4g`) | `charts.dot_matrix()` (size + color + colorbar + top size legend) | `figkit/charts.py` + [`T42`](../templates/t42_dot_matrix.py) |
| **Volcano Plot** (`nature` `atlas-04` Col 3, `Fig 4e`) | `charts.volcano_plot()` (cutoffs + repelled halo top-$k$ labels) | `figkit/charts.py` + [`T43`](../templates/t43_volcano_plot.py) |
| **Signed Diverging / Delta Bars** (`nature` `atlas-01` Col 4, `Fig 4f/4k`) | `charts.diverging_bars()` (`+/−` from `0` spine + `fmt_num(..., sign=True)`) | `figkit/charts.py` + [`T44`](../templates/t44_diverging_bars.py) |
| **Ridgeline / Joyplot** (`nature` `atlas-06` Col 4) | `charts.ridgeline()` (pure-NumPy KDE stacked densities + medians) | `figkit/charts.py` + [`T45`](../templates/t45_ridgeline_density.py) |
| **Event-Annotated Hatched Stacked Area** (`f4p` #21 + `nature` `atlas-08` Cols 2–4) | `charts.stacked_area()` (100% share / cumulative hatched / stream + staggered events + WCAG direct labels) | `figkit/charts.py` + [`T46`](../templates/t46_event_area_timeline.py) |
| **Dual-Y Trade-off Curve** (`f4p` #27 + `nature` `Fig 1h`) | `charts.dual_y_curves()` (color-locked WCAG `twinx()`, optional `ref_band` & `top_readouts`) | `figkit/charts.py` + [`T47`](../templates/t47_dual_y_tradeoff.py) |
| **Kaplan-Meier Step Survival** (`nature` `r-workflow.md`) | `charts.km_survival()` (`where="post"` + 95% CI + `+` censors + log-rank $p$ infobox) | `figkit/charts.py` + [`T48`](../templates/t48_survival_km.py) |
| **2D Dual-Manifold KDE Contour & 1D Density Shift** (`f4p` #29) | `schematics.manifold_contour()` + `schematics.density_shift()` (pure-NumPy, 0-scipy) | `figkit/schematics.py` + [`T49`](../templates/t49_manifold_schematic.py) |
| **Experimental / Training Protocol Timeline** (`nature` `Fig 3a/5a`) | `schematics.protocol_timeline()` (milestone boxes + arrows + phase brackets) | `figkit/schematics.py` + [`T50`](../templates/t50_protocol_timeline.py) |
| **ML Architecture Icons & ROI Frame** (`f4p` assets + `nature` `Fig 1a`) | `trapezoid_box`, `mlp_icon`, `feature_bar`, `matrix_icon`, `token_strip`, `roi_frame` | `figkit/schematics.py` + [`references/diagrams.md`](diagrams.md) |
| **Bonus Atomic Helpers & Ergonomic Upgrades** (`f4p` + `nature`) | `bar_strip`, `waterfall_bars`, `cluster_scatter`, `hatch_legend_handles`, `outer_labels_only`, `bottom_legend`, `add_ref_band`, `group_brackets`; upgraded `label_values`, `raincloud(mode=)`, `forest_plot(log_x=, show_values=)`, `radar_axes(show_spoke_ticks=)`, `ablation_deltas(orient=)`, `recovery_curves(traces=, events=)`, `confusion_matrix(show_margins=)` | `figkit/style.py`, `figkit/charts.py` |
| **Schematic-Led Composite & Behavioral Evals** (`nature`) | Runnable 2-row composite demo + 10 declarative behavioral evals + upgraded progressive-disclosure `SKILL.md` & `README.md` | [`examples/compose_schematic_composite.py`](../examples/compose_schematic_composite.py), [`evals/evals.json`](../evals/evals.json), [`SKILL.md`](../SKILL.md), [`README.md`](../README.md) |

---

## 3. Deliberate Non-Adoptions (Preserving Our Competitive Moat)

1. **Heavy banner headers, column dividers, or bottom capsules**: Standard templates strictly keep `research-figures`'s clean lightweight `plt.subplots` layout.
2. **Slide-scale canvases (`figsize=(45, 12)`), raster `imshow` defaults, or `text.usetex=True`**: Every figure draws at native `VENUE_W`, stays 0-raster pure vector by default, requires zero LaTeX, and passes dual-engine QA + WCAG AA.
3. **Mandatory blocking `"Python or R?"` gate**: Keeps `research-figures` fast and frictionless for Python/Matplotlib users.
