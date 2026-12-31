# Complete 10-Family Chart Type Atlas (`T1`–`T60`)

[Back to README](../README.md) · [USAGE.md](../USAGE.md) · [SKILL.md](../SKILL.md) · [Landscapes](landscapes.md) · [Diagrams](diagrams.md)

An authoritative, question-first routing guide across all **60 showcase templates (`T1`–`T60`, plus `T0` starter = 61 runnable scripts)** and **109 `figkit` v0.8.0 exports** — organized cleanly into **10 quantitative, landscape & schematic families** preserving upstream IDs `T0`–`T22` (including `T14`–`T22` sweeps, scaling laws, and 2D/3D loss landscapes) alongside all 38 atomic, mechanistic, diagnostic, and Codex-absorbed evaluation templates (`T23`–`T60`).

Every template shares `research-figures`'s exact lightweight `plt.subplots` layout, switches cleanly across **2 Style Families (`classic` 4-side box | `modern` open-spine Brewing palette) × 3 Background Palettes (`warm` | `cool` | `white`) = 6 presets** (including shorthands `classic_warm`..`modern_white` and tailored monotonic `landscape_stops`), supports optional **`--font cm|times`**, accepts real user data (`dict`/`.json`/`.npz`/`.csv`/`.tsv`) via `python -m figkit` or `figkit.render_template()`, and passes strict dual-engine QA + WCAG 2.1 AA (`0` overlaps, `0` clipping, `0` Type 3 fonts, `0` raster images).

---

## 1. Decision Tree: "What Question Are You Answering?"

Start from the **scientific claim**, then pick the exact family & atomic primitive:

```text
What is the primary visual argument?
├─ Family 1 · Bars, Ablations & Rankings
│   ├─ Redraw table (family bars + sweep) / N×M grouped bars + leaderboard  ──► T5, T12
│   ├─ Stacked positive error decomposition beside an independent bound     ──► T16 (gap_and_bound)
│   ├─ Factorial crossover curves paired with per-method peak settings      ──► T22 (crossover_and_peaks)
│   ├─ Component ablation drop (−Δ) from full model (vertical/horizontal)   ──► T35 (ablation_deltas)
│   ├─ Signed +/− deltas, GSEA NES, or attribution bars from 0 spine        ──► T44 (diverging_bars)
│   ├─ Pastel-column grouped bars with bar-top diamond dashed trend         ──► T52 / charts.grouped_trend_bars()
│   ├─ Multi-component horizontal stacked bars + totals + WCAG segment text ──► T56 (component_bars)
│   ├─ Slim benchmark tracks + near-zero dots + random target ticks         ──► T58 (benchmark_tracks)
│   ├─ Directed before→after endpoint arrows with ±Δ callouts & sample n    ──► T59 (directed_change)
│   └─ Summary bars + replicate dots / additive waterfall bridge            ──► charts.bar_strip() / waterfall_bars()
│
├─ Family 2 · Curves, Scaling, Trade-offs & Survival
│   ├─ Noisy trace + rolling mean / optimum / log-log scaling               ──► T1
│   ├─ Linear interpolation between checkpoints (gain vs. barrier)          ──► T2  (shade_interp)
│   ├─ Closed-form theory vs. simulation / step schedule + residuals        ──► T10, T11
│   ├─ Opposing gain vs. denominator-explicit share over one sweep          ──► T14 (gain_and_share)
│   ├─ Multi-group trends on common axis + log-log scaling-law fits         ──► T17 (scaling_laws)
│   ├─ Rank/budget recovery + IQR + plateau + optional traces/events + †    ──► T24 (recovery_curves)
│   ├─ Two competing states crossing over a knob / step axis                ──► T26 (crossing_curves)
│   ├─ Dual-Y trade-off (WCAG color-locked left vs. right y-axes)           ──► T47 (dual_y_curves)
│   ├─ Stepwise Kaplan-Meier survival / retention + 95% CI + censors + p    ──► T48 (km_survival)
│   └─ Paired trajectories diverging from shared start + gap + checkpoint Δ ──► T55 (paired_divergence)
│
├─ Family 3 · Distributions & Statistical Significance
│   ├─ Full sample spread (raincloud / violin / box / strip) + p-brackets   ──► T31 (raincloud + sig_bracket)
│   ├─ Stacked overlapping KDE densities across 4–12 layers/epochs/cohorts  ──► T45 (ridgeline)
│   ├─ Focus+context peak-highlighted multi-family KDE (faded tails)        ──► T52 / charts.peak_kde_curves()
│   ├─ Pastel-column grouped violins + cased medians + horizontal band      ──► T52 / charts.grouped_violin_band()
│   └─ 1D swarm dots across shaded threshold zones + pass-rate proportion   ──► T57 (threshold_swarm)
│
├─ Family 4 · Effect Sizes, Intervals & Paired Comparisons
│   ├─ Subgroup effect sizes & 95% CIs (linear or log HR/OR) + † ref        ──► T32 (forest_plot)
│   ├─ Multi-model two-segment interval matrix + summary + † ref            ──► T23 (dumbbell_matrix)
│   ├─ Zero-crossing polarity flip (negative vs. positive CIs)              ──► T27 (polarity_dumbbell)
│   ├─ Ordered categories + distant reference pair / multi-order log dots   ──► T6, T9
│   └─ Paired before/after shift (individual repelled vs. grouped means)    ──► T4, T30 (group_slope)
│
├─ Family 5 · Matrices, Heatmaps & Diagnostic Evaluation
│   ├─ Inclusion matrix paired with row-mean update-weight staircase        ──► T15 (update_weights)
│   ├─ Column-normalized dual-polarity ↑/↓ benchmark table + % Gain row     ──► T41 (benchmark_heatmap)
│   ├─ 2D bubble/dot matrix encoding size (freq/sig) + color (effect)       ──► T42 (dot_matrix)
│   ├─ Multi-model × multi-task paired horizontal bar matrix + threshold    ──► T54 (paired_bar_matrix)
│   ├─ Signed/unsigned vector heatmap + 2D linear regression scatter        ──► T13
│   ├─ Pure-vector confusion matrix (counts or %, optional margin totals)   ──► T39 (confusion_matrix)
│   ├─ Classifier ROC/PR with 95% CI + reliability/calibration (ECE)        ──► T37 (roc_panel), T38 (calibration_panel)
│   └─ 2×2 shared-depth layer diagnostics + multi-order symlog gap          ──► T60 (charts.symlog_gap_panel)
│
├─ Family 6 · Scatter, Discovery & Multi-Objective Trade-offs
│   ├─ Differential volcano plot (log2 FC vs. −log10 p + repelled top-k)    ──► T43 (volcano_plot)
│   ├─ Efficiency/cost vs. accuracy Pareto frontier + dominated shading     ──► T34 (pareto_frontier)
│   └─ 2D cluster/UMAP scatter + halo centroids + optional ROI gate         ──► charts.cluster_scatter()
│
├─ Family 7 · Radar & Multi-Metric Profiles
│   └─ ≥5 heterogeneous benchmarks on normalized polygonal polar radar      ──► T33 (radar_axes + radar_plot)
│
├─ Family 8 · Composition, Area Timelines & Flows
│   ├─ Print-safe hatched 100% stacked composition bars                     ──► T36 (stacked_composition)
│   ├─ Cumulative / 100% share / stream area + staggered milestone events   ──► T46 (stacked_area)
│   └─ Cubic Bezier energy-vs-gain alluvial flow / unit-area P = M × q      ──► T25 (alluvial_ribbon), T28 (area_product_panel)
│
├─ Family 9 · 2D/3D Loss Landscapes, Trajectories & Discrete States
│   ├─ 2D loss contour landscape + trajectory average + aligned curve       ──► T3
│   ├─ Orthogonal floor (z=0) & wall (x=cut) loss slices sharing one scale  ──► T18 (landscape.contour_map)
│   ├─ Intersecting 3D dual parameter-space slices + seam verification      ──► T19 (landscape.dual_slices)
│   ├─ Single 2D grid as contour map + 3D loss-height surface               ──► T20 (landscape.loss_scale + plot_surface)
│   ├─ Multi-trajectory discrete state occupancy vector raster              ──► T29 (state_raster)
│   └─ 2D oblique 3D-projected layered probability ridge waterfall          ──► T51 (charts.ridge_waterfall_3d)
│
└─ Family 10 · Deterministic Vector Schematics, Timelines & Manifolds
    ├─ Frameless valley cross-section & oblique conceptual schematic        ──► T21 (valley_schematic)
    ├─ Multi-stage ML architecture / pipeline (boxes, trapezoids, MLP, etc.)──► T40 (figkit.schematics)
    ├─ 2D dual-manifold KDE contours + curved trajectory vs. shortcut       ──► T49 (schematics.manifold_contour)
    ├─ Horizontal experimental / training protocol timeline + brackets      ──► T50 (schematics.protocol_timeline)
    ├─ 3D oblique linear subspace plane + orthogonal projection + operator  ──► T53 (schematics.subspace_projection)
    ├─ 1D distribution shift & <-> divergence gap schematic                 ──► schematics.density_shift()
    ├─ Training LR schedule / layered evidence status map                   ──► T7, T8
    └─ Complex LaTeX-native TikZ or conceptual artwork                      ──► references/diagrams.md
```

---

## 2. Complete 10-Family Master Reference (`T1`–`T60` + Bonus Primitives)

### Family 1 · Bars, Ablations & Rankings

| ID | Template / Helper | Exact `figkit` API | Best Used For | Key Pitfalls to Avoid |
|---|---|---|---|---|
| **T5** | [`t5_paper_numbers.py`](../templates/t5_paper_numbers.py) | `style.label_values(..., yerr=, align_y=, log_mult=)` | Redrawing paper tables: family bars + checkpoint sweep | Truncating bar baseline from 0 silently; banker's rounding (`84.25→84.2`). |
| **T12** | [`t12_grouped_bars.py`](../templates/t12_grouped_bars.py) | `style.label_values()`, `style.group_brackets()` | $N$ methods × $M$ benchmarks + sorted horizontal leaderboard | Recoloring hero method across panels; inconsistent task weights. |
| **T16** | [`t16_gap_and_bound.py`](../templates/t16_gap_and_bound.py) | Stacked bars (`style.GOLD` vs `style.RED` in `modern`) + bound panel | Positive error decomposition (sampling vs. residual) beside an independent reweighting bound | Merging segments in `modern` where `ORANGE == RED` (use `style.GOLD` vs `style.RED`!). |
| **T22** | [`t22_crossover_and_peaks.py`](../templates/t22_crossover_and_peaks.py) | Factorial crossover curves + peak setting summary | Showing interaction reversals alongside each method's best sampled setting | Picking peak settings without reporting the sweep grid or denominator. |
| **T35** | [`t35_ablation_deltas.py`](../templates/t35_ablation_deltas.py) | `charts.ablation_deltas(..., yerr=, orient="v"\|"h")` | Alpha-graduated component ablation + signed `−Δ` drop arrows | Forgetting `yerr` (arrows colliding with error bars); omitting full-model baseline. |
| **T44** | [`t44_diverging_bars.py`](../templates/t44_diverging_bars.py) | `charts.diverging_bars(ax, labels, values, *, errors=, orient="h", ...)` | Signed `+/−` deltas, GSEA NES, or feature attributions around `0` | Hiding the `0` spine; using ASCII `-` or colliding labels with negative error bars. |
| **T52 (b)** | [`t52_peak_kde_grouped_summary.py`](../templates/t52_peak_kde_grouped_summary.py) | `charts.grouped_trend_bars(ax, groups, *, bar_width=0.48, show_diamonds=True, show_trend=True, fmt_pct=True)` | Pastel-column grouped rate bars with bar-top diamond markers, dashed intra-group trend connectors, and bold `%` labels | Squeezing 7+ 45°-rotated labels into <2.4 in width (causes bbox collisions under strict QA). |
| **T56** | [`t56_component_bars.py`](../templates/t56_component_bars.py) | `charts.component_bars(ax, labels, components, *, comp_labels=None, colors=None, show_totals=True, decimals=0, xlabel="", fontsize=7.8)` | Multi-component horizontal stacked decomposition (latency, rank, error, or token budget) with auto-WCAG segment values and right-hand totals | Crowding narrow segments with unreadable text (auto-threshold suppresses micro-segment labels cleanly). |
| **T58** | [`t58_benchmark_tracks.py`](../templates/t58_benchmark_tracks.py) | `charts.benchmark_tracks(ax, labels, values, *, targets=None, near_zero_thresh=2.0, colors=None, reference=None, value_label="Method", target_label="Random baseline", xlabel="Score (%)", digits=1, groups=None, column_labels=None, fontsize=7.8)` | Slim horizontal benchmark tracks with near-zero visual dots, random/chance target markers, and optional multi-group columns | Letting near-zero bars disappear visually without a dot indicator; mixing incomparable scales without column labels. |
| **T59** | [`t59_directed_change.py`](../templates/t59_directed_change.py) | `charts.directed_change(ax, labels, before, after, *, colors=None, bounds=None, names=("Before", "After"), xlabel="", ylabel="Score (%)", fmt_nd=1, suffix=" pp", sample_sizes=None, fontsize=7.8)` | Directed before→after intervention arrows (hollow origin → filled endpoint) with signed `±Δ` endpoint callouts and optional sample sizes | Using identical markers for before/after; letting arrow labels collide on very short deltas. |
| *Helper* | *(direct call)* | `charts.bar_strip(ax, groups, labels, *, error="sem", seed=0)` | Mean bar + SEM/SD + individual white-filled replicate dots | Bare dynamite bars hiding $n$ and outliers; always state $n$ & error type. |
| *Helper* | *(direct call)* | `charts.waterfall_bars(ax, labels, values, *, mode="bridge"\|"sorted", threshold=)` | Cumulative additive bridge (`Start→+Δ→−Δ→End`) or sorted response waterfall | Omitting responder threshold or baseline step connectors. |

### Family 2 · Curves, Scaling, Trade-offs & Survival

| ID | Template / Helper | Exact `figkit` API | Best Used For | Key Pitfalls to Avoid |
|---|---|---|---|---|
| **T1** | [`t1_curve_row.py`](../templates/t1_curve_row.py) | `style.bb()`, `dot()`, `halo()`, `DASH_S` | Noisy trajectory + rolling mean; optimum; log-log scaling | Trailing window leaking future events; crowded legend instead of direct labels. |
| **T2** | [`t2_interp.py`](../templates/t2_interp.py) | `style.shade_interp()`, `DASH`, `infobox()` | Linear interpolation between checkpoints (blue gain vs. barrier) | Computing chord at index midpoint instead of true $\alpha=0.5$. |
| **T10** | [`t10_theory_vs_sim.py`](../templates/t10_theory_vs_sim.py) | `DASH`, `DOT`, `DASH_S` | Closed-form theory curves vs. empirical simulation points | Conflating single-run noise with independent-seed SEM. |
| **T11** | [`t11_step_and_compare.py`](../templates/t11_step_and_compare.py) | `ax.step(..., where="post")`, right y-axis | Piecewise constant schedules + log-log residual comparison | Wrong `where` convention (`pre` vs. `post`); claiming power laws without fit CI. |
| **T14** | [`t14_gain_and_share.py`](../templates/t14_gain_and_share.py) | Shared-sweep dual panels (`style.align_xlabels()`, `check_row()`) | Opposing gain vs. denominator-explicit share trends over the same sweep | Omitting explicit denominators when plotting percentage shares. |
| **T17** | [`t17_scaling_laws.py`](../templates/t17_scaling_laws.py) | Multi-group sweep + log-log power-law fits | Comparing multiple groups on a common axis beside log-log scaling-law fits | Extrapolating power-law slopes without stating fit window or residuals. |
| **T24** | [`t24_lowrank_recovery.py`](../templates/t24_lowrank_recovery.py) | `charts.recovery_curves(..., traces=, events=, plateau_span=)` | Rank/budget recovery + IQR + plateau + faded individual traces + milestones + `†` ref | Unlabeled shaded band (IQR vs. CI); hiding heterogeneous per-seed traces. |
| **T26** | [`t26_crossing_feedback.py`](../templates/t26_crossing_feedback.py) | `charts.crossing_curves(..., y1_ci=, y2_ci=, mark_crossing=True)` | Two competing state/feedback trajectories crossing over a knob | Omitting crossover coordinates or obscuring CIs near intersection. |
| **T47** | [`t47_dual_y_tradeoff.py`](../templates/t47_dual_y_tradeoff.py) | `charts.dual_y_curves(..., ref_band=, top_readouts=, legend_loc=)` | Opposing metrics on color-locked WCAG-safe left/right y-axes | Using faint alpha axis labels (< 4.5:1); placing legend over `top_readouts` (use `legend_loc="lower right"`). |
| **T48** | [`t48_survival_km.py`](../templates/t48_survival_km.py) | `charts.km_survival(..., show_ci=True, show_censor=True, p_value=, at_risk_times=)` | Stepwise Kaplan-Meier survival / time-to-event / retention curves | Drawing linear interpolation instead of `where="post"`; omitting censor marks or log-rank $p$. |
| **T55** | [`t55_paired_divergence.py`](../templates/t55_paired_divergence.py) | `charts.paired_divergence(ax, x, y_a, y_b, *, label_a="Original", label_b="Edited", checkpoints=None, shade_gap=True, xlabel="Layer", ylabel="Candidate margin (logits)", digits=2, start_note=None, fontsize=7.8)` | Paired layer/step trajectories diverging from a shared origin (e.g., original vs. edited logit margin) with shaded gap and checkpoint `Δ` readouts | Letting checkpoint callouts collide with curves or failing to note identical initial state (`start_note`). |

### Family 3 · Distributions & Statistical Significance

| ID | Template / Helper | Exact `figkit` API | Best Used For | Key Pitfalls to Avoid |
|---|---|---|---|---|
| **T31** | [`t31_raincloud_sig.py`](../templates/t31_raincloud_sig.py) | `charts.raincloud(..., mode="raincloud"\|"violin"\|"box"\|"strip")`, `sig_bracket()`, `p_stars()` | Sample distribution + IQR + raw jitter + mean diamond + significance brackets | Hiding bimodal/skewed spread behind bars; omitting $n$, test, or multiple-testing correction. |
| **T45** | [`t45_ridgeline_density.py`](../templates/t45_ridgeline_density.py) | `charts.ridgeline(ax, groups, labels, *, overlap=0.55, show_medians=True)` | Comparing 4–12 ordered distributions (layers, epochs, doses, cohorts) | Too much vertical overlap hiding peaks; inconsistent x-limits across ridges. |
| **T52 (a)** | [`t52_peak_kde_grouped_summary.py`](../templates/t52_peak_kde_grouped_summary.py) | `charts.peak_kde_curves(ax, x_grid, curves, *, focus_halfwidth=0.12, tail_alpha=0.38, core_lw=2.4, legend_groups=)` | Focus+context multi-family KDE curves (faded tails, bold filled peak core, vertical dotted peak drop lines, black-outlined peak dots, frameless multi-section legend) | Drawing all 10 curves at full saturation (turns into spaghetti); omitting peak drop lines or section headers. |
| **T52 (c)** | [`t52_peak_kde_grouped_summary.py`](../templates/t52_peak_kde_grouped_summary.py) | `charts.grouped_violin_band(ax, groups, *, band_range=, band_label=, width=0.68)` | Pastel-column grouped symmetric pure-NumPy KDE violins with white-cased dark median bars + full-width dashed horizontal range band (`24–42%`) | Letting the right-edge `band_label` collide with the rightmost violin (built-in headroom handles this cleanly). |
| **T57** | [`t57_threshold_swarm.py`](../templates/t57_threshold_swarm.py) | `charts.threshold_swarm(ax, values, *, groups=None, threshold=80.0, threshold_label="Threshold", colors=None, marker_size=5.5, percent=True, decimals=None, xlabel="", xlim=None, show_means=False, show_proportion=True, mean_decimals=1, fontsize=7.5)` | 1D horizontal swarm scatter across shaded below/above threshold zones with automatic pass-rate proportion and optional group means | Overplotting dense points without jitter/swarm packing; leaving the decision cutoff unlabeled. |

### Family 4 · Effect Sizes, Intervals & Paired Comparisons

| ID | Template / Helper | Exact `figkit` API | Best Used For | Key Pitfalls to Avoid |
|---|---|---|---|---|
| **T4** | [`t4_slope.py`](../templates/t4_slope.py) | `style.repel(..., bounds=...)`, `dot()` | Individual paired before/after shifts with dense endpoints | Shrinking label fonts instead of repelling text while keeping dots at exact values. |
| **T6** | [`t6_lollipop_broken.py`](../templates/t6_lollipop_broken.py) | `style.break_marks()`, `align_xlabels()` | Ordered categories alongside a distant reference pair | Hiding observations inside the broken interval; breaking axes when ratio matters. |
| **T9** | [`t9_category_log.py`](../templates/t9_category_log.py) | `THEME["region_alt"]`, `NullFormatter()` | Positive quantities spanning $\ge 3$ orders of magnitude in zones | Plotting zeros/missing on log axes; noisy minor tick labels. |
| **T23** | [`t23_dumbbell_matrix.py`](../templates/t23_dumbbell_matrix.py) | `charts.dumbbell_matrix(..., groups=, summary_row=, ref_row=)` | Multi-model two-segment intervals + summary + inverted mark + `†` ref | Mixing independent reference model into group mean. |
| **T27** | [`t27_polarity_dumbbell.py`](../templates/t27_polarity_dumbbell.py) | `charts.polarity_dumbbell(..., neg_ci=, pos_ci=, ref_idx=)` | Zero-crossing paired steering / polarity reversal with 95% CIs | Using identical markers for negative vs. positive poles (breaks grayscale). |
| **T30** | [`t30_paired_group_slope.py`](../templates/t30_paired_group_slope.py) | `charts.group_slope(..., line_alpha=0.38)` | Faded individual paired trajectories behind bold group means | Connecting unpaired samples; omitting group heterogeneity. |
| **T32** | [`t32_forest_ci.py`](../templates/t32_forest_ci.py) | `charts.forest_plot(..., ref=, ref_idx=, log_x=False, show_values=False)` | Subgroup effect sizes & 95% CIs (linear $\Delta$ or log HR/OR around `ref=1.0`) | Leaving CI level or null reference undefined. |

### Family 5 · Matrices, Heatmaps & Diagnostic Evaluation

| ID | Template / Helper | Exact `figkit` API | Best Used For | Key Pitfalls to Avoid |
|---|---|---|---|---|
| **T13** | [`t13_heatmap_scatter.py`](../templates/t13_heatmap_scatter.py) | `pcolormesh`, `diverging_cmap()`, `TwoSlopeNorm`, `contrast_text()` | Signed/unsigned vector heatmap + 2D linear regression scatter | Using raster `imshow`; `-0.0` labels; implying causation from Pearson $r$. |
| **T15** | [`t15_update_weights.py`](../templates/t15_update_weights.py) | Inclusion matrix (`pcolormesh`) + row-mean staircase (`step`) | Visualizing window/sample inclusion alongside resulting update-weight staircase | Omitting normalization or misaligning matrix rows with staircase steps. |
| **T37** | [`t37_roc_pr_curves.py`](../templates/t37_roc_pr_curves.py) | `charts.roc_panel(..., show_chance=True, fill_ci=True)` | ROC / PR discrimination curves + 95% CI + AUC + `is_ref` | Showing ROC alone on extreme class imbalance without noting prevalence. |
| **T38** | [`t38_calibration_reliability.py`](../templates/t38_calibration_reliability.py) | `charts.calibration_panel(..., shade_gap_idx=0)` | Reliability diagram (confidence vs. accuracy) + ECE gap shading | Omitting bin count/strategy or the $y=x$ calibration diagonal. |
| **T39** | [`t39_confusion_matrix.py`](../templates/t39_confusion_matrix.py) | `charts.confusion_matrix(..., normalize=, show_margins=False)` | Pure-vector `pcolormesh` count or `%` confusion matrix + optional `(n=...)` margins | Raster `imshow`; omitting count vs. row-normalized percentage note. |
| **T41** | [`t41_benchmark_heatmap.py`](../templates/t41_benchmark_heatmap.py) | `charts.benchmark_heatmap(..., higher_better=, hero_rows=, summary_row=, col_margins=, row_margins=)` | Column-normalized dual-polarity (`↑`/`↓`) benchmark table + hero outline + unshaded `% Gain` row | Single shared scale across incompatible metrics; raster `imshow`; low-contrast summary ink. |
| **T42** | [`t42_dot_matrix.py`](../templates/t42_dot_matrix.py) | `charts.dot_matrix(..., size_range=, show_colorbar=True, show_size_legend=True)` | 2D grid encoding TWO metrics per cell: area (frequency/sig) + color (effect/mean) | Crowding subplot title into top size legend (`bbox_to_anchor=(0.5, 1.02)` — leave top headroom!). |
| **T54** | [`t54_paired_bar_matrix.py`](../templates/t54_paired_bar_matrix.py) | `charts.paired_bar_matrix(ax, rows, cols, upper_vals, lower_vals, *, groups=None, ref_rows=None, upper_label="State change", lower_label="Score change", threshold=50.0, xlabel="Item-specific share (%)", colors=None, show_delta=False, fontsize=7.8)` | Multi-model × multi-task paired horizontal bar matrix (upper vs. lower metric per cell, dashed threshold line, grouped shading, `†` ref rows) | Mixing reference rows into model group blocks; omitting threshold or upper/lower legend labels. |
| **T60** | [`t60_layer_diagnostics.py`](../templates/t60_layer_diagnostics.py) | `charts.symlog_gap_panel(ax, x, series, *, ref_y=0.0, ref_label=None, ref_color=None, linthresh=10.0, ylim=None, yticks=None, ylabel="", xlabel="", gap_callout=None, legend=False)` | 2×2 shared-depth diagnostic grid pairing overlap, fitting residual, curvature, and multi-order symlog suboptimality gap (`0` to `1000+` on one axis) | Collapsing `ORANGE == RED` in `modern` (built-in `symlog_gap_panel` auto-uses `SLATE`/`GOLD`/`RED` with WCAG-safe callout inks); omitting `linthresh` on symlog. |

### Family 6 · Scatter, Discovery & Multi-Objective Trade-offs

| ID | Template / Helper | Exact `figkit` API | Best Used For | Key Pitfalls to Avoid |
|---|---|---|---|---|
| **T34** | [`t34_pareto_frontier.py`](../templates/t34_pareto_frontier.py) | `charts.pareto_frontier(..., log_x=True, shade_dominated=True, is_ref=)` | Efficiency (latency/FLOPs/VRAM) vs. accuracy frontier + `†` ref | Omitting hardware/batch cost units; overlapping frontier labels. |
| **T43** | [`t43_volcano_plot.py`](../templates/t43_volcano_plot.py) | `charts.volcano_plot(..., x_thresh=1.0, p_thresh=0.05, top_k=6)` | Differential analysis (`log2 FC` / $\Delta$ vs. $-\log_{10} p$) with dashed cutoffs + repelled halo labels | Cluttered overlapping hit labels; missing multiple-testing ($q$/FDR) disclosure. |
| *Helper* | *(direct call)* | `charts.cluster_scatter(ax, x, y, clusters, *, show_centroids=True, gate=)` | 2D UMAP/t-SNE/PCA/flow scatter + halo centroid labels + optional ROI gate box | Detached 10-entry color legend instead of direct centroid labels. |

### Family 7 · Radar & Multi-Metric Profiles

| ID | Template / Helper | Exact `figkit` API | Best Used For | Key Pitfalls to Avoid |
|---|---|---|---|---|
| **T33** | [`t33_radar_profile.py`](../templates/t33_radar_profile.py) | `charts.radar_axes(..., show_spoke_ticks=False)`, `radar_plot(..., is_ref=)` | Multi-benchmark capability profile ($\ge 5$ metrics, per-spoke bounds, optional per-spoke ticks) | >4 overlapping polygons; unnormalized heterogeneous axes without stated bounds. |

### Family 8 · Composition, Area Timelines & Flows

| ID | Template / Helper | Exact `figkit` API | Best Used For | Key Pitfalls to Avoid |
|---|---|---|---|---|
| **T25** | [`t25_alluvial_ribbon.py`](../templates/t25_alluvial_ribbon.py) | `charts.alluvial_ribbon(..., min_interior_share=8.0)` | Pure-vector cubic Bezier redistribution between left & right shares | Non-100% totals; unreadable text jammed into narrow ribbons. |
| **T28** | [`t28_area_product.py`](../templates/t28_area_product.py) | `charts.area_product_panel(ax, M, q, ...)` | Unit-area square decomposition of multiplicative probability $P = M \times q$ | Letting text overflow tiny sub-rectangles. |
| **T36** | [`t36_hatched_composition.py`](../templates/t36_hatched_composition.py) | `charts.stacked_composition(..., hatches=)`, `charts.hatch_legend_handles()` | Print-safe 100% stacked composition (color + hatch + WCAG interior `%`) | Using pie charts; color-only slices unreadable in grayscale print. |
| **T46** | [`t46_event_area_timeline.py`](../templates/t46_event_area_timeline.py) | `charts.stacked_area(..., hatches=, normalize=, baseline="zero"\|"sym", events=, direct_labels=)` | Cumulative hatched area, 100% share area, or streamgraph + staggered milestone events | Hatch polygon border clutter; milestone labels colliding with curve peaks. |

### Family 9 · 2D/3D Loss Landscapes, Trajectories & Discrete States

| ID | Template / Helper | Exact `figkit` API | Best Used For | Key Pitfalls to Avoid |
|---|---|---|---|---|
| **T3** | [`t3_landscape_row.py`](../templates/t3_landscape_row.py) | `style.tint_cmap()`, `no_grid()`, `set_box_aspect(1)` | 2D loss surface + optimization trajectory + average point | Using `fig.colorbar(ax=...)` (shrinks box height); comparing local-min color scales across panels. |
| **T18** | [`t18_orthogonal_slices.py`](../templates/t18_orthogonal_slices.py) | `landscape.loss_scale()`, `landscape.contour_map()`, `landscape.check_slices()` | Side-by-side floor ($z=0$) & wall ($x=\text{cut}$) orthogonal loss slices sharing one scale & seam | Transposing square grids silently; omitting seam check (`atol`). See [`landscapes.md`](landscapes.md). |
| **T19** | [`t19_dual_slice_3d.py`](../templates/t19_dual_slice_3d.py) | `landscape.loss_scale()`, `landscape.dual_slices(ax, x, y, z, xy, yz, cut, scale, *, atol)` | Intersecting 3D parameter-space loss slices with orthographic camera, manual depth order & seam line | Changing camera quadrant without checking occlusion order; skipping `style.save()` 3D label bbox protection. |
| **T20** | [`t20_loss_surface.py`](../templates/t20_loss_surface.py) | `landscape.loss_scale()`, `landscape.contour_map()`, `landscape.camera()`, `ax.plot_surface(..., shade=False)` | Single 2D loss grid as an equal-aspect contour map paired with a 3D loss-height surface | Using `shade=True` lighting that distorts quantitative loss colors; implying unmeasured curvature. |
| **T29** | [`t29_trajectory_raster.py`](../templates/t29_trajectory_raster.py) | `charts.state_raster(ax, tracks, ...)` | Pure-vector `broken_barh` discrete top-1 state occupancy across layers/steps | >4 indistinguishable state colors; missing state legend. |
| **T51** | [`t51_perspective_ridge_waterfall.py`](../templates/t51_perspective_ridge_waterfall.py) | `charts.ridge_waterfall_3d(ax, x, layers_a, layers_b=None, *, true_idx=, fpcl_idx=, fjc_idx=, stage_rail=, callout=, deeper_arrow=)` | 2D oblique 3D-projected dual-series layered probability waterfall (pure-vector gradient fade, front peak dots, ground-truth `^`, `FPCL`/`FJC` milestones, `Pre-Brewing`/`Brewing` gradient rail, vector ✓/✗ callout) | Using clunky `mplot3d` or raster gradients (fails 0-raster QA); using Unicode emoji ✓/✗ (fails Type 3 font QA — built-in `DrawingArea` badge is 100% vector!). |

### Family 10 · Deterministic Vector Schematics, Timelines & Manifolds

| ID | Template / Helper | Exact `figkit` API | Best Used For | Key Pitfalls to Avoid |
|---|---|---|---|---|
| **T7** | [`t7_schedule.py`](../templates/t7_schedule.py) | `THEME["band"]`, shared-y `labelleft=False` | LR decay, warm-up, branching, and intervention windows | Ambiguous x-axis units (fraction vs. steps); claiming compute savings without FLOPs. |
| **T8** | [`t8_layers.py`](../templates/t8_layers.py) | `style.contrast_text()`, `THEME["dark"]` | Hypothesis / evidence status across layers | Letting bar lengths imply numerical values; conflating untested vs. falsified. |
| **T21** | [`t21_valley_schematic.py`](../templates/t21_valley_schematic.py) | `style.THEME["valley_fill"]`, `landscape.camera()` | Frameless conceptual symmetric/asymmetric valley cross-sections & oblique schematic | Presenting conceptual schematics as measured data; using `legend_face` fill (invisible on white — use `valley_fill`!). |
| **T40** | [`t40_method_schematic.py`](../templates/t40_method_schematic.py) | `schematics.*` (`setup_canvas`, `stage_band`, `flow_box`, `flow_node`, `tensor_stack`, `trapezoid_box`, `mlp_icon`, `feature_bar`, `matrix_icon`, `token_strip`, `roi_frame`, `flow_arrow`) | Deterministic pure-vector ML architecture / pipeline diagram | Hand-guessed arrow coords instead of anchors; light arrow label colors failing WCAG AA. |
| **T49** | [`t49_manifold_schematic.py`](../templates/t49_manifold_schematic.py) | `schematics.manifold_contour(ax, clouds, *, trajectory=, shortcut=, milestones=)` | 2D pure-NumPy dual-manifold KDE contours + curved target path vs. dashed shortcut | Unlabeled trajectories; heavy point clouds hiding contour levels. |
| **T50** | [`t50_protocol_timeline.py`](../templates/t50_protocol_timeline.py) | `schematics.protocol_timeline(ax, stages, *, arrows=True, brackets=)` | Horizontal experimental / clinical / training protocol timeline + phase brackets | Crowding >6 long stage descriptions into single-column width. |
| **T53** | [`t53_subspace_projection.py`](../templates/t53_subspace_projection.py) | `schematics.subspace_projection(ax, *, states=..., transform=..., normal=(0.0, 0.0, 1.0), plane_label="Subspace", plane_symbol="$S$", ortho_label=r"$n \in S^\perp$", transform_label="T", fontsize=8.5)` | Pure-vector 2D oblique 3D linear subspace plane $S$, orthogonal normal $n \in S^\perp$, drop projections, and curved operator transform $T$ | Using raster `mplot3d` surfaces instead of clean 2D projected vector geometry; letting math labels collide with projection drop lines. |
| *Helper* | *(direct call)* | `schematics.density_shift(ax, x, curves, *, labels=, gap_pair=)` | 1D distribution-shift schematic (prior vs. counterfactual vs. target + `<->` gap) | Overlapping `<->` label with curves; missing legend. |

---

## 3. Multi-Panel Information Architecture & Free Atomic Composition

### 3.1 The 4-Row Anti-Redundancy Trap Table (from `nature-figure`)
Covering any single panel in a multi-panel figure must leave an **irrecoverable gap**. Follow **Overview → Deviation → Relationship**:

| Redundancy Trap | Example | Concrete Fix in `research-figures` |
|---|---|---|
| **Absolute + Absolute** | Stacked `%` bar + `%` heatmap of the same table | Keep `T36` stacked bar; replace heatmap with diverging Z-score/delta (`T13` or `T41` `% Gain`) |
| **Subset of Parent** | Single-category ranked bar repeating one slice of panel (a) | Swap for a relationship or discovery plot (`T43` volcano, `T34` Pareto, or `T13` scatter) |
| **Two Correlated Rankings** | Two bar charts ranking methods on tightly correlated metrics | Merge into `T41` benchmark heatmap, `T42` dot matrix, or `T47` dual-Y trade-off |
| **Different Chart, Same Data** | Pie chart + stacked bar of identical proportions | Drop the pie chart entirely; pair `T36` with `T44` diverging bars or `T31` raincloud |

### 3.2 Four Lightweight Multi-Panel Archetypes (Zero Layout Bloat)

| Archetype | Grid Recipe (`plt.subplots` / `GridSpec`) | Runnable Example / Companion Helpers |
|---|---|---|
| **1. Quantitative Row** | `plt.subplots(1, 3, figsize=style.figsize(2.55))` | [`examples/compose_atomic.py`](../examples/compose_atomic.py) (`raincloud` + `forest_plot` + `calibration_panel`) + `style.align_xlabels()` |
| **2. Schematic-Led Composite** | `GridSpec(2, 2, height_ratios=[0.95, 1.0])` (top `gs[0, :]` = schematic/timeline, bottom = 2 quant panels sharing exact color map) | [`examples/compose_schematic_composite.py`](../examples/compose_schematic_composite.py) (`protocol_timeline` + `volcano_plot` + `diverging_bars`) |
| **3. Small-Multiple Grid** | `plt.subplots(2, 4)` + `style.outer_labels_only(axes, xlabel, ylabel)` + `style.bottom_legend(fig)` | Stage×Task trajectories (`T24`), multi-facet ablations (`T35`), composition grids (`T36`), or 2×2 shared-depth diagnostics ([`T60`](../templates/t60_layer_diagnostics.py)) |
| **4. Multi-Metric + Legend Column** | `GridSpec(1, 4, width_ratios=[1, 1, 1, 0.65])` + `charts.legend_panel(axes[-1], ...)` | Dense benchmark bar rows (`T12`) or orthogonal Color × Hatch legends (`hatch_legend_handles()`) |

### 3.3 Ergonomic `style` Helpers for Multi-Panel Polish
- `style.apply(theme="warm", venue=None, font="cm", *, style=None)` — switches seamlessly across all 6 `(style, theme)` presets (`classic` | `modern` × `warm` | `cool` | `white`, or shorthands `classic_warm`..`modern_white`), automatically loading tailored `landscape_stops` and `valley_fill`.
- `style.outer_labels_only(axes, xlabel=..., ylabel=...)` — strips interior tick/axis labels on 1D or 2D subplot grids (correctly detects vertical `plt.subplots(R, 1)` stacks).
- `style.bottom_legend(fig, handles=..., labels=..., ncol=..., y=-0.02)` — clean centered shared bottom legend.
- `style.add_ref_band(ax, lo, hi, orientation="h"|"v", label=...)` — pale equivalence/tolerance band.
- `style.group_brackets(ax, groups, y=-0.16)` — pure-vector hierarchical x-axis brackets (set `ax.xaxis.labelpad = 22` if paired with an `xlabel`).

---

## 4. Statistical & Visual Rigor Checklist

1. **Sample size & replicates**: State $n$ and replicate type (random seeds, CV folds, or biological replicates) on the axis or in the caption.
2. **Center & spread definitions**: Explicitly define whether bars/bands show SD, SEM, IQR, or 95% CI.
3. **Statistical tests**: With `sig_bracket()` / `p_stars()` / `volcano_plot()` / `km_survival()`, state the exact test, sidedness, and multiple-comparison correction (Holm–Bonferroni, BH-FDR).
4. **Reference isolation (`†`)**: Visually isolate independent reference models (`ref_row`, `ref_rows`, `ref_idx`, `is_ref`) with hollow markers / dashed lines and exclude them from group means.
5. **Exact rounding & minus signs**: Format every plotted number and `STATS` entry via `style.r_half()` / `fmt_num()` / `fmt_pct()` (`Decimal` `ROUND_HALF_UP` + Unicode minus `−`, zero `-0.0`).
6. **Zero-defect automated QA**: Run `style.save(..., svg=True, audit=True, venue=..., check_wcag=True, strict=True)` (`0` MPL/PDF overlaps, `0` clipping, `0` Type 3 fonts, `0` unexpected rasters, WCAG AA $\ge 4.5{:}1$, `min_printed_pt >= 6.3`, plus automatic 3D rotated-label bbox protection).
