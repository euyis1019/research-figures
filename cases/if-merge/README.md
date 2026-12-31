# IF-Merge · Figure 2

[Paper](https://arxiv.org/abs/2612.32898v1) · [Page 4](https://arxiv.org/pdf/2612.32898v1#page=4) · [Original figure (PDF)](figure2.pdf) · [Plotting code](make_figure.py) · [Block summaries](stats.json)

**Why can the best activation fit still miss the best prediction fit?** Guo et al. studied eight tasks on CLIP ViT-B/32, starting from Task Arithmetic. Read the panels in order, following the same transformer blocks from the input to the output.

[![Four panels showing task input overlap, remaining fit error, differences in curvature and the gap to the best two-sided fit](figure2.png)](figure2.pdf)

| Panel | What to look for |
|---|---|
| **(a) Input overlap** | The blue line tracks mean overlap across task pairs. The shaded band shows the range across pairs. Even late in the network the mean exceeds the dashed random-subspace reference. |
| **(b) Fitting residual** | The red squares mark the best activation fit. It leaves about 20–35% of the residual measured at the pretrained weights. Zero would mean reproducing every expert. |
| **(c) Output curvature** | Compare the green line across tasks with the dashed line from two disjoint sample sets of the same task. The two separate with depth. The blue line tracks the corresponding difference in input statistics. |
| **(d) Suboptimality** | The red circles show how far the activation fit from (b) falls short of the two-sided optimum under the paper’s fitting objective. The gap grows sharply in the last block. The blue line marks the optimum. |

## Redraw the figure

From the repository root, with Python 3.9+, Matplotlib 3.7+ and NumPy installed, run

```bash
python3 cases/if-merge/make_figure.py
python3 cases/if-merge/make_figure.py --panels
```

The first command writes `figure2.pdf` and a 300 dpi `figure2.png` under `cases/if-merge/figs/`. The second also writes `figure2a` through `figure2d` in both formats. Pass `cool` as a positional argument to try the other palette. The paper uses `warm`.

## Reuse the layout

- All four axes use the same block ticks. Only the vertical scale changes. In (d), a symmetric log scale keeps the zero reference and the large final gap visible together.
- Panels (a) and (c) reserve headroom for compact legends. Panels (b) and (d) label curves directly. If you change the data, revisit the label positions and the arrow at block 4.
- The script checks axis and label alignment separately for each row. It uses the original single-column type sizes, including the 5.8 pt legends.

## Source and precision

The [arXiv v1 source archive](https://arxiv.org/src/2612.32898v1) contains the original vector figure as `assets/fig_a1_B32_8.pdf`. The PDF here is byte-identical to that file. The PNG and JSON are from the same final figure build. Please cite [Guo et al., *IF-Merge: Model Merging with Iterative Function-Space Feedback*](https://arxiv.org/abs/2612.32898), Fig. 2, when using this figure or its data.

The standalone script uses the archived summaries in block order, from 0 through 11. The keys start with `a1a` through `a1d` for panels (a) through (d). Percentages were saved to one decimal place and panel (c) to two decimals, so a redraw can shift markers slightly. Use the linked original PDF for the exact paper artwork. Redrawing requires no checkpoints or experiment logs.
