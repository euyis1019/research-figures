# research-figures

A Matplotlib skill for ML papers and technical blogs. **22 runnable templates** share tinted panels, a white grid, Computer Modern type, red and blue markers, and aligned axes. Each template uses synthetic data and exports a 300 dpi PNG and a PDF.

[Browse the gallery](templates/figs/gallery.png) · [Choose a template](SKILL.md) · [Draw a loss landscape](references/landscapes.md) · [IF-Merge case study](cases/if-merge/)

## Loss landscapes

Which quantity belongs on the vertical axis? In the dual slice, all three axes are directions in parameter space. In the height plot, the vertical axis measures loss. These views share a synthetic grid and one colour scale.

| [T19 · Two intersecting slices](templates/t19_dual_slice_3d.py) | [T18 · Read the slices separately](templates/t18_orthogonal_slices.py) and [T20 · Read loss as height](templates/t20_loss_surface.py) |
|:---:|:---:|
| ![Three parameter directions with loss encoded on the floor and wall](templates/figs/t19_dual_slice_3d.png) | ![Floor and wall with shared contour levels](templates/figs/t18_orthogonal_slices.png) ![Plan view and height surface from the same grid](templates/figs/t20_loss_surface.png) |

For a conceptual explanation, [T21](templates/t21_valley_schematic.py) uses two cross-sections and an oblique view of a curved valley.

![Symmetric bowl, asymmetric valley and curved valley schematic](templates/figs/t21_valley_schematic.png)

## Paper case study · IF-Merge

Why can a good activation fit still leave a gap in prediction space? [Figure 2 of IF-Merge](https://arxiv.org/pdf/2612.32898v1#page=4) follows the same twelve transformer blocks across four panels. The [case study](cases/if-merge/) includes the original PDF, the measured block summaries and a script to redraw the figure or export individual panels.

<a href="cases/if-merge/"><img src="cases/if-merge/figure2.png" width="500" alt="IF-Merge Figure 2. Task input overlap, fitting residual, curvature differences and suboptimality by transformer block."></a>

## Comparing runs

| Question | Template |
|---|---|
| How can a larger improvement recover a smaller share of the available gain? | [T14 · Absolute gain and share](templates/t14_gain_and_share.py) |
| How does averaging snapshots weight each update? | [T15 · Inclusion matrix and staircase](templates/t15_update_weights.py) |
| Which terms account for a gap, and what bound applies to a second metric? | [T16 · Stacked errors and distance bound](templates/t16_gap_and_bound.py) |
| Do groups follow a common trend, and how fast do two components grow? | [T17 · Grouped sweeps and log-log fits](templates/t17_scaling_laws.py) |
| What changes when a setting switches halfway through a run? Where does each method peak? | [T22 · Crossover and observed maxima](templates/t22_crossover_and_peaks.py) |

## Run a template

Use Python 3.9+, Matplotlib 3.7+ and NumPy. Matplotlib renders the math labels without an external TeX installation.

```bash
git clone https://github.com/euyis1019/research-figures.git
cd research-figures
python3 -m pip install "matplotlib>=3.7" numpy
python3 templates/t19_dual_slice_3d.py warm
python3 templates/make_gallery.py cool
```

The gallery command regenerates every preview in `templates/figs/`. Omit the theme for the default `warm` palette. To install as an agent skill, clone the repository into a directory named `research-figures` inside the agent's skills directory. The entry point is [SKILL.md](SKILL.md).

## Use your own data

Start with [the figure skeleton](templates/t0_skeleton.py) and copy [figkit/style.py](figkit/style.py) into your project. For loss grids, also copy [figkit/landscape.py](figkit/landscape.py). The [landscape guide](references/landscapes.md) specifies array order, common colour limits, checks at slice intersections and how to label projected paths. [The diagram guide](references/diagrams.md) covers Matplotlib, TikZ, Mermaid and image prompts.

```python
from figkit import style

style.apply("warm")
single_column, full_width = style.VENUE_W["icml"]
```

## All templates

![All 22 templates, including training curves, interpolation, ablations, schedules, heatmaps and loss landscapes](templates/figs/gallery.png)

## Style references and license

The visual style draws on Hägele et al. (2024), [Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations](https://arxiv.org/abs/2405.18392), and Song et al. (2025), [Through the River](https://arxiv.org/abs/2507.09846).

[MIT](LICENSE). Parts of the diagram and chart-selection guidance are adapted from Orchestra Research's `academic-plotting` skill under the MIT license. See [third-party notices](THIRD_PARTY_NOTICES.md).
