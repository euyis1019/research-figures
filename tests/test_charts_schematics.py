"""Unit and QA integration tests for figkit v0.4 (Brewing white palette, fonts, ergonomic style
helpers, all atomic charts & upgraded kwargs, schematics & ML icons, composition examples, and
atomic templates t14-t41)."""
from importlib import import_module
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import figkit  # noqa: E402
from figkit import charts, schematics, style  # noqa: E402


ATOMIC_TEMPLATES = [
    "t23_dumbbell_matrix",
    "t24_lowrank_recovery",
    "t25_alluvial_ribbon",
    "t26_crossing_feedback",
    "t27_polarity_dumbbell",
    "t28_area_product",
    "t29_trajectory_raster",
    "t30_paired_group_slope",
    "t31_raincloud_sig",
    "t32_forest_ci",
    "t33_radar_profile",
    "t34_pareto_frontier",
    "t35_ablation_deltas",
    "t36_hatched_composition",
    "t37_roc_pr_curves",
    "t38_calibration_reliability",
    "t39_confusion_matrix",
    "t40_method_schematic",
    "t41_benchmark_heatmap",
    "t42_dot_matrix",
    "t43_volcano_plot",
    "t44_diverging_bars",
    "t45_ridgeline_density",
    "t46_event_area_timeline",
    "t47_dual_y_tradeoff",
    "t48_survival_km",
    "t49_manifold_schematic",
    "t50_protocol_timeline",
    "t51_perspective_ridge_waterfall",
    "t52_peak_kde_grouped_summary",
    "t53_subspace_projection",
    "t54_paired_bar_matrix",
    "t55_paired_divergence",
    "t56_component_bars",
    "t57_threshold_swarm",
    "t58_benchmark_tracks",
    "t59_directed_change",
]

UPSTREAM_V08_TEMPLATES = [
    "t14_gain_and_share",
    "t15_update_weights",
    "t16_gap_and_bound",
    "t17_scaling_laws",
    "t18_orthogonal_slices",
    "t19_dual_slice_3d",
    "t20_loss_surface",
    "t21_valley_schematic",
    "t22_crossover_and_peaks",
]


class TestBrewingPaletteAndFonts(unittest.TestCase):
    def tearDown(self):
        plt.close("all")
        style.apply("warm")

    def test_nature_and_science_presets(self):
        self.assertEqual(style.VENUE_W["nature"], (3.50, 7.20))
        self.assertEqual(style.VENUE_W["science"], (3.35, 7.20))
        style.apply("white", venue="nature")
        self.assertAlmostEqual(style.venue_width(col="single"), 3.50)
        self.assertAlmostEqual(style.venue_width(col="full"), 7.20)
        self.assertEqual(style.figsize(2.5), (7.20, 2.5))
        style.apply("warm", venue="science")
        self.assertAlmostEqual(style.venue_width(col="single"), 3.35)
        self.assertAlmostEqual(style.venue_width(col="full"), 7.20)

    def test_brewing_white_palette_switches_dynamically(self):
        # Classic family (default): 4-side boxed editorial across warm/cool/white
        style.apply("warm")
        self.assertEqual(style.STYLE, "classic")
        self.assertEqual(style.BLUE, "#3879e0")
        self.assertEqual(style.INK, "#262626")
        self.assertEqual(style.THEME["face"], "#eee7dd")
        self.assertTrue(matplotlib.rcParams["axes.spines.top"])

        style.apply("white", style="classic")
        self.assertEqual(style.STYLE, "classic")
        self.assertEqual(style.BLUE, "#2466d6")
        self.assertEqual(style.RED, "#d83611")
        self.assertEqual(style.THEME["face"], "#ffffff")
        self.assertTrue(matplotlib.rcParams["axes.spines.top"])

        # Modern family: open Tufte spines + Brewing low-glare palette across white/warm/cool
        style.apply("white", style="modern")
        self.assertEqual(style.STYLE, "modern")
        self.assertEqual(style.BLUE, "#215D9C")
        self.assertEqual(style.ORANGE, "#B64C20")
        self.assertEqual(style.RED, "#B64C20")
        self.assertEqual(style.TEAL, "#03776F")
        self.assertEqual(style.PURPLE, "#7852A0")
        self.assertEqual(style.GOLD, "#C08A1E")
        self.assertEqual(style.INK, "#172E45")
        self.assertEqual(style.NAVY, "#193657")
        self.assertEqual(style.THEME["face"], "#ffffff")
        self.assertFalse(matplotlib.rcParams["axes.spines.top"])
        self.assertEqual(style.palette()["BLUE"], "#215D9C")
        self.assertEqual(style.palette()["style"], "modern")

        mw = style.apply("modern_warm")
        self.assertEqual((mw["style"], mw["name"], mw["face"]), ("modern", "warm", "#f7f3ec"))
        self.assertFalse(matplotlib.rcParams["axes.spines.top"])
        mc = style.apply("modern_cool")
        self.assertEqual((mc["style"], mc["name"], mc["face"]), ("modern", "cool", "#f1f5f9"))
        self.assertFalse(matplotlib.rcParams["axes.spines.top"])

        style.apply("warm")
        self.assertEqual(style.BLUE, "#3879e0")
        self.assertEqual(style.BLUES[1], "#3879e0")

    def test_cm_and_times_fonts(self):
        style.apply("white", font="cm")
        self.assertEqual(matplotlib.rcParams["mathtext.fontset"], "cm")
        self.assertEqual(style.FONT, "cm")

        style.apply("white", font="times")
        self.assertEqual(matplotlib.rcParams["mathtext.fontset"], "stix")
        self.assertEqual(style.FONT, "times")
        with tempfile.TemporaryDirectory() as td:
            fig, ax = plt.subplots(figsize=(4.0, 2.4))
            ax.plot([0, 1], [0, 1], color=style.BLUE)
            ax.set_xlabel(r"step $\alpha$")
            ax.set_ylabel("loss")
            rep = style.save(fig, "times_smoke", td, svg=True, audit=True, check_wcag=True, strict=True, close=True)
            self.assertTrue(rep["PASS"], rep)
            self.assertEqual(rep["type3_fonts"], 0)
            self.assertEqual(rep["svg_outlined_text"], 0)

        with self.assertRaises(ValueError):
            style.apply("white", font="comic_sans")

    def test_v04_style_ergonomic_helpers(self):
        style.apply("white")
        # 2D grid outer_labels_only + bottom_legend + add_ref_band + group_brackets + upgraded label_values
        fig, axes = plt.subplots(2, 2, figsize=(5.5, 3.6))
        for ax in axes.ravel():
            ax.plot([0, 1, 2], [1, 3, 2], color=style.BLUE, label="Ours")
        style.outer_labels_only(axes, xlabel="step", ylabel="score")
        self.assertEqual(axes[0, 1].get_ylabel(), "")
        self.assertEqual(axes[0, 0].get_xlabel(), "")
        self.assertEqual(axes[1, 0].get_xlabel(), "step")
        leg = style.bottom_legend(fig)
        self.assertIsNotNone(leg)
        plt.close(fig)

        # 1D vertical stack outer_labels_only
        fig, axes_v = plt.subplots(2, 1, figsize=(4.0, 3.2))
        style.outer_labels_only(axes_v, xlabel="x", ylabel="y")
        self.assertEqual(axes_v[0].get_xlabel(), "")
        self.assertEqual(axes_v[1].get_xlabel(), "x")
        plt.close(fig)

        # add_ref_band + group_brackets + label_values(yerr, align_y, log_mult)
        fig, ax = plt.subplots(figsize=(4.5, 2.8))
        xs = np.array([0.0, 1.0, 2.0, 3.0])
        ys = np.array([1.0, 5.0, 20.0, 100.0])
        ax.bar(xs, ys, color=style.BLUE)
        ax.set_yscale("log")
        ax.set_ylim(0.5, 400.0)
        style.add_ref_band(ax, 2.0, 10.0, orientation="h", label="band")
        style.label_values(ax, xs, ys, fmt="{:.0f}", yerr=[0.2, 0.5, 2.0, 10.0], log_mult=1.2)
        style.group_brackets(ax, [("Small", 0, 1), ("Large", 2, 3)], y=-0.18)
        plt.close(fig)


class TestAtomicChartsAndSchematics(unittest.TestCase):
    def setUp(self):
        style.apply("white")
        self.addCleanup(plt.close, "all")

    def test_all_v04_top_level_exports(self):
        expected = (
            "outer_labels_only", "bottom_legend", "add_ref_band", "group_brackets",
            "dumbbell_matrix", "recovery_curves", "alluvial_ribbon", "crossing_curves",
            "polarity_dumbbell", "area_product_panel", "state_raster", "group_slope",
            "p_stars", "sig_bracket", "raincloud", "forest_plot",
            "radar_axes", "radar_plot", "pareto_frontier", "ablation_deltas",
            "stacked_composition", "roc_panel", "calibration_panel", "confusion_matrix",
            "legend_panel", "hatch_legend_handles",
            "benchmark_heatmap", "dot_matrix", "volcano_plot", "diverging_bars",
            "ridgeline", "stacked_area", "dual_y_curves", "km_survival",
            "bar_strip", "waterfall_bars", "cluster_scatter",
            "ridge_waterfall_3d", "peak_kde_curves", "grouped_trend_bars", "grouped_violin_band",
            "paired_bar_matrix", "paired_divergence", "component_bars",
            "threshold_swarm", "benchmark_tracks", "directed_change", "symlog_gap_panel",
            "setup_canvas", "stage_band", "flow_box", "flow_node",
            "flow_arrow", "tensor_stack", "manifold_contour", "protocol_timeline",
            "density_shift", "trapezoid_box", "mlp_icon", "feature_bar",
            "matrix_icon", "token_strip", "roi_frame", "subspace_projection",
            "landscape", "loss_scale", "check_slices", "contour_map", "camera", "dual_slices",
            "palette", "STYLES", "STYLE",
        )
        for sym in expected:
            self.assertTrue(hasattr(figkit, sym), f"Missing top-level export {sym}")

    def test_p_stars_and_upgraded_v03_kwargs(self):
        rng = np.random.default_rng(11)
        self.assertEqual(charts.p_stars(0.0001), "***")
        self.assertEqual(charts.p_stars(0.005), "**")
        self.assertEqual(charts.p_stars(0.049), "*")
        self.assertEqual(charts.p_stars(0.12), "ns")
        with self.assertRaises(ValueError):
            charts.p_stars(-0.01)

        # raincloud modes
        for mode in ("raincloud", "violin", "box", "strip"):
            fig, ax = plt.subplots()
            rc = charts.raincloud(ax, [rng.normal(70, 2, 14), rng.normal(76, 2, 14)], mode=mode, seed=7)
            self.assertEqual(rc["n"], [14, 14])
            plt.close(fig)

        # forest_plot log_x + show_values
        fig, ax = plt.subplots()
        charts.forest_plot(ax, ["A", "B", "Ref†"], [1.4, 2.2, 1.1], [1.1, 1.6, 0.85], [1.8, 3.0, 1.45],
                           ref=1.0, ref_idx=2, log_x=True, show_values=True, fmt_nd=2)
        self.assertEqual(ax.get_xscale(), "log")
        plt.close(fig)

        # radar_axes show_spoke_ticks
        fig = plt.figure()
        ax = fig.add_subplot(111, projection="polar")
        charts.radar_axes(ax, ["M1", "M2", "M3", "M4"], {"Ours": [72, 65, 80, 70]},
                          ranges=[(40, 90), (30, 80), (50, 95), (45, 85)], show_spoke_ticks=True)
        plt.close(fig)

        # ablation_deltas orient='h'
        fig, ax = plt.subplots()
        ax.barh([0, 1, 2], [90.0, 85.0, 80.0])
        ax.set_xlim(70, 98)
        arts = charts.ablation_deltas(ax, [1, 2], [85.0, 80.0], 90.0, orient="h")
        self.assertEqual(len(arts), 2)
        plt.close(fig)

        # recovery_curves traces + events
        fig, ax = plt.subplots()
        charts.recovery_curves(
            ax, [0, 1, 2, 3],
            [dict(label="Ours", mean=[0.2, 0.5, 0.8, 0.9])],
            traces=[([0, 1, 2, 3], [0.15, 0.45, 0.78, 0.88]), ([0, 1, 2], [0.25, 0.55, 0.82])],
            events=[(1.5, "switch")],
        )
        plt.close(fig)

    def test_symlog_gap_panel_all_six_presets_and_wcag(self):
        self.assertEqual(len(figkit.__all__), 109)
        xs = np.arange(12)
        wa = [2400.0, 1600.0, 980.0, 620.0, 410.0, 290.0, 220.0, 185.0, 160.0, 195.0, 310.0, 520.0]
        sc = [180.0, 125.0, 88.0, 62.0, 44.0, 36.0, 31.0, 29.0, 34.0, 48.0, 82.0, 145.0]
        xa = [26.0, 19.0, 14.5, 11.2, 8.8, 7.6, 6.9, 7.4, 9.2, 13.5, 22.0, 38.0]
        with tempfile.TemporaryDirectory() as td:
            for st_name in style.STYLES:
                for theme in ("warm", "cool", "white"):
                    with self.subTest(style=st_name, theme=theme):
                        style.apply(theme, style=st_name)
                        fig, ax = plt.subplots(figsize=(4.4, 2.7))
                        res = charts.symlog_gap_panel(
                            ax, xs,
                            [
                                dict(y=wa, label="weight averaging", label_xy=(0.2, 1200.0)),
                                dict(y=sc, label="per-task scalars", label_xy=(2.2, 115.0)),
                                dict(y=xa, label=r"$X_A$", label_xy=(0.2, 10.5)),
                            ],
                            ref_y=0.0,
                            ref_label=r"$X^\star$",
                            linthresh=10.0,
                            ylim=(-7.5, 6500.0),
                            yticks=[0, 10, 100, 1000],
                            ylabel=r"gap (% of $Q(X^\star)$)",
                            xlabel="transformer block",
                            gap_callout=dict(
                                x=4.0, y0=0.0, y1=xa[4],
                                label=r"$Q(X_A){-}Q(X^\star)$",
                                label_xy=(4.5, 3.6),
                            ),
                        )
                        self.assertEqual(res["n_series"], 3)
                        self.assertAlmostEqual(res["max_gap"], 2400.0)
                        self.assertAlmostEqual(res["min_gap"], 6.9)
                        self.assertEqual(res["linthresh"], 10.0)
                        rep = style.save(
                            fig, f"symlog_{st_name}_{theme}", td,
                            svg=True, audit=True, check_wcag=True, strict=True, close=True,
                        )
                        self.assertTrue(rep["PASS"], rep)
                        self.assertEqual(rep["wcag_violation_count"], 0)
                        self.assertEqual(rep["mpl_text_overlaps"], 0)
                        self.assertEqual(rep["pdf_span_overlaps"], 0)

        # confusion_matrix show_margins + hatch_legend_handles
        fig, ax = plt.subplots()
        charts.confusion_matrix(ax, [[18, 2], [3, 17]], ["A", "B"], ["A", "B"], show_margins=True)
        self.assertIn("n=20", ax.get_yticklabels()[0].get_text())
        handles = charts.hatch_legend_handles([("Part A", "///"), ("Part B", "...")])
        self.assertEqual(len(handles), 2)
        plt.close(fig)

    def test_v04_bonus_charts_and_schematic_icons(self):
        rng = np.random.default_rng(19)
        # bar_strip
        fig, ax = plt.subplots()
        bs = charts.bar_strip(ax, [rng.normal(10, 1.5, 8), rng.normal(14, 1.2, 8)], ["Base", "Ours"], error="sem")
        self.assertEqual(len(bs["means"]), 2)
        plt.close(fig)

        # waterfall_bars (both bridge and sorted)
        for mode in ("bridge", "sorted"):
            fig, ax = plt.subplots()
            wf = charts.waterfall_bars(ax, ["Base", "+Align", "+Gate", "-Noise"], [70.0, 6.0, 4.5, -1.5],
                                       mode=mode, threshold=0.0 if mode == "sorted" else None)
            self.assertIn("total" if mode == "bridge" else "sorted_values", wf)
            plt.close(fig)

        # cluster_scatter with gate
        fig, ax = plt.subplots()
        x = np.concatenate([rng.normal(-1.5, 0.4, 25), rng.normal(1.5, 0.4, 25)])
        y = np.concatenate([rng.normal(-1.0, 0.4, 25), rng.normal(1.2, 0.4, 25)])
        cs = charts.cluster_scatter(ax, x, y, ["A"] * 25 + ["B"] * 25, show_centroids=True, gate=(0.5, 0.2, 2.0, 2.0))
        self.assertEqual(cs["n_clusters"], 2)
        plt.close(fig)

        # density_shift
        fig, ax = plt.subplots()
        xs = np.linspace(0, 1, 100)
        c1 = np.exp(-0.5 * ((xs - 0.3) / 0.1) ** 2)
        c2 = np.exp(-0.5 * ((xs - 0.7) / 0.1) ** 2)
        ds = schematics.density_shift(ax, xs, [c1, c2], labels=["Prior", "Ours"], gap_pair=(0.7, 0, 1, "gain"))
        self.assertGreater(ds["gap"], 0.5)
        plt.close(fig)

        # All ML architecture icons in one strict QA figure
        fig, ax = plt.subplots(figsize=style.figsize(2.5))
        schematics.setup_canvas(ax, xlim=(0, 11), ylim=(0, 3.4), facecolor=style.THEME["face"], frame=True, equal=False)
        ts = schematics.token_strip(ax, 0.3, 1.3, 2.1, 0.7, ["x1", "x2", "x3"], highlight_idx=[1])
        tr = schematics.trapezoid_box(ax, 2.8, 1.1, 1.5, 1.1, "Enc", direction="narrow_right")
        ml = schematics.mlp_icon(ax, 4.7, 1.1, 1.4, 1.1, layers=(3, 4, 2), label="MLP")
        fb = schematics.feature_bar(ax, 6.5, 1.1, 0.45, 1.1, segments=4, label="feat")
        mx = schematics.matrix_icon(ax, 7.5, 1.1, 1.2, 1.1, label="sim")
        schematics.roi_frame(ax, 7.35, 0.95, 1.5, 1.4, label="loss ROI")
        schematics.flow_arrow(ax, ts["right"], tr["left"])
        schematics.flow_arrow(ax, tr["right"], ml["left"])
        schematics.flow_arrow(ax, ml["right"], fb["left"])
        schematics.flow_arrow(ax, fb["right"], mx["left"])
        with tempfile.TemporaryDirectory() as td:
            rep = style.save(fig, "ml_icons", td, svg=True, audit=True, check_wcag=True, strict=True, close=True)
            self.assertTrue(rep["PASS"], rep)
            self.assertEqual(rep["raster_images"], 0)
            self.assertEqual(rep["wcag_violation_count"], 0)


class TestAtomicTemplatesAndExamplesQA(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_t23_to_t59_strict_dual_engine_and_wcag_presets(self):
        with tempfile.TemporaryDirectory() as td:
            for st_name, theme in (("classic", "warm"), ("modern", "white")):
                for stem in ATOMIC_TEMPLATES:
                    with self.subTest(style=st_name, theme=theme, template=stem):
                        style.apply(theme, style=st_name)
                        mod = import_module(f"templates.{stem}")
                        fig, stats = mod.draw()
                        rep = style.save(
                            fig, f"{st_name}_{theme}_{stem}", td,
                            svg=True, audit=True, check_wcag=True, close=True,
                        )
                        self.assertTrue(
                            rep["PASS"],
                            f"{st_name}/{theme}/{stem}: {rep['issues']} {rep.get('wcag_violations')}",
                        )
                        self.assertEqual(rep["mpl_text_overlaps"], 0)
                        self.assertEqual(rep["pdf_span_overlaps"], 0)
                        self.assertEqual(rep["clipped_words"], 0)
                        self.assertEqual(rep["type3_fonts"], 0)
                        self.assertEqual(rep["raster_images"], 0)
                        self.assertEqual(rep["wcag_violation_count"], 0)
                        if "row_misalignment_pt" in stats:
                            self.assertLessEqual(stats["row_misalignment_pt"], 1.0)

    def test_t14_to_t22_and_t53_to_t59_all_six_style_theme_presets_and_times(self):
        check_stems = UPSTREAM_V08_TEMPLATES + ATOMIC_TEMPLATES[-7:]
        combos = [
            ("classic", "warm", "cm"),
            ("classic", "cool", "cm"),
            ("classic", "white", "cm"),
            ("modern", "warm", "cm"),
            ("modern", "cool", "cm"),
            ("modern", "white", "times"),
        ]
        with tempfile.TemporaryDirectory() as td:
            for st_name, theme, font in combos:
                for stem in check_stems:
                    with self.subTest(style=st_name, theme=theme, font=font, template=stem):
                        style.apply(theme, style=st_name, font=font)
                        mod = import_module(f"templates.{stem}")
                        fig, _ = mod.draw()
                        rep = style.save(
                            fig, f"{st_name}_{theme}_{font}_{stem}", td,
                            svg=True, audit=True, check_wcag=True, strict=True, close=True,
                        )
                        self.assertTrue(rep["PASS"], rep)

    def test_compose_examples_cli_themes_and_fonts(self):
        with tempfile.TemporaryDirectory() as td:
            for script_name in ("compose_atomic.py", "compose_schematic_composite.py"):
                script = ROOT / "examples" / script_name
                for theme, font in (("warm", "cm"), ("white", "cm"), ("white", "times")):
                    with self.subTest(script=script_name, theme=theme, font=font):
                        res = subprocess.run(
                            [sys.executable, str(script), "--theme", theme, "--font", font,
                             "--out-dir", td, "--audit"],
                            capture_output=True, text=True, errors="replace",
                        )
                        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

    def test_nature_venue_and_t0_skeleton(self):
        with tempfile.TemporaryDirectory() as td:
            for stem in ("t23_dumbbell_matrix", "t41_benchmark_heatmap", "t49_manifold_schematic", "t50_protocol_timeline"):
                with self.subTest(template=stem):
                    style.apply("white", venue="nature", style="modern")
                    mod = import_module(f"templates.{stem}")
                    fig, _ = mod.draw()
                    rep = style.save(
                        fig, f"nature_{stem}", td,
                        svg=True, audit=True, venue="nature", check_wcag=True, close=True,
                    )
                    self.assertTrue(rep["PASS"], f"nature/{stem}: {rep['issues']}")
            for stem in ("t51_perspective_ridge_waterfall", "t52_peak_kde_grouped_summary"):
                with self.subTest(template=stem, font="times"):
                    style.apply("white", font="times", style="modern")
                    mod = import_module(f"templates.{stem}")
                    fig, _ = mod.draw()
                    rep = style.save(
                        fig, f"times_{stem}", td,
                        svg=True, audit=True, check_wcag=True, close=True,
                    )
                    self.assertTrue(rep["PASS"], f"times/{stem}: {rep['issues']}")
            t0 = subprocess.run(
                [sys.executable, str(ROOT / "templates" / "t0_skeleton.py"),
                 "--theme", "white", "--out-dir", td, "--audit"],
                capture_output=True, text=True, errors="replace",
            )
            self.assertEqual(t0.returncode, 0, t0.stdout + t0.stderr)


if __name__ == "__main__":
    unittest.main()
