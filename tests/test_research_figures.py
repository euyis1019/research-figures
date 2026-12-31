"""Automated test suite for enhanced research-figures (figkit + templates t1-t43)."""
import pathlib
import subprocess
import sys
import tempfile
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "figkit"))
import style  # noqa: E402


class TestStyleUnit(unittest.TestCase):
    def test_apply_themes_and_invalid(self):
        for st_name, expect_box in (("classic", True), ("modern", False)):
            for name in ("warm", "cool", "white"):
                theme = style.apply(name, style=st_name)
                self.assertEqual(theme["name"], name)
                self.assertEqual(theme["style"], st_name)
                self.assertEqual(style.STYLE, st_name)
                self.assertEqual(matplotlib.rcParams["axes.facecolor"], theme["face"])
                self.assertEqual(matplotlib.rcParams["pdf.fonttype"], 42)
                self.assertEqual(matplotlib.rcParams["ps.fonttype"], 42)
                self.assertEqual(matplotlib.rcParams["svg.fonttype"], "none")
                self.assertEqual(matplotlib.rcParams["axes.spines.top"], expect_box)
                self.assertEqual(matplotlib.rcParams["axes.spines.right"], expect_box)
        # Shorthand theme names and conflict check
        mw = style.apply("modern_white")
        self.assertEqual((mw["style"], mw["name"]), ("modern", "white"))
        self.assertFalse(matplotlib.rcParams["axes.spines.top"])
        cw = style.apply("classic_white")
        self.assertEqual((cw["style"], cw["name"]), ("classic", "white"))
        self.assertTrue(matplotlib.rcParams["axes.spines.top"])
        with self.assertRaises(ValueError):
            style.apply("modern_white", style="classic")
        style.apply("warm")
        self.assertTrue(matplotlib.rcParams["axes.spines.top"])
        with self.assertRaises(ValueError):
            style.apply("nonexistent_theme")

    def test_cmaps_across_themes(self):
        for name in ("warm", "cool", "white"):
            style.apply(name)
            cm1 = style.tint_cmap()
            cm2 = style.diverging_cmap()
            self.assertEqual(len(cm1(0.5)), 4)
            self.assertEqual(len(cm2(0.5)), 4)

    def test_repel_edge_cases_and_bounds(self):
        # Empty and single-element
        self.assertEqual(style.repel([], 0.5).size, 0)
        np.testing.assert_allclose(style.repel([3.0], 0.5), [3.0])
        np.testing.assert_allclose(style.repel([0.1], 0.5, bounds=(0.5, 5.0)), [0.5])
        # Identical values with bounds
        res = style.repel([1.0, 1.0, 1.0, 1.0], 0.4, bounds=(0.5, 3.0))
        diffs = np.diff(np.sort(res))
        self.assertTrue(np.all(diffs >= 0.399))
        self.assertGreaterEqual(res.min(), 0.5 - 1e-9)
        self.assertLessEqual(res.max(), 3.0 + 1e-9)
        # Unsorted input preserves relative order
        inp = [5.0, 1.0, 1.1, 4.9]
        out = style.repel(inp, 0.5)
        self.assertLess(out[1], out[2])
        self.assertLess(out[3], out[0])

    def test_align_xlabels_with_missing_label(self):
        style.apply("white")
        fig, axes = plt.subplots(1, 3, figsize=(6, 2))
        axes[0].set_xlabel("x0")
        axes[1].set_xlabel("")  # empty label must NOT crash or push others off canvas
        axes[2].set_xlabel("x2\nline2")
        style.align_xlabels(fig, axes)
        self.assertLess(axes[0].xaxis.labelpad, 40.0)
        plt.close(fig)

    def test_check_row_single_and_aligned(self):
        style.apply("white")
        fig, ax = plt.subplots(1, 1, figsize=(3, 2))
        self.assertEqual(style.check_row(fig, [ax]), 0.0)
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(6, 2))
        axes[0].set_xlabel("a")
        axes[1].set_xlabel("b")
        style.align_xlabels(fig, axes)
        self.assertLessEqual(style.check_row(fig, axes), 1.0)
        plt.close(fig)

    def test_rounding_and_unicode_minus(self):
        # Decimal half-up: 84.25 -> 84.3 (not Python round's 84.2)
        self.assertEqual(style.r_half(84.25, 1), 84.3)
        self.assertEqual(style.fmt_pct(84.25, 1), "84.3%")
        self.assertEqual(style.fmt_num(-0.001, 1), "0.0")  # no -0.0
        self.assertEqual(style.fmt_num(-2.35, 1), "\u22122.4")
        self.assertEqual(style.fmt_num(1.2, 1, sign=True), "+1.2")

    def test_wcag_contrast(self):
        self.assertGreater(style.wcag_contrast_ratio("#000000", "#ffffff"), 20.0)
        self.assertEqual(style.wcag_contrast_ratio("#ffffff", "#ffffff"), 1.0)
        # High-contrast ink on white
        self.assertGreater(style.wcag_contrast_ratio(style.INK, "#ffffff"), 12.0)

    def test_audit_detects_real_overlap_and_passes_clean_figure(self):
        style.apply("white")
        with tempfile.TemporaryDirectory() as td:
            # Clean figure passes
            fig, ax = plt.subplots(figsize=(4, 2.5))
            ax.plot([0, 1], [0, 1], color=style.BLUE)
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            rep = style.save(fig, "clean", td, svg=True, audit=True, venue="acl", print_sim=True)
            plt.close(fig)
            self.assertTrue(rep["PASS"], rep)
            self.assertEqual(rep["mpl_text_overlaps"], 0)
            self.assertTrue((pathlib.Path(td) / "clean.svg").exists())

            # Intentional overlap MUST fail audit
            fig, ax = plt.subplots(figsize=(4, 2.5))
            ax.text(0.5, 0.5, "Overlap Text A", transform=ax.transAxes, fontsize=10)
            ax.text(0.51, 0.5, "Overlap Text B", transform=ax.transAxes, fontsize=10)
            rep_bad = style.save(fig, "bad", td, audit=True)
            plt.close(fig)
            self.assertFalse(rep_bad["PASS"])
            self.assertGreater(rep_bad["mpl_text_overlaps"], 0)


class TestTemplatesIntegration(unittest.TestCase):
    def test_all_themes_export_fresh_figures(self):
        tpl_dir = ROOT / "templates"
        scripts = sorted(
            [p for p in tpl_dir.glob("t[0-9]*_*.py") if not p.name.startswith("t0_")],
            key=lambda p: int(p.name[1:].split("_")[0]),
        )
        self.assertEqual(len(scripts), 60)
        with tempfile.TemporaryDirectory() as td:
            result = subprocess.run(
                [sys.executable, str(tpl_dir / "make_gallery.py"), "--all-themes",
                 "--out-dir", td, "--audit"],
                capture_output=True, text=True, errors="replace",
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            for theme in ("white", "warm", "cool"):
                for script in scripts:
                    for fmt in ("svg", "png", "pdf"):
                        path = pathlib.Path(td) / theme / f"{script.stem}.{fmt}"
                        with self.subTest(theme=theme, file=path.name):
                            self.assertGreater(path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
