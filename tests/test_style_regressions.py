"""Exercise the actual exports in temporary directories, including failure cases."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figkit import style
from figkit.style import THEME

try:
    import fitz
except ImportError:
    fitz = None


class TestStyleRegressions(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.addCleanup(plt.close, "all")
        style.apply("white")

    def test_repeated_theme_switches_reset_all_panel_tokens(self):
        snapshot = style.apply("white", venue="ACL")
        self.assertEqual(style.venue_width(), style.VENUE_W["acl"][1])
        for st_name, expect_right in (("classic", True), ("modern", False)):
            for theme in ("warm", "white", "cool", "warm"):
                style.apply(theme, style=st_name)
                self.assertEqual(THEME["style"], st_name)
                self.assertEqual(THEME["name"], theme)
                self.assertEqual(style.venue_width(), style.FULL_W)
                self.assertEqual(mpl.colors.to_hex(style.diverging_cmap()(0.5)), THEME["legend_face"])
                self.assertEqual(mpl.rcParams["axes.spines.right"], expect_right)
        self.assertEqual(snapshot["name"], "white")

    def test_repel_dense_and_out_of_bounds_labels(self):
        positions = style.repel(np.ones(40), 1, bounds=(0, 40))
        np.testing.assert_allclose(np.diff(positions), 1)
        positions = style.repel([10, 1, 3, 2], 1, bounds=(0, 4))
        np.testing.assert_allclose(positions, [4, 1, 3, 2])
        with self.assertRaises(ValueError):
            style.repel([3], 1, bounds=(5, 1))

    def test_svg_only_preserves_native_labels_halo_and_math(self):
        fig, ax = plt.subplots()
        ax.set_axis_off()
        lab = ax.text(.2, .5, r"Gain $-0.3\alpha$", gid="gain", path_effects=style.halo())
        effects = lab.get_path_effects()
        rep = style.save(fig, "halo", self.folder, formats=("svg",), strict=True)
        self.assertTrue(rep["svg_checked"])
        self.assertFalse(rep["pdf_checked"])
        self.assertEqual(rep["svg_text_elements"], 1)
        self.assertEqual(list(self.folder.iterdir()), [self.folder / "halo.svg"])
        root = ET.parse(self.folder / "halo.svg").getroot()
        group = root.find(".//{*}g[@id='gain']")
        self.assertEqual(group.get("paint-order"), "stroke fill")
        chars = "".join(group.find(".//{*}text").itertext())
        for char in "\u2212.\u03b1":
            self.assertIn(char, chars)
        self.assertEqual(lab.get_path_effects(), effects)
        self.assertEqual(lab.get_gid(), "gain")
        self.assertEqual(lab.get_math_fontfamily(), "cm")

    def test_unavailable_or_noneditable_exports_fail_the_audit(self):
        fig, ax = plt.subplots()
        ax.set_axis_off()
        ax.text(.5, .5, "Label")
        svg = self.folder / "test.svg"
        pdf = self.folder / "test.pdf"
        rep = style.audit_figure(fig, svg_path=svg, pdf_path=pdf)
        self.assertFalse(rep["PASS"])
        self.assertEqual(len(rep["issues"]), 2)
        with patch.dict(sys.modules, {"fitz": None}):
            rep = style.audit_figure(fig, pdf_path=pdf)
            self.assertFalse(rep["PASS"])
            self.assertFalse(rep["pdf_checked"])
        for xml in ("<other/>", "<svg", "<svg><path/></svg>",
                    '<svg><g id="text_1"><path/></g><text>ok</text></svg>'):
            svg.write_text(xml, encoding="utf-8")
            with self.assertRaises(AssertionError):
                style.audit_figure(fig, svg_path=svg, strict=True)
        svg.write_text("<svg><text>Label</text><image/></svg>", encoding="utf-8")
        self.assertFalse(style.audit_figure(fig, svg_path=svg)["PASS"])
        self.assertTrue(style.audit_figure(fig, svg_path=svg, allow_raster=True)["PASS"])

    def test_plain_svg_has_unicode_math_and_negative_ticks(self):
        fig, ax = plt.subplots()
        ax.set_yticks([-1, 0, 1])
        ax.set_xlabel(r"$\mathbb{E}\mathcal{A}$")
        style.save(fig, "ticks", self.folder, formats=("svg",), strict=True)
        svg = (self.folder / "ticks.svg").read_text(encoding="utf-8")
        self.assertNotRegex(svg, "[\ue000-\uf8ff¡]")
        self.assertIn("−", svg)
        self.assertIn("𝒜", svg)
        self.assertEqual(ax.get_xlabel(), r"$\mathbb{E}\mathcal{A}$")

    def test_contrast_accounts_for_mesh_bars_and_translucent_boxes(self):
        fig, ax = plt.subplots()
        ax.set_axis_off()
        ax.pcolormesh([[0, 1]], cmap="gray")
        ax.barh(1.5, 2, color="black")
        ax.text(.5, .5, "white on black", color=style.contrast_text("black"), ha="center")
        ax.text(1.5, .5, "black on white", color=style.contrast_text("white"), ha="center")
        ax.text(.5, 1.5, "white on bar", color="white", ha="center")
        ax.text(1.5, 1.5, "dark on box", color="black", bbox=dict(fc="white", alpha=.6), ha="center")
        self.assertEqual(style.check_wcag_texts(fig)["wcag_violation_count"], 0)
        ax.text(.5, .2, "bad", color="black")
        rep = style.save(fig, "bad", self.folder, formats="svg", check_wcag=True)
        self.assertFalse(rep["PASS"])
        self.assertEqual([v["text"] for v in rep["wcag_violations"]], ["bad"])

    @unittest.skipUnless(fitz, "PyMuPDF is optional")
    def test_pdf_keeps_halo_selectable_and_mixed_xlabel_baselines_aligned(self):
        fig, axes = plt.subplots(1, 2, figsize=(6, 2))
        axes[0].set_xlabel("step")
        axes[1].set_xlabel(r"path length $\ell$")
        axes[1].set_xscale("log")
        lab = axes[0].text(.25, .5, "Halo", path_effects=style.halo())
        style.align_xlabels(fig, axes)
        style.align_xlabels(fig, axes)
        self.assertLessEqual(style.check_row(fig, axes), 1)
        style.save(fig, "labels", self.folder, formats="pdf", strict=True)
        self.assertNotIn("draw", vars(lab))
        with fitz.open(self.folder / "labels.pdf") as doc:
            page = doc[0]
            self.assertIn("Halo", page.get_text())
            origins = [s["origin"][1] for b in page.get_text("dict")["blocks"]
                       for line in b.get("lines", []) for s in line["spans"]
                       if s["text"].strip() in ("step", "path length")]
        self.assertEqual(len(origins), 2)
        self.assertLessEqual(abs(origins[0] - origins[1]), 1)

    @unittest.skipUnless(fitz, "PyMuPDF is optional")
    def test_clipped_pdf_and_small_ordinary_labels_are_reported(self):
        path = self.folder / "bad.pdf"
        with fitz.open() as doc:
            page = doc.new_page(width=200, height=100)
            page.insert_text((190, 50), "out of frame", fontsize=14)
            page.insert_text((40, 50), "big", fontsize=10)
            page.insert_text((60, 50), "1", fontsize=5)
            doc.save(path)
        rep = style.pdf_audit(path)
        self.assertEqual(rep["clipped_words"], 1)
        self.assertEqual(rep["min_nonsub_pt"], 5)
        self.assertEqual(rep["small_text"][0][0], "1")


if __name__ == "__main__":
    unittest.main()
