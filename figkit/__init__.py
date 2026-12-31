"""research-figures figkit package (v0.8)."""
from . import landscape, qa, style

__version__ = "0.8.0"
from .landscape import camera, check_slices, contour_map, dual_slices, loss_scale
from .qa import VENUE_W, check_wcag_texts, mpl_text_overlaps, pdf_audit, render_print_sim, wcag_contrast_ratio
from .style import (
    STYLE,
    STYLES,
    THEMES,
    add_ref_band,
    apply,
    audit_figure,
    bottom_legend,
    contrast_text,
    figsize,
    group_brackets,
    outer_labels_only,
    palette,
    save,
    venue_width,
)

__all__ = [
    "__version__",
    "qa",
    "style",
    "landscape",
    "STYLES",
    "STYLE",
    "THEMES",
    "VENUE_W",
    "apply",
    "palette",
    "venue_width",
    "figsize",
    "save",
    "audit_figure",
    "wcag_contrast_ratio",
    "contrast_text",
    "check_wcag_texts",
    "mpl_text_overlaps",
    "pdf_audit",
    "render_print_sim",
    "outer_labels_only",
    "bottom_legend",
    "add_ref_band",
    "group_brackets",
    "loss_scale",
    "check_slices",
    "contour_map",
    "camera",
    "dual_slices",
]
