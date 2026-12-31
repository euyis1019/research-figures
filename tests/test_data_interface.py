"""Comprehensive Phase 6 data-interface, adapter, registry, and CLI test suite.

Covers ALL 44 templates (`t0`–`t43`), both composition examples (`compose_atomic.py`,
`compose_schematic_composite.py`), `figkit.io`, `figkit.registry`, CSV/JSON/NPZ adapters,
live data-binding mutation checks, validation error checks, and `python -m figkit` CLI.
"""
from __future__ import annotations

import copy
import inspect
from importlib import import_module
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import figkit  # noqa: E402
from figkit import io, registry, style  # noqa: E402


def _collect_fig_texts(fig) -> list[str]:
    return [t.get_text() for t in fig.findobj(Text) if t.get_text().strip()]


def _build_live_string_mutation(default_dict: dict, rendered_texts: list[str], sentinel: str):
    """Find a visible string field in `default_dict` that appears in `rendered_texts` and return
    a partial override dict replacing it with `sentinel`."""
    joined = "\n".join(rendered_texts)

    # Prefer top-level title/label strings first
    preferred = ("title", "titles", "xlabel", "ylabel", "task_title", "suptitles", "panel_titles")
    ordered_keys = list(preferred) + [k for k in default_dict if k not in preferred]

    for key in ordered_keys:
        if key not in default_dict:
            continue
        val = default_dict[key]
        if isinstance(val, str) and val.strip() and val in joined:
            return {key: sentinel}
        if isinstance(val, list) and val and all(isinstance(x, str) for x in val):
            for idx, item in enumerate(val):
                if item.strip() and item in joined:
                    mut = list(val)
                    mut[idx] = sentinel
                    return {key: mut}

    # Walk one level deeper into nested dicts / lists of dicts (e.g. panels/stages/groups/curves)
    for key, val in default_dict.items():
        if isinstance(val, dict):
            for sk, sv in val.items():
                if isinstance(sv, str) and sv.strip() and sv in joined:
                    return {key: {sk: sentinel}}
        elif isinstance(val, list) and val and all(isinstance(x, dict) for x in val):
            for idx, item in enumerate(val):
                for sk, sv in item.items():
                    if isinstance(sv, str) and sv.strip() and sv in joined:
                        mut_list = copy.deepcopy(val)
                        mut_list[idx][sk] = sentinel
                        return {key: mut_list}
                    if isinstance(sv, list) and sv and all(isinstance(x, str) for x in sv):
                        for j, sitem in enumerate(sv):
                            if sitem.strip() and sitem in joined:
                                mut_list = copy.deepcopy(val)
                                mut_list[idx][sk][j] = sentinel
                                return {key: mut_list}
    return None


def _build_invalid_override(schema: dict) -> dict:
    """Construct an override guaranteed to fail `adapt_data` / `validate_data` with ValueError."""
    for field, raw_spec in schema.items():
        spec = {"type": raw_spec} if isinstance(raw_spec, str) else dict(raw_spec)
        if not spec.get("required", True):
            continue
        ftype = str(spec.get("type", "any")).lower()
        if ftype in ("list", "list[float]", "list[int]", "list[str]", "list[dict]", "list[list[float]]", "matrix"):
            return {field: []}
        if ftype == "str":
            return {field: 12345}
        if ftype in ("int", "float", "number"):
            return {field: "not_a_number"}
        if ftype == "dict":
            return {field: "not_a_dict"}
        if ftype == "bool":
            return {field: "not_a_bool"}
    # Fallback: first key with bad list
    first = next(iter(schema))
    return {first: []}


class TestFigkitIOAndRegistry(unittest.TestCase):
    def tearDown(self):
        plt.close("all")
        style.apply("warm")

    def test_top_level_v08_exports(self):
        self.assertEqual(figkit.__version__, "0.8.0")
        for sym in (
            "io", "registry", "landscape", "STYLES", "STYLE", "json_ready", "load_csv_columns", "load_csv_groups",
            "load_csv_matrix", "load_data", "save_data", "merge_data", "validate_data",
            "adapt_template_data", "format_schema", "list_templates", "get_template",
            "template_schema", "template_default_data", "dump_template_data", "render_template",
            "subspace_projection", "paired_bar_matrix", "paired_divergence", "component_bars",
            "threshold_swarm", "benchmark_tracks", "directed_change",
            "loss_scale", "check_slices", "contour_map", "camera", "dual_slices",
            "symlog_gap_panel",
        ):
            self.assertTrue(hasattr(figkit, sym), f"Missing v0.8 export {sym}")

    def test_registry_discovers_all_61_templates(self):
        entries = registry.list_templates()
        self.assertEqual(len(entries), 61)
        ids = [e["id"] for e in entries]
        self.assertEqual(ids, [f"t{i}" for i in range(61)])
        # Family filter & alias resolution
        schematics = registry.list_templates(family="schematic")
        self.assertGreaterEqual(len(schematics), 5)
        landscapes = registry.list_templates(family="landscape")
        self.assertEqual([e["id"] for e in landscapes], ["t18", "t19", "t20"])
        self.assertEqual(registry.get_template("18").__name__, "templates.t18_orthogonal_slices")
        self.assertEqual(registry.get_template("T41").__name__, "templates.t41_benchmark_heatmap")
        self.assertEqual(registry.get_template("t53").__name__, "templates.t53_subspace_projection")
        self.assertEqual(registry.get_template("T60").__name__, "templates.t60_layer_diagnostics")
        with self.assertRaises(KeyError):
            registry.get_template("t999")

    def test_io_npz_with_meta_and_merge_replace(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sample.npz"
            np.savez(
                p,
                x=np.array([1.0, 2.0, 3.0]),
                __meta__=np.array('{"title": "NPZ Title", "nested": {"a": 1}}'),
            )
            loaded = io.load_data(p)
            self.assertEqual(loaded["title"], "NPZ Title")
            self.assertEqual(loaded["x"], [1.0, 2.0, 3.0])

        merged = io.merge_data({"a": {"k1": 1, "k2": 2}}, {"a": {"_replace": True, "k3": 3}})
        self.assertEqual(merged["a"], {"k3": 3})


class TestAll44TemplatesDataInterface(unittest.TestCase):
    def tearDown(self):
        plt.close("all")
        style.apply("warm")

    def test_all_61_templates_schema_roundtrip_mutation_and_validation(self):
        entries = registry.list_templates()
        self.assertEqual(len(entries), 61)

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            for entry in entries:
                tid = entry["id"]
                stem = entry["stem"]
                with self.subTest(template=stem):
                    mod = registry.get_template(tid)
                    # 1. Required interface symbols
                    self.assertTrue(hasattr(mod, "DATA_SCHEMA"), f"{stem} missing DATA_SCHEMA")
                    self.assertIsInstance(mod.DATA_SCHEMA, dict)
                    self.assertTrue(len(mod.DATA_SCHEMA) > 0, f"{stem} has empty DATA_SCHEMA")
                    self.assertTrue(callable(getattr(mod, "default_data", None)), f"{stem} missing default_data()")
                    self.assertTrue(callable(getattr(mod, "adapt_data", None)), f"{stem} missing adapt_data()")
                    self.assertTrue(callable(getattr(mod, "draw", None)), f"{stem} missing draw()")
                    sig = inspect.signature(mod.draw)
                    self.assertIn("data", sig.parameters, f"{stem}.draw() must accept `data=None`")

                    # 2. JSON round-trip via io.save_data -> adapt_data(json_path)
                    d0 = mod.default_data()
                    self.assertIsInstance(d0, dict)
                    json_path = td_path / f"{stem}.json"
                    io.save_data(d0, json_path)
                    d1 = mod.adapt_data(json_path)
                    self.assertIsInstance(d1, dict)
                    io.validate_data(d1, mod.DATA_SCHEMA)

                    # 3. Default draw() + live mutation proof (verifying zero ignored data args)
                    style.apply("white")
                    fig_def, _ = mod.draw()
                    def_texts = _collect_fig_texts(fig_def)
                    plt.close(fig_def)

                    sentinel = f"MUT_{tid.upper()}"
                    override = _build_live_string_mutation(d0, def_texts, sentinel)
                    self.assertIsNotNone(
                        override,
                        f"{stem}: could not find any visible string field from default_data() in rendered text",
                    )
                    fig_mut, _ = mod.draw(override)
                    mut_texts = _collect_fig_texts(fig_mut)
                    plt.close(fig_mut)
                    self.assertTrue(
                        any(sentinel in txt for txt in mut_texts),
                        f"{stem}: override {override} did not propagate to rendered figure texts",
                    )

                    # 4. Invalid/empty input raises ValueError
                    bad = _build_invalid_override(mod.DATA_SCHEMA)
                    with self.assertRaises(ValueError, msg=f"{stem} did not reject {bad}"):
                        mod.adapt_data(bad)

    def test_csv_adapters_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            style.apply("white")

            # Matrix CSV -> t39_confusion_matrix & t41_benchmark_heatmap
            cm_csv = td_path / "cm.csv"
            cm_csv.write_text(",Cat,Dog,Bird\nCat,45,3,2\nDog,4,42,4\nBird,1,5,44\n", encoding="utf-8")
            res39 = registry.render_template("t39", data=cm_csv, style="modern", theme="white", out_dir=td_path, stem="csv_t39", audit=True)
            self.assertTrue(res39["audit"]["PASS"], res39["audit"])

            bm_csv = td_path / "bench.csv"
            bm_csv.write_text("Method,Acc ↑,F1 ↑,Latency ↓\nBase,71.2,69.8,19.4\nOurs,78.5,77.1,14.2\n", encoding="utf-8")
            res41 = registry.render_template("t41", data=bm_csv, style="modern", theme="white", out_dir=td_path, stem="csv_t41", audit=True)
            self.assertTrue(res41["audit"]["PASS"], res41["audit"])

            # Column CSV -> t14, t16, t43_volcano_plot & t44_diverging_bars
            t14_csv = td_path / "t14.csv"
            t14_csv.write_text("rate,reference,endpoint,average\n0.5,2.10,2.15,2.11\n1.0,2.08,2.16,2.10\n2.0,2.09,2.20,2.12\n", encoding="utf-8")
            res14 = registry.render_template("t14", data=t14_csv, style="modern", theme="white", out_dir=td_path, stem="csv_t14", audit=True)
            self.assertTrue(res14["audit"]["PASS"], res14["audit"])

            t16_csv = td_path / "t16.csv"
            t16_csv.write_text("rate,sampling,residual,parallel,normal\n0.5,1.5,1.0,2.4,5.2\n1.0,2.2,2.5,4.1,8.0\n2.0,3.0,5.2,6.0,12.0\n", encoding="utf-8")
            res16 = registry.render_template("t16", data=t16_csv, style="modern", theme="white", out_dir=td_path, stem="csv_t16", audit=True)
            self.assertTrue(res16["audit"]["PASS"], res16["audit"])

            vol_csv = td_path / "volcano.csv"
            rows = ["label,x,p"] + [f"G{i},{(-2.5 + 0.25 * i):.2f},{10 ** (-(0.2 + 0.18 * abs(i - 10))):.6f}" for i in range(21)]
            vol_csv.write_text("\n".join(rows) + "\n", encoding="utf-8")
            res43 = registry.render_template("t43", data=vol_csv, style="modern", theme="white", out_dir=td_path, stem="csv_t43", audit=True)
            self.assertTrue(res43["audit"]["PASS"], res43["audit"])

            div_csv = td_path / "div.csv"
            div_csv.write_text("task,delta,error\nAlpha,5.2,0.6\nBeta,2.8,0.4\nGamma,-1.9,0.5\n", encoding="utf-8")
            res44 = registry.render_template("t44", data=div_csv, style="modern", theme="white", out_dir=td_path, stem="csv_t44", audit=True)
            self.assertTrue(res44["audit"]["PASS"], res44["audit"])

            # Tidy group CSV -> t45_ridgeline_density
            rng = np.random.default_rng(7)
            ridge_lines = ["group,value"]
            for gname, mu in (("Early", 0.25), ("Mid", 0.50), ("Late", 0.78)):
                for v in rng.normal(mu, 0.1, 30):
                    ridge_lines.append(f"{gname},{v:.4f}")
            ridge_csv = td_path / "ridge.csv"
            ridge_csv.write_text("\n".join(ridge_lines) + "\n", encoding="utf-8")
            res45_r = registry.render_template("t45", data=ridge_csv, style="modern", theme="white", out_dir=td_path, stem="csv_t45_ridge", audit=True)
            self.assertTrue(res45_r["audit"]["PASS"], res45_r["audit"])

            # Also verify t13 (matrix) and t31 (raincloud groups) CSV loading
            m13_csv = td_path / "m13.csv"
            m13_csv.write_text(",C1,C2,C3\nR1,0.4,-0.2,0.1\nR2,-0.1,0.6,-0.3\nR3,0.2,-0.4,0.5\n", encoding="utf-8")
            mod13 = registry.get_template("t13")
            d13 = mod13.adapt_data(m13_csv)
            self.assertIsInstance(d13, dict)

            g31_csv = td_path / "g31.csv"
            g31_lines = ["group,value"]
            for gname, mu in (("Base", 70.0), ("Ours", 82.0)):
                for v in rng.normal(mu, 2.0, 20):
                    g31_lines.append(f"{gname},{v:.3f}")
            g31_csv.write_text("\n".join(g31_lines) + "\n", encoding="utf-8")
            mod31 = registry.get_template("t31")
            d31 = mod31.adapt_data(g31_csv)
            self.assertIsInstance(d31, dict)

            # Codex-absorbed CSV adapters: t54, t56, t59
            p54_csv = td_path / "t54.csv"
            p54_csv.write_text(
                "row,col,upper,lower,group,is_ref\n"
                "M1,Track,12,68,Small,false\nM1,Reason,15,52,Small,false\n"
                "M2,Track,20,84,Large,false\nM2,Reason,35,30,Large,false\n"
                "Ref,Track,18,62,Ref,true\nRef,Reason,14,55,Ref,true\n",
                encoding="utf-8",
            )
            res54 = registry.render_template("t54", data=p54_csv, style="modern", theme="white", out_dir=td_path, stem="csv_t54", audit=True)
            self.assertTrue(res54["audit"]["PASS"], res54["audit"])

            p56_csv = td_path / "t56.csv"
            p56_csv.write_text(",New,Support,Lost,Drop\nRescued,1200,450,0,0\nDamaged,0,0,820,45\n", encoding="utf-8")
            res56 = registry.render_template("t56", data=p56_csv, style="modern", theme="warm", out_dir=td_path, stem="csv_t56", audit=True)
            self.assertTrue(res56["audit"]["PASS"], res56["audit"])

            p59_csv = td_path / "t59.csv"
            p59_csv.write_text("task,before,after,n\nTrack,35.0,88.0,120\nRecall,70.0,45.0,95\n", encoding="utf-8")
            res59 = registry.render_template("t59", data=p59_csv, style="classic", theme="white", out_dir=td_path, stem="csv_t59", audit=True)
            self.assertTrue(res59["audit"]["PASS"], res59["audit"])


class TestExamplesAndCLI(unittest.TestCase):
    def tearDown(self):
        plt.close("all")
        style.apply("warm")

    def test_examples_data_interface_and_cli(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            for mod_name in ("compose_atomic", "compose_schematic_composite"):
                with self.subTest(example=mod_name):
                    mod = import_module(f"examples.{mod_name}")
                    self.assertTrue(hasattr(mod, "DATA_SCHEMA"))
                    d0 = mod.default_data()
                    jp = td_path / f"{mod_name}.json"
                    io.save_data(d0, jp)
                    mod.adapt_data(jp)

                    style.apply("white")
                    fig_m, _ = mod.draw({"titles": ["CUSTOM_A", "CUSTOM_B", "CUSTOM_C"]})
                    txts = _collect_fig_texts(fig_m)
                    plt.close(fig_m)
                    self.assertIn("CUSTOM_A", txts)

                    script = ROOT / "examples" / f"{mod_name}.py"
                    r_schema = subprocess.run(
                        [sys.executable, str(script), "--schema"],
                        capture_output=True, text=True, errors="replace",
                    )
                    self.assertEqual(r_schema.returncode, 0, r_schema.stderr)
                    self.assertIn("Field", r_schema.stdout)

                    r_render = subprocess.run(
                        [sys.executable, str(script), "--data", str(jp),
                         "--theme", "white", "--out-dir", str(td_path), "--name", f"cli_{mod_name}", "--audit"],
                        capture_output=True, text=True, errors="replace",
                    )
                    self.assertEqual(r_render.returncode, 0, r_render.stdout + r_render.stderr)
                    self.assertTrue((td_path / f"cli_{mod_name}.pdf").exists())

    def test_python_m_figkit_cli_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)

            # list
            r_list = subprocess.run(
                [sys.executable, "-m", "figkit", "list"],
                cwd=str(ROOT), capture_output=True, text=True, errors="replace",
            )
            self.assertEqual(r_list.returncode, 0, r_list.stderr)
            self.assertIn("t0_skeleton", r_list.stdout)
            self.assertIn("t19_dual_slice_3d", r_list.stdout)
            self.assertIn("t52_peak_kde_grouped_summary", r_list.stdout)
            self.assertIn("t59_directed_change", r_list.stdout)
            self.assertIn("t60_layer_diagnostics", r_list.stdout)

            # schema
            r_schema = subprocess.run(
                [sys.executable, "-m", "figkit", "schema", "t41"],
                cwd=str(ROOT), capture_output=True, text=True, errors="replace",
            )
            self.assertEqual(r_schema.returncode, 0, r_schema.stderr)
            self.assertIn("higher_better", r_schema.stdout)

            # dump-data -> mutate -> render --data --audit
            dumped = td_path / "t41_custom.json"
            r_dump = subprocess.run(
                [sys.executable, "-m", "figkit", "dump-data", "t41", "-o", str(dumped)],
                cwd=str(ROOT), capture_output=True, text=True, errors="replace",
            )
            self.assertEqual(r_dump.returncode, 0, r_dump.stderr)
            payload = io.load_data(dumped)
            payload["title"] = "CLI Custom Benchmark Table"
            io.save_data(payload, dumped)

            r_ren = subprocess.run(
                [sys.executable, "-m", "figkit", "render", "t41",
                 "--data", str(dumped), "--style", "modern", "--theme", "white", "--font", "times",
                 "--out-dir", str(td_path), "--name", "cli_t41", "--audit"],
                cwd=str(ROOT), capture_output=True, text=True, errors="replace",
            )
            self.assertEqual(r_ren.returncode, 0, r_ren.stdout + r_ren.stderr)
            self.assertTrue((td_path / "cli_t41.png").exists())
            self.assertTrue((td_path / "cli_t41.pdf").exists())
            self.assertTrue((td_path / "cli_t41.svg").exists())

            r_ren19 = subprocess.run(
                [sys.executable, "-m", "figkit", "render", "t19",
                 "--style", "modern", "--theme", "white",
                 "--out-dir", str(td_path), "--name", "cli_t19", "--audit"],
                cwd=str(ROOT), capture_output=True, text=True, errors="replace",
            )
            self.assertEqual(r_ren19.returncode, 0, r_ren19.stdout + r_ren19.stderr)
            self.assertTrue((td_path / "cli_t19.pdf").exists())

            r_ren54 = subprocess.run(
                [sys.executable, "-m", "figkit", "render", "t54",
                 "--style", "modern", "--theme", "cool",
                 "--out-dir", str(td_path), "--name", "cli_t54", "--audit"],
                cwd=str(ROOT), capture_output=True, text=True, errors="replace",
            )
            self.assertEqual(r_ren54.returncode, 0, r_ren54.stdout + r_ren54.stderr)
            self.assertTrue((td_path / "cli_t54.pdf").exists())

            # Standalone script --schema and --dump-data
            r_s = subprocess.run(
                [sys.executable, str(ROOT / "templates" / "t44_diverging_bars.py"), "--schema"],
                capture_output=True, text=True, errors="replace",
            )
            self.assertEqual(r_s.returncode, 0, r_s.stderr)
            self.assertIn("deltas", r_s.stdout)

    def test_t60_layer_diagnostics_six_presets_csv_and_dynamic_blocks(self):
        self.assertFalse((ROOT / "cases").exists(), "Standalone cases/ directory must be removed in favor of T60")
        mod = registry.get_template("t60")
        d0 = mod.default_data()
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # 1. All 6 (style, theme) presets + modern/white times + acl/cvpr venues with standard strict QA
            combos = [
                ("classic", "warm", "cm", None),
                ("classic", "cool", "cm", None),
                ("classic", "white", "cm", None),
                ("modern", "white", "cm", None),
                ("modern", "warm", "cm", None),
                ("modern", "cool", "cm", None),
                ("modern", "white", "times", None),
                ("modern", "white", "cm", "acl"),
                ("classic", "warm", "cm", "cvpr"),
            ]
            for st_name, th, fn, ven in combos:
                with self.subTest(style=st_name, theme=th, font=fn, venue=ven):
                    res = registry.render_template(
                        "t60", style=st_name, theme=th, font=fn, venue=ven,
                        out_dir=td_path, stem=f"t60_{st_name}_{th}_{fn}_{ven or 'def'}", audit=True,
                    )
                    self.assertTrue(res["audit"]["PASS"], res["audit"])

            # 2. CSV round-trip with dynamic 8-block count
            cols = [
                "block", "overlap_mean", "overlap_low", "overlap_high", "overlap_random",
                "residual_wa", "residual_xa", "curvature_diff", "curvature_ref",
                "activation_diff", "gap_wa", "gap_scalar", "gap_xa",
            ]
            lines = [",".join(cols)]
            for i in range(8):
                vals = [str(i)] + [str(d0[c][i]) for c in cols[1:]]
                lines.append(",".join(vals))
            csv_p = td_path / "t60_8blocks.csv"
            csv_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
            res_csv = registry.render_template(
                "t60", data=csv_p, style="modern", theme="white",
                out_dir=td_path, stem="t60_csv8", audit=True,
            )
            self.assertTrue(res_csv["audit"]["PASS"], res_csv["audit"])
            self.assertEqual(res_csv["stats"]["n_blocks"], 8)


if __name__ == "__main__":
    unittest.main()
