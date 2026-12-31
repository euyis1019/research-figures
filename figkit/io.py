"""Universal data loading, CSV/JSON/NPZ adapters, merging & schema validation for figkit (v0.6).

Zero heavy dependencies: pure Python stdlib (`csv`, `json`, `copy`, `pathlib`) + NumPy.
Every template `t0`–`t43` can adapt user data in one call via `adapt_template_data(...)`.
"""
from __future__ import annotations

import copy
import csv
import json
from pathlib import Path

import numpy as np


def json_ready(obj):
    """Recursively convert NumPy arrays/scalars, tuples, sets, and Paths to JSON-safe Python types."""
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, (int, float)):
        return obj
    if isinstance(obj, np.ndarray):
        return [json_ready(x) for x in obj.tolist()]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): json_ready(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [json_ready(v) for v in obj]
    return obj


def _resolve_delimiter(path: Path, delimiter: str | None) -> str:
    if delimiter is not None:
        return delimiter
    return "\t" if path.suffix.lower() == ".tsv" else ","


def _parse_cell(raw: str | None):
    if raw is None:
        return ""
    text = raw.strip()
    if text == "":
        return ""
    try:
        return float(text)
    except ValueError:
        return text


def load_csv_columns(path: str | Path, *, delimiter: str | None = None) -> dict[str, list]:
    """Read a headered CSV/TSV into `{col_name: [...]}` parsing numeric cells to float."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Data file not found: {p}")
    delim = _resolve_delimiter(p, delimiter)
    with p.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh, delimiter=delim)
        if not reader.fieldnames:
            raise ValueError(f"CSV file has no header row: {p}")
        cols = [str(c).strip() for c in reader.fieldnames if c is not None]
        out: dict[str, list] = {c: [] for c in cols}
        for row in reader:
            if not any((v or "").strip() for v in row.values()):
                continue
            for raw_k, c in zip(reader.fieldnames, cols):
                out[c].append(_parse_cell(row.get(raw_k)))
    return out


def load_csv_groups(
    path: str | Path,
    group_col: str,
    value_col: str,
    *,
    delimiter: str | None = None,
) -> dict[str, list[float]]:
    """Read a tidy long-format CSV/TSV into `{group_name: [float_values...]}`."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Data file not found: {p}")
    delim = _resolve_delimiter(p, delimiter)
    groups: dict[str, list[float]] = {}
    with p.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh, delimiter=delim)
        if not reader.fieldnames:
            raise ValueError(f"CSV file has no header row: {p}")
        fields = [str(c).strip() for c in reader.fieldnames if c is not None]
        if group_col not in fields or value_col not in fields:
            raise ValueError(
                f"Expected columns {group_col!r} and {value_col!r} in {p}, found {fields}"
            )
        field_map = {str(c).strip(): c for c in reader.fieldnames if c is not None}
        gk, vk = field_map[group_col], field_map[value_col]
        for lineno, row in enumerate(reader, start=2):
            g_raw = (row.get(gk) or "").strip()
            v_raw = (row.get(vk) or "").strip()
            if not g_raw and not v_raw:
                continue
            try:
                val = float(v_raw)
            except ValueError as exc:
                raise ValueError(
                    f"Non-numeric value {v_raw!r} in column {value_col!r} at {p}:{lineno}"
                ) from exc
            groups.setdefault(g_raw, []).append(val)
    return groups


def load_csv_matrix(path: str | Path, *, delimiter: str | None = None) -> dict:
    """Read a labeled 2D CSV/TSV table (row labels in col 0, headers in row 0)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Data file not found: {p}")
    delim = _resolve_delimiter(p, delimiter)
    with p.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = [r for r in csv.reader(fh, delimiter=delim) if any(cell.strip() for cell in r)]
    if len(rows) < 2 or len(rows[0]) < 2:
        raise ValueError(f"CSV matrix must have at least 1 header row and 1 data row with >=2 columns: {p}")
    col_labels = [c.strip() for c in rows[0][1:]]
    ncols = len(col_labels)
    row_labels: list[str] = []
    values: list[list[float]] = []
    for r_idx, row in enumerate(rows[1:], start=2):
        if len(row) - 1 != ncols:
            raise ValueError(
                f"Row {r_idx} in {p} has {len(row) - 1} values, expected {ncols} matching header"
            )
        row_labels.append(row[0].strip())
        parsed_row: list[float] = []
        for cell in row[1:]:
            s = cell.strip()
            if s == "" or s.lower() in ("na", "nan", "null", "none", "-"):
                parsed_row.append(float("nan"))
            else:
                try:
                    parsed_row.append(float(s))
                except ValueError as exc:
                    raise ValueError(f"Non-numeric matrix cell {s!r} at {p}:{r_idx}") from exc
        values.append(parsed_row)
    return {"row_labels": row_labels, "col_labels": col_labels, "values": values}


def load_data(
    source,
    *,
    csv_mode: str = "columns",
    group_col: str | None = None,
    value_col: str | None = None,
) -> dict:
    """Load template data from None, dict, .json, .npz, or .csv/.tsv into a Python dict."""
    if source is None:
        return {}
    if isinstance(source, dict):
        return copy.deepcopy(source)
    if not isinstance(source, (str, Path)):
        raise TypeError(
            f"Unsupported data source type {type(source).__name__}; expected None, dict, str, or Path"
        )

    p = Path(source)
    if not p.exists():
        raise FileNotFoundError(f"Data file not found: {p}")
    ext = p.suffix.lower()

    if ext == ".json":
        obj = json.loads(p.read_text(encoding="utf-8-sig"))
        if not isinstance(obj, dict):
            raise ValueError(f"JSON data root must be an object/dict, got {type(obj).__name__}: {p}")
        return obj

    if ext == ".npz":
        out: dict = {}
        with np.load(p, allow_pickle=False) as z:
            if "__meta__" in z.files:
                raw_meta = z["__meta__"]
                meta_str = str(raw_meta.item() if raw_meta.ndim == 0 else raw_meta[0])
                meta = json.loads(meta_str)
                if not isinstance(meta, dict):
                    raise ValueError(f"__meta__ in {p} must decode to a JSON object/dict")
                out.update(meta)
            for k in z.files:
                if k == "__meta__":
                    continue
                arr = z[k]
                out[k] = arr.item() if arr.ndim == 0 else arr.tolist()
        return out

    if ext in (".csv", ".tsv"):
        if csv_mode == "columns":
            return load_csv_columns(p)
        if csv_mode == "groups":
            if not group_col or not value_col:
                raise ValueError("csv_mode='groups' requires both group_col and value_col")
            return load_csv_groups(p, group_col, value_col)
        if csv_mode == "matrix":
            return load_csv_matrix(p)
        raise ValueError(f"Unknown csv_mode {csv_mode!r}; expected 'columns', 'groups', or 'matrix'")

    raise ValueError(
        f"Unsupported data file extension {ext!r} for {p}; expected .json, .npz, .csv, or .tsv"
    )


def save_data(data, path: str | Path | None = None, *, indent: int = 2) -> str:
    """Serialize `data` as clean JSON string; optionally write UTF-8 to `path`."""
    text = json.dumps(json_ready(data), indent=indent, ensure_ascii=False)
    if path is not None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text + "\n", encoding="utf-8")
    return text


def merge_data(defaults: dict, override: dict | None) -> dict:
    """Deep-copy `defaults` and merge `override` (dicts merge recursively unless `_replace: True`; lists/scalars replace atomically)."""
    out = copy.deepcopy(defaults)
    if not override:
        return out
    if not isinstance(override, dict):
        raise ValueError(f"override must be a dict or None, got {type(override).__name__}")
    for key, val in override.items():
        if isinstance(val, dict) and val.get("_replace"):
            out[key] = {k: copy.deepcopy(v) for k, v in val.items() if k != "_replace"}
        elif key in out and isinstance(out[key], dict) and isinstance(val, dict):
            out[key] = merge_data(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def _is_num(val) -> bool:
    return isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(val, (bool, np.bool_))


def _is_int(val) -> bool:
    return isinstance(val, (int, np.integer)) and not isinstance(val, (bool, np.bool_))


def _check_field_type(field: str, val, type_spec: str, non_empty: bool = True) -> str | None:
    t = type_spec.strip().lower()
    if t in ("any", ""):
        return None
    if t == "str":
        return None if isinstance(val, str) else f"field '{field}' expected str, got {type(val).__name__}"
    if t == "bool":
        return None if isinstance(val, (bool, np.bool_)) else f"field '{field}' expected bool, got {type(val).__name__}"
    if t == "int":
        return None if _is_int(val) else f"field '{field}' expected int, got {type(val).__name__}"
    if t in ("float", "number"):
        return None if _is_num(val) else f"field '{field}' expected float, got {type(val).__name__}"
    if t == "dict":
        return None if isinstance(val, dict) else f"field '{field}' expected dict, got {type(val).__name__}"
    if t == "list":
        if not isinstance(val, (list, tuple, np.ndarray)):
            return f"field '{field}' expected list, got {type(val).__name__}"
        if non_empty and len(val) == 0:
            return f"field '{field}' must be non-empty"
        return None
    if t in ("list[float]", "list[number]", "array"):
        if not isinstance(val, (list, tuple, np.ndarray)):
            return f"field '{field}' expected list[float], got {type(val).__name__}"
        seq = val.tolist() if isinstance(val, np.ndarray) else list(val)
        if non_empty and len(seq) == 0:
            return f"field '{field}' must be a non-empty list[float]"
        if not all(_is_num(x) for x in seq):
            return f"field '{field}' elements must be numeric"
        return None
    if t == "list[int]":
        if not isinstance(val, (list, tuple, np.ndarray)):
            return f"field '{field}' expected list[int], got {type(val).__name__}"
        seq = val.tolist() if isinstance(val, np.ndarray) else list(val)
        if non_empty and len(seq) == 0:
            return f"field '{field}' must be a non-empty list[int]"
        if not all(_is_int(x) for x in seq):
            return f"field '{field}' elements must be int"
        return None
    if t == "list[str]":
        if not isinstance(val, (list, tuple, np.ndarray)):
            return f"field '{field}' expected list[str], got {type(val).__name__}"
        seq = val.tolist() if isinstance(val, np.ndarray) else list(val)
        if non_empty and len(seq) == 0:
            return f"field '{field}' must be a non-empty list[str]"
        if not all(isinstance(x, str) for x in seq):
            return f"field '{field}' elements must be str"
        return None
    if t == "list[dict]":
        if not isinstance(val, (list, tuple)):
            return f"field '{field}' expected list[dict], got {type(val).__name__}"
        if non_empty and len(val) == 0:
            return f"field '{field}' must be a non-empty list[dict]"
        if not all(isinstance(x, dict) for x in val):
            return f"field '{field}' elements must be dict"
        return None
    if t == "list[list[float]]":
        if not isinstance(val, (list, tuple, np.ndarray)):
            return f"field '{field}' expected list[list[float]], got {type(val).__name__}"
        rows = val.tolist() if isinstance(val, np.ndarray) else list(val)
        if non_empty and len(rows) == 0:
            return f"field '{field}' must be non-empty"
        for r in rows:
            if not isinstance(r, (list, tuple, np.ndarray)) or (non_empty and len(r) == 0):
                return f"field '{field}' rows must be non-empty numeric sequences"
            r_seq = r.tolist() if isinstance(r, np.ndarray) else list(r)
            if not all(_is_num(x) for x in r_seq):
                return f"field '{field}' elements must be numeric"
        return None
    if t == "matrix":
        if not isinstance(val, (list, tuple, np.ndarray)):
            return f"field '{field}' expected 2D matrix, got {type(val).__name__}"
        rows = val.tolist() if isinstance(val, np.ndarray) else list(val)
        if len(rows) == 0:
            return f"field '{field}' matrix must be non-empty"
        row_lens = set()
        for r in rows:
            if not isinstance(r, (list, tuple, np.ndarray)) or len(r) == 0:
                return f"field '{field}' matrix rows must be non-empty sequences"
            r_seq = r.tolist() if isinstance(r, np.ndarray) else list(r)
            if not all(_is_num(x) for x in r_seq):
                return f"field '{field}' matrix entries must be numeric"
            row_lens.add(len(r_seq))
        if len(row_lens) != 1:
            return f"field '{field}' matrix has inconsistent row lengths {sorted(row_lens)}"
        return None
    return None


def validate_data(data: dict, schema: dict, *, allow_extra: bool = True) -> dict:
    """Validate `data` dict against `schema` (`{field: {type, required, desc, shape}}`)."""
    if not isinstance(data, dict):
        raise ValueError(f"Template data validation failed: root must be dict, got {type(data).__name__}")
    errors: list[str] = []
    if not allow_extra:
        extra = sorted(set(data) - set(schema))
        if extra:
            errors.append(f"unexpected field(s): {', '.join(extra)}")

    for field, raw_spec in schema.items():
        spec = {"type": raw_spec} if isinstance(raw_spec, str) else dict(raw_spec)
        required = bool(spec.get("required", True))
        if field not in data or data[field] is None:
            if required:
                errors.append(f"missing required field '{field}'")
            continue
        val = data[field]
        non_empty = bool(spec.get("non_empty", True))
        err = _check_field_type(field, val, str(spec.get("type", "any")), non_empty=non_empty)
        if err:
            errors.append(err)
            continue
        shape_spec = spec.get("shape")
        if shape_spec is not None:
            try:
                actual = np.asarray(val, dtype=object).shape
            except Exception:
                errors.append(f"field '{field}' cannot determine shape for constraint {shape_spec}")
                continue
            if len(actual) != len(shape_spec) or any(
                exp is not None and act != exp for act, exp in zip(actual, shape_spec)
            ):
                errors.append(f"field '{field}' shape {actual} does not match expected {shape_spec}")

    if errors:
        raise ValueError("Template data validation failed: " + "; ".join(errors))
    return data


def adapt_template_data(raw, default_fn, schema: dict, *, csv_adapter=None, normalizer=None) -> dict:
    """Standard one-line adapter: load -> merge with defaults -> normalize -> validate."""
    defaults = copy.deepcopy(default_fn())
    if raw is None:
        merged = defaults
    elif isinstance(raw, (str, Path)) and Path(raw).suffix.lower() in (".csv", ".tsv") and csv_adapter is not None:
        p = Path(raw)
        if not p.exists():
            raise FileNotFoundError(f"Data file not found: {p}")
        override = csv_adapter(p)
        merged = merge_data(defaults, override)
    else:
        override = load_data(raw)
        merged = merge_data(defaults, override)

    if normalizer is not None:
        res = normalizer(merged)
        if res is not None:
            merged = res
    return validate_data(merged, schema)


def format_schema(stem: str, schema: dict) -> str:
    """Format a human-readable CLI table describing a template's DATA_SCHEMA."""
    if not schema:
        return f"Template: {stem}\n(no DATA_SCHEMA declared)"
    rows = []
    for field, raw_spec in schema.items():
        spec = {"type": raw_spec} if isinstance(raw_spec, str) else dict(raw_spec)
        ftype = str(spec.get("type", "any"))
        req = "yes" if spec.get("required", True) else "no"
        desc = str(spec.get("desc", ""))
        rows.append((str(field), ftype, req, desc))
    w_f = max(len("Field"), *(len(r[0]) for r in rows))
    w_t = max(len("Type"), *(len(r[1]) for r in rows))
    w_r = max(len("Req"), *(len(r[2]) for r in rows))
    lines = [
        f"Template: {stem}",
        f"{'Field':<{w_f}}  {'Type':<{w_t}}  {'Req':<{w_r}}  Description",
        f"{'-' * w_f}  {'-' * w_t}  {'-' * w_r}  {'-' * 40}",
    ]
    for f, t, r, d in rows:
        lines.append(f"{f:<{w_f}}  {t:<{w_t}}  {r:<{w_r}}  {d}")
    return "\n".join(lines)


__all__ = [
    "json_ready",
    "load_csv_columns",
    "load_csv_groups",
    "load_csv_matrix",
    "load_data",
    "save_data",
    "merge_data",
    "validate_data",
    "adapt_template_data",
    "format_schema",
]
