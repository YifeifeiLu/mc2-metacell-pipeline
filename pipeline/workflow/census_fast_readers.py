"""I/O-only fast readers for Census-schema partition H5ADs.

Each function reproduces a reference implementation in pilot_mc2/run_mc2_pilot.py exactly:
  obs_rows(obs, rows)                == dataframe(obs).iloc[rows]        (values, dtypes, column order, index)
  column_predicate(obs, f, pred)     == [pred(v) for v in read_column(obs[f])]  (full-length boolean mask)
  read_count_rows_coalesced(X, rows) == read_count_rows(X, rows)         (data, indices, indptr, dtypes)
Speed comes only from (a) decoding just the selected rows instead of every row of every column,
(b) evaluating predicates on the small category table instead of every cell, and (c) reading CSR rows
in a few large slices instead of one h5py read per contiguous run. No values, filters or algorithms change.
tests/test_census_fast_readers.py verifies equality on synthetic encodings and on real partitions.
"""
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

READER_VERSION = "census_fast_readers_v1"


def _dec(x):
    # identical to run_mc2_pilot.decode
    if isinstance(x, bytes):
        return x.decode()
    if isinstance(x, np.generic):
        return x.item()
    return x


def _decoded_rows(node, rows):
    """Decoded values of `rows` and a probe list whose pandas inference equals that of the full column list."""
    if isinstance(node, h5py.Dataset):
        arr = node[...]
        sub = [_dec(x) for x in arr[rows]]
        if arr.dtype.kind in "iu" and arr.size:
            # pandas infers int64 / uint64 / object for a list of Python ints from its range alone
            probe = [_dec(arr.min()), _dec(arr.max())]
        elif arr.dtype.kind in "fb" and arr.size:
            probe = [_dec(arr.flat[0])]  # homogeneous Python floats -> float64, bools -> bool
        else:
            probe = [_dec(x) for x in arr]
        return sub, probe
    if "categories" in node and "codes" in node:
        cats = [_dec(x) for x in node["categories"][...]]
        codes = node["codes"][...]
        used = np.unique(codes)
        probe = [cats[int(i)] if i >= 0 else None for i in used]  # same distinct values as the full list
        return [cats[int(i)] if i >= 0 else None for i in codes[rows]], probe
    if "values" in node and "mask" in node:
        vals, vprobe = _decoded_rows(node["values"], rows)
        mask = node["mask"][...]
        sub = [None if m else x for x, m in zip(vals, mask[rows])]
        full_vals = [_dec(x) for x in node["values"][...]]
        return sub, [None if m else x for x, m in zip(full_vals, mask)]
    raise ValueError(f"Unsupported metadata encoding {node.name}")


def _inferred_dtype(values):
    return pd.DataFrame({"c": values}).c.dtype if len(values) else np.dtype(object)


def obs_rows(group, rows):
    """Exactly run_mc2_pilot.dataframe(group).iloc[rows]."""
    rows = np.asarray(rows)
    index_key = _dec(group.attrs.get("_index", "_index"))
    cols, dtypes, index = {}, {}, None
    for key, node in group.items():
        if isinstance(node, h5py.Dataset) and node.dtype.kind in "SOU" and key != index_key:
            # string datasets: full-list inference is always object; avoid decoding every row
            sub = [_dec(x) for x in node[...][rows]]; dt = np.dtype(object)
        elif key == index_key:
            sub = [_dec(x) for x in node[...][rows]]; dt = None
        else:
            sub, probe = _decoded_rows(node, rows); dt = _inferred_dtype(probe)
        if key == index_key:
            index = sub
        else:
            cols[key] = sub; dtypes[key] = dt
    frame = pd.DataFrame(cols, index=pd.Index(index, name=None))
    for key, dt in dtypes.items():
        if frame[key].dtype != dt:
            frame[key] = frame[key].astype(dt)
    return frame


def column_predicate(group, field, pred):
    """Full-length boolean mask: pred(decoded value) for every row (None for missing)."""
    node = group[field]
    if isinstance(node, h5py.Group) and "categories" in node and "codes" in node:
        cats = [_dec(x) for x in node["categories"][...]]
        table = np.array([bool(pred(c)) for c in cats] + [bool(pred(None))], dtype=bool)
        codes = node["codes"][...].astype(np.int64)
        return table[np.where(codes >= 0, codes, len(cats))]
    if isinstance(node, h5py.Dataset):
        arr = node[...]
        uniq, inv = np.unique(arr, return_inverse=True)
        return np.array([bool(pred(_dec(u))) for u in uniq], dtype=bool)[inv.ravel()]
    if "values" in node and "mask" in node:
        vals = column_predicate(node, "values", pred)
        mask = node["mask"][...].astype(bool)
        return np.where(mask, bool(pred(None)), vals)
    raise ValueError(f"Unsupported metadata encoding {node.name}")


def read_count_rows_coalesced(group, rows, max_gap_entries=4_000_000):
    """Exactly run_mc2_pilot.read_count_rows(group, rows); far fewer h5py reads."""
    assert _dec(group.attrs["encoding-type"]) == "csr_matrix"
    shape = tuple(map(int, group.attrs["shape"]))
    rows = np.asarray(rows)
    assert rows.size and np.all(np.diff(rows) > 0)
    indptr = group["indptr"][...]
    starts = indptr[rows].astype(np.int64)
    ends = indptr[rows + 1].astype(np.int64)
    data_parts, index_parts = [], []
    i, n = 0, len(rows)
    while i < n:
        j = i
        while j + 1 < n and starts[j + 1] - ends[j] <= max_gap_entries:
            j += 1
        lo, hi = int(starts[i]), int(ends[j])
        d = group["data"][lo:hi]
        ix = group["indices"][lo:hi]
        for k in range(i, j + 1):
            data_parts.append(d[starts[k] - lo:ends[k] - lo])
            index_parts.append(ix[starts[k] - lo:ends[k] - lo])
        i = j + 1
    data = np.concatenate(data_parts) if data_parts else group["data"][0:0]
    indices = np.concatenate(index_parts) if index_parts else group["indices"][0:0]
    indptr_out = np.concatenate([[0], np.cumsum(ends - starts)])
    result = sparse.csr_matrix((data, indices, indptr_out), shape=(n, shape[1]))
    if not result.has_sorted_indices:
        result.sort_indices()
    assert result.shape == (n, shape[1]) and result.has_canonical_format
    return result


def raw_signature(group):
    """SHA-256 over the stored bytes of every array in an AnnData dataframe group (keys, attrs, values).

    Equal signatures imply identical decoded dataframes (same encoding, same bytes). Unequal signatures
    say nothing; callers then fall back to a full reference decode and compare decoded values.
    """
    import hashlib, json as _json
    h = hashlib.sha256()

    def visit(name, node):
        h.update(name.encode()); h.update(b"\0")
        h.update(_json.dumps({k: str(v) for k, v in sorted(node.attrs.items())}, sort_keys=True).encode())
        if isinstance(node, h5py.Dataset):
            arr = node[...]
            h.update(str(arr.dtype).encode()); h.update(str(arr.shape).encode())
            if arr.dtype.kind == "O":
                h.update(b"\x1f".join(x if isinstance(x, bytes) else str(x).encode() for x in arr.ravel()))
            else:
                h.update(np.ascontiguousarray(arr).tobytes())
    h.update(_json.dumps({k: str(v) for k, v in sorted(group.attrs.items())}, sort_keys=True).encode())
    group.visititems(visit)
    return h.hexdigest()
