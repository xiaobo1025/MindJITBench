"""Output snapshots and per-leaf numerical checks for the paper adapters."""


def snapshot(value):
    import numpy as np
    if isinstance(value, dict):
        return {k: snapshot(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        items = [snapshot(v) for v in value]
        return tuple(items) if isinstance(value, tuple) else items
    if hasattr(value, "asnumpy"):
        return value.asnumpy().copy()
    if value is None or isinstance(value, (int, float, bool, str)):
        return np.asarray(value)
    raise TypeError(f"Unsupported output: {type(value)}")


def compare(ref, got):
    import numpy as np
    leaves = []

    def visit(a, b, path):
        if type(a) is not type(b):
            leaves.append(dict(path=path, passed=False, reason="container type"))
        elif isinstance(a, (tuple, list, dict)):
            same = a.keys() == b.keys() if isinstance(a, dict) else len(a) == len(b)
            if not same:
                leaves.append(dict(path=path, passed=False, reason="keys or length"))
                return
            for key in a if isinstance(a, dict) else range(len(a)):
                visit(a[key], b[key], f"{path}/{key}")
        else:
            row = dict(path=path, shape=a.shape, dtype=str(a.dtype), actual_shape=b.shape,
                       actual_dtype=str(b.dtype), passed=False)
            leaves.append(row)
            if a.shape != b.shape or a.dtype != b.dtype:
                return
            if a.dtype.kind not in "fc":
                row.update(passed=bool(np.array_equal(a, b)))
                return
            tol = 1e-2 if a.dtype.itemsize <= 2 else 1e-4
            finite = bool(np.isfinite(a).all() and np.isfinite(b).all())
            row.update(atol=tol, rtol=tol, finite=finite)
            if finite:
                delta = np.abs(b.astype(np.complex128 if a.dtype.kind == "c" else np.float64) - a)
                row.update(max_abs=float(delta.max(initial=0)),
                           passed=bool(np.allclose(b, a, atol=tol, rtol=tol)))

    visit(ref, got, "out")
    return dict(passed=bool(leaves) and all(x["passed"] for x in leaves), leaves=leaves)
