"""UPGMA, WPGMA và Neighbor-Joining tự cài đặt (numpy chỉ dùng cho mảng, không gọi thuật toán dựng cây có sẵn)."""
import numpy as np
from .errors import PhyloError
from .newick import Node


def check_matrix(D, names, tol=1e-9):
    """Kiểm tra ma trận khoảng cách: vuông, đối xứng, đường chéo 0, không âm, hữu hạn, tên không trùng. Không tự sửa."""
    try:
        D = np.asarray(D, dtype=float)
    except (ValueError, TypeError):
        raise PhyloError("NOT_SQUARE", "ma trận không đều (các hàng khác độ dài)")
    if D.ndim != 2 or D.shape[0] != D.shape[1]:
        raise PhyloError("NOT_SQUARE", f"ma trận phải vuông, nhận dạng {D.shape}")
    n = D.shape[0]
    names = list(names)
    if len(names) != n:
        raise PhyloError("NAME_COUNT_MISMATCH", f"{len(names)} tên nhưng ma trận {n} x {n}")
    if len(set(names)) != n:
        raise PhyloError("DUP_NAME", "tên taxon bị trùng")
    if n < 2:
        raise PhyloError("TOO_FEW_TAXA", "cần ít nhất 2 taxon")
    if not np.isfinite(D).all():
        raise PhyloError("NOT_FINITE", "ma trận có NaN hoặc vô cực")
    if np.abs(D - D.T).max() > tol:
        raise PhyloError("NOT_SYMMETRIC", "ma trận không đối xứng")
    if np.abs(np.diag(D)).max() > tol:
        raise PhyloError("NONZERO_DIAGONAL", "đường chéo phải bằng 0")
    if (D < -tol).any():
        raise PhyloError("NEGATIVE_DISTANCE", "ma trận có khoảng cách âm")
    D = (D + D.T) / 2.0
    np.fill_diagonal(D, 0.0)
    return D


def _label(node):
    from .newick import leaf_names
    return "(" + ",".join(leaf_names(node)) + ")" if not node.is_leaf() else node.name


def _agglomerative(D, names, weighted, trace=False):
    D = check_matrix(D, names)
    n = len(names)
    M = D.copy()
    np.fill_diagonal(M, np.inf)
    nodes = [Node(nm) for nm in names]
    size, height = [1] * n, [0.0] * n
    active = np.ones(n, dtype=bool)
    log = []
    for step in range(1, n):
        i, j = divmod(int(np.argmin(M)), n)            # hòa: lấy cặp đầu tiên theo thứ tự (i, j)
        if i > j:
            i, j = j, i
        d = float(M[i, j])
        h = d / 2.0
        for k_, node_ in ((i, nodes[i]), (j, nodes[j])):
            ln = h - height[k_]
            node_.length = 0.0 if abs(ln) < 1e-12 else ln
        merged = Node(None, None, [nodes[i], nodes[j]])
        if weighted:
            new = (M[i] + M[j]) / 2.0                  # WPGMA: trung bình không trọng số của hai khoảng cách
        else:
            new = (size[i] * M[i] + size[j] * M[j]) / (size[i] + size[j])   # UPGMA: trung bình theo kích thước cụm
        if trace:
            log.append({"bước": step, "gộp": (_label(nodes[i]), _label(nodes[j])), "d": d, "độ cao h": h,
                        "khoảng cách mới": {names[k]: float(new[k]) for k in range(n) if active[k] and k not in (i, j)}})
        new[i] = new[j] = np.inf
        new[~active] = np.inf
        M[i, :] = new
        M[:, i] = new
        M[j, :] = np.inf
        M[:, j] = np.inf
        active[j] = False
        nodes[i], size[i], height[i] = merged, size[i] + size[j], h
    root = nodes[int(np.flatnonzero(active)[0])]
    return (root, log) if trace else root


def upgma(D, names, trace=False):
    """UPGMA: khoảng cách cụm = trung bình theo kích thước cụm; cây có gốc, độ cao h = d/2."""
    return _agglomerative(D, names, weighted=False, trace=trace)


def wpgma(D, names, trace=False):
    """WPGMA: khoảng cách cụm = trung bình đơn giản của hai khoảng cách cũ; cây có gốc, độ cao h = d/2."""
    return _agglomerative(D, names, weighted=True, trace=trace)


def neighbor_joining(D, names, clamp_negative=False, trace=False):
    """Neighbor-Joining (Saitou-Nei). Cây không gốc, gốc ba nhánh (nút cuối). Độ dài âm được giữ nguyên trừ khi clamp_negative=True."""
    D = check_matrix(D, names)
    n = len(names)
    log = []
    nodes = [Node(nm) for nm in names]
    if n == 2:
        root = Node(None, None, nodes)
        for c in nodes:
            c.length = D[0, 1] / 2.0
        return (root, log) if trace else root
    M = D.copy()
    act = np.ones(n, dtype=bool)
    m = n
    while m > 3:
        idx = np.flatnonzero(act)
        sub = M[np.ix_(idx, idx)]
        r = sub.sum(axis=1)
        Q = (m - 2) * sub - r[:, None] - r[None, :]
        np.fill_diagonal(Q, np.inf)
        a, b = divmod(int(np.argmin(Q)), m)            # hòa: lấy cặp đầu tiên
        if a > b:
            a, b = b, a
        i, j = int(idx[a]), int(idx[b])
        dij = float(sub[a, b])
        di = dij / 2.0 + (r[a] - r[b]) / (2.0 * (m - 2))
        dj = dij - di
        if trace:
            log.append({"bước": n - m + 1, "gộp": (_label(nodes[i]), _label(nodes[j])), "Q min": float(Q[a, b]), "d_i": float(di), "d_j": float(dj)})
        nodes[i].length, nodes[j].length = float(di), float(dj)
        u = Node(None, None, [nodes[i], nodes[j]])
        new = (M[i] + M[j] - dij) / 2.0
        M[i, :] = new
        M[:, i] = new
        M[i, i] = 0.0
        act[j] = False
        nodes[i] = u
        m -= 1
    a, b, c = (int(x) for x in np.flatnonzero(act))
    la = (M[a, b] + M[a, c] - M[b, c]) / 2.0
    lb = (M[a, b] + M[b, c] - M[a, c]) / 2.0
    lc = (M[a, c] + M[b, c] - M[a, b]) / 2.0
    for nd, ln in ((nodes[a], la), (nodes[b], lb), (nodes[c], lc)):
        nd.length = float(ln)
    root = Node(None, None, [nodes[a], nodes[b], nodes[c]])
    if clamp_negative:
        stack = [root]
        while stack:
            x = stack.pop()
            if x.length is not None and x.length < 0:
                x.length = 0.0
            stack.extend(x.children)
    return (root, log) if trace else root


def count_negative_lengths(root, tol=1e-12):
    cnt, stack = 0, [root]
    while stack:
        x = stack.pop()
        if x.length is not None and x.length < -tol:
            cnt += 1
        stack.extend(x.children)
    return cnt
