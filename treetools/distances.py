"""Khoảng cách di truyền: p-distance và Jukes-Cantor (JC69)."""
import math
import numpy as np
from .errors import PhyloError

IUPAC_AMBIG = set("RYSWKMBDHVN")
VALID = set("ACGT-") | IUPAC_AMBIG
CODE = {"A": 0, "C": 1, "G": 2, "T": 3}


def encode(seq, name="?"):
    """A,C,G,T -> 0..3; gap '-' và ký tự nhập nhằng IUPAC -> -1 (thiếu). Ký tự khác: lỗi."""
    bad = sorted(set(seq) - VALID)
    if bad:
        raise PhyloError("INVALID_SYMBOL", f"{name}: ký tự không hợp lệ {bad} (chỉ nhận A,C,G,T,-, và mã IUPAC viết hoa)")
    return np.array([CODE.get(c, -1) for c in seq], dtype=np.int8)


def p_distance(a, b, min_sites=1):
    """Tỉ lệ vị trí khác nhau, chỉ xét các vị trí cả hai chuỗi đều có A,C,G,T (xóa theo cặp). Trả (p, số vị trí so sánh)."""
    if len(a) != len(b):
        raise PhyloError("UNEQUAL_LENGTH", f"hai chuỗi khác độ dài ({len(a)} và {len(b)}): cần gióng hàng trước")
    ea, eb = encode(a), encode(b)
    ok = (ea >= 0) & (eb >= 0)
    m = int(ok.sum())
    if m < max(1, min_sites):
        raise PhyloError("INSUFFICIENT_SITES", f"chỉ {m} vị trí so sánh được (cần ≥ {max(1, min_sites)})")
    return float((ea[ok] != eb[ok]).sum()) / m, m


def jc69_distance(p):
    """d = -(3/4) ln(1 - 4p/3). p >= 3/4: bão hòa, hàm báo lỗi."""
    if p < 0:
        raise PhyloError("INVALID_P", "p phải >= 0")
    if p >= 0.75:
        raise PhyloError("SATURATED", f"p = {p:.4f} >= 0,75: khoảng cách JC69 không xác định")
    return -0.75 * math.log(1.0 - 4.0 * p / 3.0)


def distance_matrix(aln, method="jc", min_sites=1, on_saturated="error", cap=5.0):
    """aln: {tên: chuỗi đã gióng}. Trả (names, D, info). on_saturated: 'error' hoặc 'cap' (đặt d = cap và đếm)."""
    if not aln:
        raise PhyloError("EMPTY_DATA", "alignment rỗng")
    names = list(aln)
    lens = {len(s) for s in aln.values()}
    if len(lens) != 1:
        raise PhyloError("UNEQUAL_LENGTH", "các chuỗi khác độ dài: cần gióng hàng trước")
    if method not in ("p", "jc"):
        raise PhyloError("BAD_METHOD", "method phải là 'p' hoặc 'jc'")
    enc = np.vstack([encode(aln[n], n) for n in names])
    n, L = enc.shape
    valid = enc >= 0
    D = np.zeros((n, n))
    sat = 0
    min_cmp = L
    for i in range(n):
        both = valid[i] & valid
        comp = both.sum(axis=1)
        mism = (both & (enc != enc[i])).sum(axis=1)
        for j in range(i + 1, n):
            if comp[j] < max(1, min_sites):
                raise PhyloError("INSUFFICIENT_SITES", f"{names[i]} và {names[j]}: chỉ {comp[j]} vị trí so sánh được")
            min_cmp = min(min_cmp, int(comp[j]))
            p = mism[j] / comp[j]
            if method == "p":
                d = p
            elif p >= 0.75:
                if on_saturated == "cap":
                    d, sat = cap, sat + 1
                else:
                    raise PhyloError("SATURATED", f"{names[i]} và {names[j]}: p = {p:.3f} >= 0,75")
            else:
                d = -0.75 * math.log(1.0 - 4.0 * p / 3.0)
            D[i, j] = D[j, i] = d
    return names, D, {"saturated_pairs": sat, "min_compared_sites": min_cmp}
