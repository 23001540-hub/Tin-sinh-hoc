"""FASTA, làm sạch trình tự và gióng hàng nhiều chuỗi kiểu 'ngôi sao' (center-star) với gióng hàng cặp toàn cục có dải (Bài 05)."""
from .errors import PhyloError
from .distances import VALID


def read_fasta(text):
    seqs, name, buf = {}, None, []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if name is not None:
                seqs[name] = "".join(buf)
            name = line[1:].split()[0] if line[1:].split() else ""
            if not name:
                raise PhyloError("FASTA_FORMAT", "dòng tiêu đề rỗng")
            if name in seqs:
                raise PhyloError("DUP_NAME", f"tên trùng trong FASTA: {name}")
            buf = []
        else:
            if name is None:
                raise PhyloError("FASTA_FORMAT", "chuỗi xuất hiện trước dòng tiêu đề '>'")
            buf.append(line)
    if name is not None:
        seqs[name] = "".join(buf)
    if not seqs:
        raise PhyloError("EMPTY_DATA", "không có bản ghi FASTA")
    return seqs


def write_fasta(seqs, width=70):
    out = []
    for k, v in seqs.items():
        out.append(">" + k)
        out.extend(v[i:i + width] for i in range(0, len(v), width))
    return "\n".join(out) + "\n"


def clean_sequences(seqs, min_length=100, max_ambiguous_frac=0.02):
    """Chuẩn hóa: chữ hoa, U -> T, bỏ khoảng trắng. Loại chuỗi quá ngắn hoặc có nhiều ký tự nhập nhằng; ký tự lạ là lỗi. Trả (chuỗi sạch, danh sách bị loại)."""
    clean, dropped = {}, []
    for k, v in seqs.items():
        s = "".join(v.split()).upper().replace("U", "T")
        bad = sorted(set(s) - VALID)
        if bad:
            raise PhyloError("INVALID_SYMBOL", f"{k}: ký tự không hợp lệ {bad}")
        s = s.replace("-", "")
        amb = sum(1 for c in s if c not in "ACGT")
        if len(s) < min_length:
            dropped.append((k, f"quá ngắn ({len(s)} < {min_length})"))
        elif amb / len(s) > max_ambiguous_frac:
            dropped.append((k, f"quá nhiều ký tự nhập nhằng ({amb}/{len(s)})"))
        else:
            clean[k] = s
    return clean, dropped


def nw_banded(a, b, match=2, mismatch=-1, gap=-2, band=None):
    """Gióng hàng toàn cục Needleman-Wunsch (gap tuyến tính) chỉ tính trong dải quanh đường chéo; band=None: tính đủ."""
    la, lb = len(a), len(b)
    NEG = -10 ** 9
    if band is None or band >= max(la, lb):
        lo = lambda i: 0
        hi = lambda i: lb
    else:
        band = max(band, abs(la - lb) + 2)
        lo = lambda i: max(0, int(i * lb / max(la, 1)) - band)
        hi = lambda i: min(lb, int(i * lb / max(la, 1)) + band)
    ptr = [bytearray(lb + 1) for _ in range(la + 1)]      # 1 chéo, 2 trên, 3 trái
    prev = [NEG] * (lb + 1)
    for j in range(0, hi(0) + 1):
        prev[j] = j * gap
        ptr[0][j] = 3
    for i in range(1, la + 1):
        cur = [NEG] * (lb + 1)
        jl, jh = lo(i), hi(i)
        for j in range(jl, jh + 1):
            best, p = NEG, 0
            if j == 0:
                best, p = i * gap, 2
            else:
                if prev[j - 1] > NEG:
                    best, p = prev[j - 1] + (match if a[i - 1] == b[j - 1] else mismatch), 1
                if prev[j] > NEG and prev[j] + gap > best:
                    best, p = prev[j] + gap, 2
                if cur[j - 1] > NEG and cur[j - 1] + gap > best:
                    best, p = cur[j - 1] + gap, 3
            cur[j] = best
            ptr[i][j] = p
        prev = cur
    if prev[lb] <= NEG:
        raise PhyloError("BAND_TOO_NARROW", "dải quá hẹp để gióng hàng toàn cục")
    i, j, ra, rb = la, lb, [], []
    while i > 0 or j > 0:
        p = ptr[i][j]
        if p == 1:
            ra.append(a[i - 1]); rb.append(b[j - 1]); i -= 1; j -= 1
        elif p == 2:
            ra.append(a[i - 1]); rb.append("-"); i -= 1
        else:
            ra.append("-"); rb.append(b[j - 1]); j -= 1
    return "".join(reversed(ra)), "".join(reversed(rb)), prev[lb]


def _kmers(s, k=5):
    return {s[i:i + k] for i in range(len(s) - k + 1)}


def center_star_msa(seqs, band=None):
    """Chọn chuỗi trung tâm (giống các chuỗi khác nhất theo k-mer), gióng hàng cặp với trung tâm rồi gộp khe ('một khi đã có khe thì mãi có khe')."""
    names = list(seqs)
    if len(names) < 2:
        raise PhyloError("TOO_FEW_TAXA", "cần ít nhất 2 chuỗi")
    km = {k: _kmers(seqs[k]) for k in names}
    def dist(a, b):
        u = len(km[a] | km[b])
        return 1.0 - (len(km[a] & km[b]) / u if u else 0.0)
    center = min(names, key=lambda a: sum(dist(a, b) for b in names if b != a))
    c = seqs[center]
    lc = len(c)
    ins, mat = {}, {}
    for k in names:
        if k == center:
            continue
        ac, ak, _ = nw_banded(c, seqs[k], band=band)
        ins_k, mat_k, pos = [[] for _ in range(lc + 1)], ["-"] * lc, 0
        for x, y in zip(ac, ak):
            if x == "-":
                ins_k[pos].append(y)
            else:
                mat_k[pos] = y
                pos += 1
        ins[k], mat[k] = ins_k, mat_k
    width = [max([len(ins[k][i]) for k in ins] + [0]) for i in range(lc + 1)]
    out = {}
    for k in names:
        parts = []
        for i in range(lc + 1):
            if k == center:
                parts.append("-" * width[i])
                if i < lc:
                    parts.append(c[i])
            else:
                parts.append("".join(ins[k][i]).ljust(width[i], "-"))
                if i < lc:
                    parts.append(mat[k][i])
        out[k] = "".join(parts)
    return out


def trim_alignment(aln, max_gap_fraction=0.5):
    """Bỏ các cột có tỉ lệ gap > max_gap_fraction (cột toàn gap luôn bị bỏ)."""
    names = list(aln)
    L = len(aln[names[0]])
    keep = [j for j in range(L) if sum(aln[k][j] == "-" for k in names) / len(names) <= max_gap_fraction and not all(aln[k][j] == "-" for k in names)]
    return {k: "".join(aln[k][j] for j in keep) for k in names}, len(keep)
