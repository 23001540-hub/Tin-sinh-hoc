"""Mô phỏng tiến hóa: cây coalescent có đồng hồ phân tử, nhiễu tốc độ giữa các nhánh, tiến hóa trình tự JC69."""
import numpy as np
from .newick import Node, postorder, preorder, leaf_names

BASES = "ACGT"


def make_names(n):
    w = len(str(n))
    return [f"t{str(i + 1).zfill(w)}" for i in range(n)]


def coalescent_tree(n, rng, names=None):
    """Cây ultrametric theo coalescent Kingman: khi còn k dòng, thời gian chờ ~ Exp(k(k-1)/2). Độ dài nhánh theo đơn vị coalescent."""
    names = names or make_names(n)
    nodes = [Node(nm) for nm in names]
    heights = {id(x): 0.0 for x in nodes}
    t = 0.0
    while len(nodes) > 1:
        k = len(nodes)
        t += rng.exponential(2.0 / (k * (k - 1)))
        i, j = rng.choice(k, size=2, replace=False)
        a, b = nodes[i], nodes[j]
        a.length, b.length = t - heights[id(a)], t - heights[id(b)]
        p = Node(None, None, [a, b])
        heights[id(p)] = t
        nodes = [x for q, x in enumerate(nodes) if q not in (i, j)] + [p]
    return nodes[0]


def copy_tree(n):
    return Node(n.name, n.length, [copy_tree(c) for c in n.children])


def root_to_tip_mean(root):
    depth, out = {id(root): 0.0}, []
    for nd in preorder(root):
        for c in nd.children:
            depth[id(c)] = depth[id(nd)] + (c.length or 0.0)
        if nd.is_leaf():
            out.append(depth[id(nd)])
    return float(np.mean(out))


def scale_tree(root, factor):
    for nd in postorder(root):
        if nd.length is not None:
            nd.length *= factor
    return root


def set_depth(root, depth):
    """Co giãn cây để độ dài trung bình từ gốc tới lá bằng depth (số thay thế kỳ vọng trên một vị trí)."""
    return scale_tree(root, depth / root_to_tip_mean(root))


def randomize_rates(root, sigma, rng):
    """Nhân độ dài mỗi nhánh với hệ số lognormal trung bình 1 (sigma = độ lệch chuẩn của log). sigma = 0: giữ đồng hồ phân tử."""
    t = copy_tree(root)
    if sigma <= 0:
        return t
    for nd in postorder(t):
        if nd is not t and nd.length is not None:
            nd.length *= float(np.exp(rng.normal(-sigma ** 2 / 2.0, sigma)))
    return t


def evolve(root, L, rng):
    """Tiến hóa trình tự theo JC69 dọc cây (độ dài nhánh = số thay thế kỳ vọng mỗi vị trí). Trả {tên lá: chuỗi}."""
    seqs = {id(root): rng.integers(0, 4, size=L)}
    out = {}
    for nd in preorder(root):
        for c in nd.children:
            ell = c.length or 0.0
            p = 0.75 * (1.0 - np.exp(-4.0 * ell / 3.0))
            s = seqs[id(nd)].copy()
            ch = rng.random(L) < p
            s[ch] = (s[ch] + rng.integers(1, 4, size=int(ch.sum()))) % 4
            seqs[id(c)] = s
        if nd.is_leaf():
            out[nd.name] = "".join(BASES[x] for x in seqs[id(nd)])
    return out


def simulate_dataset(n, L, sigma, depth, seed):
    """Một bộ dữ liệu mô phỏng có cây thật biết trước. sigma = 0: đồng hồ phân tử; sigma > 0: tốc độ nhánh không đều."""
    rng = np.random.default_rng(seed)
    clock = set_depth(coalescent_tree(n, rng), depth)
    true_tree = randomize_rates(clock, sigma, rng)
    aln = evolve(true_tree, L, rng)
    return {"true_tree": true_tree, "aln": aln, "names": leaf_names(true_tree)}


def add_indels(seq, rng, rate=0.004, max_len=3):
    """Thêm chèn/xóa ngẫu nhiên (độ dài 1..max_len) vào một chuỗi; dùng để tạo dữ liệu thử cho bước gióng hàng nhiều chuỗi."""
    out, i = [], 0
    while i < len(seq):
        r = rng.random()
        if r < rate / 2:
            i += int(rng.integers(1, max_len + 1))                   # xóa
            continue
        out.append(seq[i])
        if r < rate:                                                  # chèn sau vị trí i
            out.extend(BASES[x] for x in rng.integers(0, 4, size=int(rng.integers(1, max_len + 1))))
        i += 1
    return "".join(out)
