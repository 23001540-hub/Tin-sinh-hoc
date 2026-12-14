"""Cây Newick: đọc, ghi, kiểm tra, patristic và khoảng cách Robinson-Foulds (topology không gốc)."""
from collections import Counter
import numpy as np
from .errors import PhyloError


class Node:
    __slots__ = ("name", "length", "children")

    def __init__(self, name=None, length=None, children=None):
        self.name, self.length, self.children = name, length, list(children) if children else []

    def is_leaf(self):
        return not self.children


def postorder(n):
    for c in n.children:
        yield from postorder(c)
    yield n


def preorder(n):
    yield n
    for c in n.children:
        yield from preorder(c)


def leaf_names(root):
    return [n.name for n in postorder(root) if n.is_leaf()]


def parse_newick(text):
    s = text.strip()
    if not s.endswith(";"):
        raise PhyloError("NEWICK_SYNTAX", "thiếu dấu ';' ở cuối")
    s, pos = s[:-1], [0]

    def peek():
        return s[pos[0]] if pos[0] < len(s) else ""

    def read_label():
        start = pos[0]
        while pos[0] < len(s) and s[pos[0]] not in "(),:;":
            pos[0] += 1
        return s[start:pos[0]].strip()

    def read_length():
        if peek() != ":":
            return None
        pos[0] += 1
        start = pos[0]
        while pos[0] < len(s) and s[pos[0]] not in "(),;":
            pos[0] += 1
        try:
            return float(s[start:pos[0]])
        except ValueError:
            raise PhyloError("NEWICK_SYNTAX", "độ dài nhánh không phải số: " + s[start:pos[0]])

    def parse_node():
        if peek() == "(":
            pos[0] += 1
            kids = [parse_node()]
            while peek() == ",":
                pos[0] += 1
                kids.append(parse_node())
            if peek() != ")":
                raise PhyloError("NEWICK_SYNTAX", f"thiếu ')' tại vị trí {pos[0]}")
            pos[0] += 1
            name = read_label()
            return Node(name or None, read_length(), kids)
        name = read_label()
        if not name:
            raise PhyloError("NEWICK_SYNTAX", f"lá không có tên tại vị trí {pos[0]}")
        return Node(name, read_length())

    root = parse_node()
    if pos[0] != len(s):
        raise PhyloError("NEWICK_SYNTAX", "ký tự thừa sau cây: " + repr(s[pos[0]:]))
    return root


def to_newick(root, lengths=True, ndigits=6):
    def rec(n):
        label = n.name or ""
        if n.is_leaf():
            out = label
        else:
            out = "(" + ",".join(rec(c) for c in n.children) + ")" + label
        if lengths and n.length is not None and n is not root:
            out += ":" + f"{n.length:.{ndigits}f}"
        return out
    return rec(root) + ";"


def validate_tree(root, taxa=None, max_children=None):
    """Lá không trùng tên; nếu có taxa thì tập lá phải khớp; max_children giới hạn bậc (2 cho cây nhị phân có gốc)."""
    names = leaf_names(root)
    dup = sorted(x for x, c in Counter(names).items() if c > 1)
    if dup:
        raise PhyloError("DUP_LEAF", "lá trùng tên: " + ",".join(dup))
    for n in postorder(root):
        if not n.is_leaf() and len(n.children) < 2:
            raise PhyloError("NOT_BRANCHING", f"nút {n.name!r} chỉ có {len(n.children)} con")
        if max_children and len(n.children) > max_children and not (n is root and len(n.children) == 3 and max_children == 2):
            raise PhyloError("NOT_BINARY", f"nút {n.name!r} có {len(n.children)} con")
    if taxa is not None:
        missing, extra = sorted(set(names) - set(taxa)), sorted(set(taxa) - set(names))
        if missing:
            raise PhyloError("MISSING_TAXON", "lá không có trong danh sách taxon: " + ",".join(missing))
        if extra:
            raise PhyloError("EXTRA_TAXON", "taxon không có trong cây: " + ",".join(extra))


def splits(root):
    """Tập các phân hoạch không tầm thường {S | còn lại} của cây (quy về topology không gốc)."""
    taxa = frozenset(leaf_names(root))
    n = len(taxa)
    out = set()
    leaf_sets = {}
    for node in postorder(root):
        leaf_sets[id(node)] = frozenset([node.name]) if node.is_leaf() else frozenset().union(*(leaf_sets[id(c)] for c in node.children))
        s = leaf_sets[id(node)]
        if node is not root and 2 <= len(s) <= n - 2:
            out.add(frozenset([s, taxa - s]))
    return frozenset(out)


def rf_distance(t1, t2):
    """Robinson-Foulds giữa hai topology không gốc: (RF, RF chuẩn hóa). RF chuẩn hóa = RF / (2(n-3))."""
    a, b = frozenset(leaf_names(t1)), frozenset(leaf_names(t2))
    if a != b:
        raise PhyloError("LEAFSET_MISMATCH", "hai cây có tập lá khác nhau")
    n = len(a)
    s1, s2 = splits(t1), splits(t2)
    rf = len(s1 ^ s2)
    return rf, (rf / (2 * (n - 3)) if n >= 4 else 0.0)


def patristic_matrix(root, names=None):
    """Khoảng cách theo cây (tổng độ dài nhánh) giữa mọi cặp lá."""
    leaves = leaf_names(root)
    names = list(names) if names is not None else sorted(leaves)
    idx = {nm: i for i, nm in enumerate(names)}
    M = np.zeros((len(names), len(names)))

    def rec(n):
        if n.is_leaf():
            return {n.name: 0.0}
        groups = []
        for c in n.children:
            g = rec(c)
            w = c.length if c.length is not None else 0.0
            groups.append({k: v + w for k, v in g.items()})
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                for x, dx in groups[a].items():
                    for y, dy in groups[b].items():
                        M[idx[x], idx[y]] = M[idx[y], idx[x]] = dx + dy
        merged = {}
        for g in groups:
            merged.update(g)
        return merged
    rec(root)
    return names, M
