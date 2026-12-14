import itertools
import time
import unittest
import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
from treetools import (upgma, wpgma, neighbor_joining, check_matrix, to_newick, leaf_names, splits, rf_distance,
                       patristic_matrix, PhyloError)
from treetools.cluster import count_negative_lengths
from treetools.newick import postorder
from treetools.simulate import coalescent_tree, randomize_rates, set_depth
from .reference import ref_hierarchical, ref_nj_paths


def code_of(fn):
    try:
        fn()
    except PhyloError as e:
        return e.code
    return None


def rand_matrix(n, rng):
    A = rng.uniform(1, 10, size=(n, n))
    D = (A + A.T) / 2
    np.fill_diagonal(D, 0)
    return D


# Ví dụ UPGMA kinh điển 5 taxon (a-e), tính tay được
NAMES5 = list("abcde")
D_UPGMA = np.array([[0, 17, 21, 31, 23], [17, 0, 30, 34, 21], [21, 30, 0, 28, 39], [31, 34, 28, 0, 43], [23, 21, 39, 43, 0]], float)
# Ví dụ NJ 5 taxon cộng tính (cây thật: a-u 2, b-u 3, u-v 3, c-v 4, v-w 2, d-w 2, e-w 1)
D_NJ = np.array([[0, 5, 9, 9, 8], [5, 0, 10, 10, 9], [9, 10, 0, 8, 7], [9, 10, 8, 0, 3], [8, 9, 7, 3, 0]], float)


def clades_with_heights(root):
    out = []
    def rec(n):
        if n.is_leaf():
            return frozenset([n.name]), 0.0
        parts = [rec(c) for c in n.children]
        s = frozenset().union(*(p[0] for p in parts))
        h = parts[0][1] + (n.children[0].length or 0.0)
        out.append((s, h))
        return s, h
    rec(root)
    return out


class TestHandExamples(unittest.TestCase):
    def test_upgma_hand(self):
        root, log = upgma(D_UPGMA, NAMES5, trace=True)
        self.assertEqual(len(log), 4)
        self.assertEqual((log[0]["gộp"], log[0]["d"], log[0]["độ cao h"]), (("a", "b"), 17.0, 8.5))
        self.assertAlmostEqual(log[0]["khoảng cách mới"]["c"], 25.5)             # (21+30)/2
        self.assertEqual((log[1]["gộp"], log[1]["d"]), (("(a,b)", "e"), 22.0))   # (23+21)/2
        self.assertAlmostEqual(log[1]["khoảng cách mới"]["c"], 30.0)             # (2*25.5+39)/3
        self.assertEqual((log[2]["gộp"], log[2]["d"]), (("c", "d"), 28.0))
        self.assertAlmostEqual(log[3]["d"], 33.0)                               # 198 / 6
        self.assertAlmostEqual(log[3]["độ cao h"], 16.5)
        self.assertEqual(to_newick(root, ndigits=3), "(((a:8.500,b:8.500):2.500,e:11.000):5.500,(c:14.000,d:14.000):2.500);")

    def test_wpgma_hand_differs_in_height_not_topology(self):
        root_u, _ = upgma(D_UPGMA, NAMES5, trace=True)
        root_w, log = wpgma(D_UPGMA, NAMES5, trace=True)
        self.assertAlmostEqual(log[1]["khoảng cách mới"]["c"], 32.25)            # (25.5+39)/2
        self.assertAlmostEqual(log[1]["khoảng cách mới"]["d"], 37.75)            # (32.5+43)/2
        self.assertAlmostEqual(log[3]["độ cao h"], 17.5)                         # d = 35
        self.assertEqual(rf_distance(root_u, root_w)[0], 0)

    def test_nj_hand_additive(self):
        root = neighbor_joining(D_NJ, NAMES5)
        names, P = patristic_matrix(root, NAMES5)
        np.testing.assert_allclose(P, D_NJ, atol=1e-9)                           # cây cộng tính: tái tạo đúng khoảng cách
        self.assertEqual(splits(root), frozenset({frozenset({frozenset("ab"), frozenset("cde")}), frozenset({frozenset("de"), frozenset("abc")})}))
        lens = {n.name: n.length for n in postorder(root) if n.is_leaf()}
        for k, v in {"a": 2, "b": 3, "c": 4, "d": 2, "e": 1}.items():         # độ dài nhánh lá của cây thật
            self.assertAlmostEqual(lens[k], v, places=9)
        self.assertEqual(count_negative_lengths(root), 0)

    def test_nj_first_step_q_values(self):
        root, log = neighbor_joining(D_NJ, NAMES5, trace=True)
        self.assertEqual(len(log), 2)                                           # n=5: 2 lần gộp, còn 3 nút
        r = D_NJ.sum(axis=1)
        Q = 3 * D_NJ - r[:, None] - r[None, :]
        np.fill_diagonal(Q, np.inf)
        self.assertAlmostEqual(log[0]["Q min"], Q.min())
        self.assertAlmostEqual(log[0]["d_i"] + log[0]["d_j"], D_NJ[np.unravel_index(np.argmin(Q), Q.shape)])


class TestExactRecovery(unittest.TestCase):
    def test_ultrametric_exact(self):
        for seed in range(20):
            rng = np.random.default_rng(seed)
            n = int(rng.integers(4, 15))
            t = coalescent_tree(n, rng)
            names, P = patristic_matrix(t)
            for fn in (upgma, wpgma):
                est = fn(P, names)
                self.assertEqual(rf_distance(est, t)[0], 0, (fn.__name__, seed))
                _, P2 = patristic_matrix(est, names)
                np.testing.assert_allclose(P2, P, atol=1e-9)

    def test_additive_exact_nj(self):
        for seed in range(20):
            rng = np.random.default_rng(100 + seed)
            n = int(rng.integers(4, 15))
            t = randomize_rates(coalescent_tree(n, rng), 1.2, rng)               # cây không có đồng hồ phân tử
            names, P = patristic_matrix(t)
            est = neighbor_joining(P, names)
            self.assertEqual(rf_distance(est, t)[0], 0, seed)
            _, P2 = patristic_matrix(est, names)
            np.testing.assert_allclose(P2, P, atol=1e-8)

    def test_upgma_fails_without_clock(self):
        """Phản ví dụ: ma trận cộng tính nhưng không siêu metric, UPGMA ra topology sai còn NJ đúng."""
        # khoảng cách: AB=6, CD=6, AC=12, AD=8, BC=8, BD=4. UPGMA gộp (B,D) đầu tiên vì BD nhỏ nhất: sai topology
        t_true_nwk = "((A:5,B:1):1,(C:5,D:1):1);"      # hai nhánh dài A và C; B, D ngắn
        from treetools import parse_newick
        t = parse_newick(t_true_nwk)
        names, P = patristic_matrix(t, list("ABCD"))
        nj = neighbor_joining(P, names)
        self.assertEqual(rf_distance(nj, t)[0], 0)
        up = upgma(P, names)
        self.assertEqual(rf_distance(up, t)[0], 2)
        self.assertEqual(rf_distance(wpgma(P, names), t)[0], 2)


class TestIndependentCrosscheck(unittest.TestCase):
    def test_scipy_average_and_weighted(self):
        rng = np.random.default_rng(7)
        for n in (4, 7, 12, 25):
            D = rand_matrix(n, rng)
            names = [f"s{i}" for i in range(n)]
            for fn, method in ((upgma, "average"), (wpgma, "weighted")):
                Z = linkage(squareform(D, checks=False), method=method)
                ours = sorted(clades_with_heights(fn(D, names)), key=lambda x: (x[1], sorted(x[0])))
                # dựng cụm từ ma trận liên kết của scipy
                members = {i: frozenset([names[i]]) for i in range(n)}
                sp = []
                for k, (a, b, h, _) in enumerate(Z):
                    members[n + k] = members[int(a)] | members[int(b)]
                    sp.append((members[n + k], h / 2.0))
                sp.sort(key=lambda x: (x[1], sorted(x[0])))
                self.assertEqual([c for c, _ in ours], [c for c, _ in sp], (fn.__name__, n))
                np.testing.assert_allclose([h for _, h in ours], [h for _, h in sp], atol=1e-9)

    def test_reference_implementations(self):
        rng = np.random.default_rng(11)
        for trial in range(40):
            n = int(rng.integers(3, 16))
            D = rand_matrix(n, rng)
            names = [f"x{i}" for i in range(n)]
            for fn, weighted in ((upgma, False), (wpgma, True)):
                ref = ref_hierarchical(D.tolist(), names, weighted)
                ours = clades_with_heights(fn(D, names))
                self.assertEqual({c for c, _ in ref}, {c for c, _ in ours})
                self.assertEqual(sorted(round(h, 9) for _, h in ref), sorted(round(h, 9) for _, h in ours))
            nj = neighbor_joining(D, names)
            _, P = patristic_matrix(nj, names)
            np.testing.assert_allclose(P, np.array(ref_nj_paths(D.tolist(), names)), atol=1e-8)


class TestEdgeCases(unittest.TestCase):
    def test_two_taxa(self):
        D = np.array([[0, 6.0], [6.0, 0]])
        for fn in (upgma, wpgma, neighbor_joining):
            r = fn(D, ["a", "b"])
            self.assertEqual(sorted(leaf_names(r)), ["a", "b"])
            self.assertEqual([c.length for c in r.children], [3.0, 3.0])

    def test_three_taxa_nj_formula(self):
        D = np.array([[0, 5, 9], [5, 0, 10], [9, 10, 0.0]])
        r = neighbor_joining(D, ["a", "b", "c"])
        self.assertEqual({c.name: c.length for c in r.children}, {"a": 2.0, "b": 3.0, "c": 7.0})

    def test_identical_sequences_zero_distance(self):
        D = np.array([[0, 0, 4], [0, 0, 4], [4, 4, 0.0]])
        r = upgma(D, ["a", "b", "c"])
        self.assertEqual(rf_distance(r, r)[0], 0)
        lens = {n.name: n.length for n in postorder(r) if n.is_leaf()}
        self.assertEqual(lens["a"], 0.0)
        self.assertEqual(lens["b"], 0.0)
        self.assertEqual(lens["c"], 2.0)

    def test_all_equal_distances_deterministic(self):
        D = np.ones((5, 5)) - np.eye(5)
        for fn in (upgma, wpgma, neighbor_joining):
            a = to_newick(fn(D, list("abcde")))
            b = to_newick(fn(D, list("abcde")))
            self.assertEqual(a, b)
        D4 = np.ones((4, 4)) - np.eye(4)
        # hòa: luôn gộp cặp đầu tiên theo thứ tự (i, j); mọi độ cao đều 0,5 nên nhánh nội bộ dài 0
        self.assertEqual(to_newick(upgma(D4, list("abcd")), ndigits=2), "(((a:0.50,b:0.50):0.00,c:0.50):0.00,d:0.50);")

    def test_invalid_inputs(self):
        ok = np.array([[0, 1.0], [1.0, 0]])
        self.assertEqual(code_of(lambda: upgma([[0, 1, 2], [1, 0, 3]], ["a", "b"])), "NOT_SQUARE")
        self.assertEqual(code_of(lambda: upgma([[0, 1], [1, 0]], ["a"])), "NAME_COUNT_MISMATCH")
        self.assertEqual(code_of(lambda: upgma(ok, ["a", "a"])), "DUP_NAME")
        self.assertEqual(code_of(lambda: upgma([[0.0]], ["a"])), "TOO_FEW_TAXA")
        self.assertEqual(code_of(lambda: upgma([[0, np.nan], [np.nan, 0]], ["a", "b"])), "NOT_FINITE")
        self.assertEqual(code_of(lambda: wpgma([[0, 1], [2, 0]], ["a", "b"])), "NOT_SYMMETRIC")
        self.assertEqual(code_of(lambda: neighbor_joining([[1, 1], [1, 0]], ["a", "b"])), "NONZERO_DIAGONAL")
        self.assertEqual(code_of(lambda: neighbor_joining([[0, -1], [-1, 0]], ["a", "b"])), "NEGATIVE_DISTANCE")
        self.assertEqual(code_of(lambda: upgma([[0, "x"], ["x", 0]], ["a", "b"])), "NOT_SQUARE")

    def test_input_not_modified(self):
        D = D_UPGMA.copy()
        for fn in (upgma, wpgma, neighbor_joining):
            fn(D, NAMES5)
            np.testing.assert_array_equal(D, D_UPGMA)

    def test_nj_negative_branch_and_clamp(self):
        rng = np.random.default_rng(5)                                             # ma trận ngẫu nhiên (không cộng tính) cho độ dài âm
        A = rng.uniform(1, 10, (5, 5))
        D = (A + A.T) / 2
        np.fill_diagonal(D, 0)
        r = neighbor_joining(D, list("abcde"))
        self.assertGreater(count_negative_lengths(r), 0)
        r2 = neighbor_joining(D, list("abcde"), clamp_negative=True)
        self.assertEqual(count_negative_lengths(r2), 0)
        self.assertEqual(splits(r), splits(r2))                                    # clamp không đổi topology

    def test_upgma_branch_lengths_nonnegative(self):
        rng = np.random.default_rng(3)
        for _ in range(30):
            n = int(rng.integers(3, 15))
            D = rand_matrix(n, rng)
            for fn in (upgma, wpgma):
                r = fn(D, [f"n{i}" for i in range(n)])
                self.assertEqual(count_negative_lengths(r), 0)


class TestInvariance(unittest.TestCase):
    def test_permutation_invariance(self):
        rng = np.random.default_rng(5)
        for _ in range(20):
            n = int(rng.integers(5, 12))
            D = rand_matrix(n, rng)
            names = [f"p{i}" for i in range(n)]
            perm = rng.permutation(n)
            D2 = D[np.ix_(perm, perm)]
            names2 = [names[i] for i in perm]
            for fn in (upgma, wpgma, neighbor_joining):
                self.assertEqual(splits(fn(D, names)), splits(fn(D2, names2)), fn.__name__)

    def test_scaling_invariance(self):
        rng = np.random.default_rng(6)
        D = rand_matrix(9, rng)
        names = [f"q{i}" for i in range(9)]
        for fn in (upgma, wpgma, neighbor_joining):
            a, b = fn(D, names), fn(D * 3.5, names)
            self.assertEqual(splits(a), splits(b))
            np.testing.assert_allclose(patristic_matrix(b, names)[1], 3.5 * patristic_matrix(a, names)[1], atol=1e-9)

    def test_tree_metric_dominates(self):
        """UPGMA/WPGMA: khoảng cách cây = 2h của nút gộp, nên ultrametric (ba khoảng cách bất kỳ có hai giá trị bằng nhau là lớn nhất)."""
        rng = np.random.default_rng(8)
        D = rand_matrix(10, rng)
        names = [f"m{i}" for i in range(10)]
        for fn in (upgma, wpgma):
            _, P = patristic_matrix(fn(D, names), names)
            for i, j, k in itertools.combinations(range(10), 3):
                a, b, c = sorted([P[i, j], P[i, k], P[j, k]])
                self.assertAlmostEqual(b, c, places=9)

    def test_trace_length(self):
        D = rand_matrix(8, np.random.default_rng(1))
        names = [f"z{i}" for i in range(8)]
        self.assertEqual(len(upgma(D, names, trace=True)[1]), 7)
        self.assertEqual(len(neighbor_joining(D, names, trace=True)[1]), 5)

    def test_wpgma_upgma_can_differ_in_topology(self):
        found = False
        for seed in range(3000):
            rng = np.random.default_rng(seed)
            D = rand_matrix(6, rng)
            names = list("abcdef")
            if splits(upgma(D, names)) != splits(wpgma(D, names)):
                found = True
                break
        self.assertTrue(found)

    def test_scaling_runs_fast(self):
        rng = np.random.default_rng(2)
        D = rand_matrix(300, rng)
        names = [f"w{i}" for i in range(300)]
        t0 = time.perf_counter()
        for fn in (upgma, wpgma, neighbor_joining):
            fn(D, names)
        self.assertLess(time.perf_counter() - t0, 30)


if __name__ == "__main__":
    unittest.main()
