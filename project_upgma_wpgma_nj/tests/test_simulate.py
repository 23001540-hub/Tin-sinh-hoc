import unittest
import numpy as np
from treetools import distance_matrix, patristic_matrix, rf_distance, leaf_names
from treetools.newick import Node, postorder, preorder
from treetools.simulate import (coalescent_tree, randomize_rates, set_depth, root_to_tip_mean, evolve, simulate_dataset, copy_tree, make_names)


def depths(root):
    d, out = {id(root): 0.0}, []
    for n in preorder(root):
        for c in n.children:
            d[id(c)] = d[id(n)] + c.length
        if n.is_leaf():
            out.append(d[id(n)])
    return out


class TestSimulate(unittest.TestCase):
    def test_names(self):
        self.assertEqual(make_names(3), ["t1", "t2", "t3"])
        self.assertEqual(make_names(12)[0], "t01")

    def test_coalescent_is_ultrametric_binary(self):
        for seed in range(15):
            rng = np.random.default_rng(seed)
            t = coalescent_tree(int(rng.integers(2, 30)), rng)
            d = depths(t)
            self.assertLess(max(d) - min(d), 1e-9)
            for n in postorder(t):
                self.assertIn(len(n.children), (0, 2))
                if n is not t:
                    self.assertGreaterEqual(n.length, 0)

    def test_set_depth(self):
        rng = np.random.default_rng(1)
        t = set_depth(coalescent_tree(10, rng), 0.37)
        self.assertAlmostEqual(root_to_tip_mean(t), 0.37)

    def test_sigma_zero_keeps_clock_and_positive_breaks_it(self):
        rng = np.random.default_rng(2)
        t = set_depth(coalescent_tree(12, rng), 0.3)
        t0 = randomize_rates(t, 0.0, rng)
        self.assertLess(max(depths(t0)) - min(depths(t0)), 1e-9)
        t1 = randomize_rates(t, 1.0, rng)
        self.assertGreater(max(depths(t1)) - min(depths(t1)), 1e-3)
        self.assertEqual(rf_distance(t, t1)[0], 0)                   # chỉ đổi độ dài nhánh, topology giữ nguyên

    def test_rate_multiplier_mean_is_one(self):
        rng = np.random.default_rng(3)
        base = Node(None, None, [Node(f"l{i}", 1.0) for i in range(20000)])
        r = randomize_rates(base, 1.0, rng)
        self.assertAlmostEqual(float(np.mean([c.length for c in r.children])), 1.0, delta=0.04)

    def test_deterministic_given_seed(self):
        a = simulate_dataset(8, 200, 0.5, 0.3, seed=42)
        b = simulate_dataset(8, 200, 0.5, 0.3, seed=42)
        c = simulate_dataset(8, 200, 0.5, 0.3, seed=43)
        self.assertEqual(a["aln"], b["aln"])
        self.assertNotEqual(a["aln"], c["aln"])

    def test_jc_expectation_two_taxa(self):
        rng = np.random.default_rng(4)
        ell = 0.2
        t = Node(None, None, [Node("a", ell), Node("b", ell)])
        aln = evolve(t, 200000, rng)
        names, D, _ = distance_matrix(aln, "p")
        expected = 0.75 * (1 - np.exp(-4 * (2 * ell) / 3))
        self.assertAlmostEqual(D[0, 1], expected, delta=0.005)
        names, DJ, _ = distance_matrix(aln, "jc")
        self.assertAlmostEqual(DJ[0, 1], 2 * ell, delta=0.01)       # khoảng cách JC ước lượng đúng tổng độ dài nhánh

    def test_jc_distances_converge_to_tree(self):
        d = simulate_dataset(10, 60000, 0.8, 0.25, seed=9)
        names, D, _ = distance_matrix(d["aln"], "jc")
        _, P = patristic_matrix(d["true_tree"], names)
        self.assertLess(np.abs(D - P).max(), 0.03)

    def test_alignment_shape(self):
        d = simulate_dataset(7, 123, 0.0, 0.2, seed=1)
        self.assertEqual({len(s) for s in d["aln"].values()}, {123})
        self.assertEqual(set("".join(d["aln"].values())) - set("ACGT"), set())
        self.assertEqual(sorted(d["names"]), sorted(d["aln"]))

    def test_zero_length_branch_keeps_sequence(self):
        rng = np.random.default_rng(5)
        t = Node(None, None, [Node("a", 0.0), Node("b", 0.0)])
        aln = evolve(t, 500, rng)
        self.assertEqual(aln["a"], aln["b"])


if __name__ == "__main__":
    unittest.main()
