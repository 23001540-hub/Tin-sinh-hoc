import unittest
import numpy as np
from treetools import parse_newick, to_newick, leaf_names, validate_tree, splits, rf_distance, patristic_matrix, PhyloError


def code_of(fn):
    try:
        fn()
    except PhyloError as e:
        return e.code
    return None


class TestNewick(unittest.TestCase):
    def test_roundtrip(self):
        s = "((A:0.1,B:0.2):0.3,(C:0.25,(D:0.05,E:0.15):0.1):0.2);"
        t = parse_newick(s)
        self.assertEqual(to_newick(t, ndigits=2), "((A:0.10,B:0.20):0.30,(C:0.25,(D:0.05,E:0.15):0.10):0.20);")
        t2 = parse_newick(to_newick(t))
        self.assertEqual(sorted(leaf_names(t2)), list("ABCDE"))
        np.testing.assert_allclose(patristic_matrix(t)[1], patristic_matrix(t2)[1], atol=1e-6)

    def test_labels_and_no_lengths(self):
        t = parse_newick("((A,B)X,(C,D)Y)R;")
        self.assertEqual(t.name, "R")
        self.assertEqual(to_newick(t), "((A,B)X,(C,D)Y)R;")

    def test_errors(self):
        self.assertEqual(code_of(lambda: parse_newick("((A,B),(C,D))")), "NEWICK_SYNTAX")
        self.assertEqual(code_of(lambda: parse_newick("((A,B),(C,D;")), "NEWICK_SYNTAX")
        self.assertEqual(code_of(lambda: parse_newick("((A:x,B),C);")), "NEWICK_SYNTAX")
        self.assertEqual(code_of(lambda: parse_newick("((A,B),());")), "NEWICK_SYNTAX")
        self.assertEqual(code_of(lambda: validate_tree(parse_newick("((A,A),B);"))), "DUP_LEAF")
        self.assertEqual(code_of(lambda: validate_tree(parse_newick("((A,B),C);"), taxa=["A", "B", "C", "D"])), "EXTRA_TAXON")
        self.assertEqual(code_of(lambda: validate_tree(parse_newick("((A,B),Z);"), taxa=["A", "B", "C"])), "MISSING_TAXON")
        self.assertEqual(code_of(lambda: validate_tree(parse_newick("((A,B,C),D);"), max_children=2)), "NOT_BINARY")

    def test_splits_and_rf_known_values(self):
        a = parse_newick("(A,B,(C,(D,E)));")          # chỉ cần topology
        b = parse_newick("((A,B),(C,(D,E)));")        # cây có gốc nhị phân, cùng topology không gốc
        self.assertEqual(rf_distance(a, b)[0], 0)
        c = parse_newick("(((A,C),B),(D,E));")
        rf, nrf = rf_distance(b, c)
        self.assertEqual(rf, 2)
        self.assertAlmostEqual(nrf, 2 / (2 * (5 - 3)))
        d = parse_newick("(((A,D),(B,E)),C);")
        self.assertEqual(rf_distance(b, d)[0], 4)     # hai cây 5 lá khác hoàn toàn: RF tối đa 2(n-3) = 4
        self.assertAlmostEqual(rf_distance(b, d)[1], 1.0)

    def test_rf_properties(self):
        t = [parse_newick(s) for s in ["((A,B),(C,(D,E)));", "(((A,B),C),(D,E));", "((A,C),(B,(D,E)));"]]
        for x in t:
            self.assertEqual(rf_distance(x, x)[0], 0)
            for y in t:
                self.assertEqual(rf_distance(x, y)[0], rf_distance(y, x)[0])

    def test_rf_leafset_mismatch(self):
        self.assertEqual(code_of(lambda: rf_distance(parse_newick("((A,B),(C,D));"), parse_newick("((A,B),(C,E));"))), "LEAFSET_MISMATCH")

    def test_rf_small_n(self):
        self.assertEqual(rf_distance(parse_newick("((A,B),C);"), parse_newick("((A,C),B);"))[1], 0.0)   # n=3: không có phân hoạch không tầm thường

    def test_patristic(self):
        t = parse_newick("((A:1,B:2):3,(C:4,D:5):6);")
        names, M = patristic_matrix(t, ["A", "B", "C", "D"])
        self.assertAlmostEqual(M[0, 1], 3.0)
        self.assertAlmostEqual(M[0, 2], 1 + 3 + 6 + 4)
        self.assertAlmostEqual(M[2, 3], 9.0)
        np.testing.assert_allclose(M, M.T)


if __name__ == "__main__":
    unittest.main()
