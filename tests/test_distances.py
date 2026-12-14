import math
import unittest
import numpy as np
from treetools import p_distance, jc69_distance, distance_matrix, PhyloError


def code_of(fn):
    try:
        fn()
    except PhyloError as e:
        return e.code
    return None


class TestDistances(unittest.TestCase):
    def test_hand_example(self):
        p, m = p_distance("ACGT", "ACGA")
        self.assertEqual((p, m), (0.25, 4))
        self.assertAlmostEqual(jc69_distance(0.25), -0.75 * math.log(1 - 1 / 3), places=12)
        self.assertAlmostEqual(jc69_distance(0.25), 0.3041, places=4)

    def test_identical_and_zero(self):
        self.assertEqual(p_distance("ACGT", "ACGT")[0], 0.0)
        self.assertEqual(jc69_distance(0.0), 0.0)

    def test_gap_and_ambiguity_pairwise_deletion(self):
        p, m = p_distance("AC-TA", "ACGNA")     # chỉ so sánh 3 vị trí A,C và A cuối
        self.assertEqual(m, 3)
        self.assertEqual(p, 0.0)
        p, m = p_distance("ACGT", "TCGA")
        self.assertEqual((p, m), (0.5, 4))

    def test_errors(self):
        self.assertEqual(code_of(lambda: p_distance("ACG", "AC")), "UNEQUAL_LENGTH")
        self.assertEqual(code_of(lambda: p_distance("ACGZ", "ACGT")), "INVALID_SYMBOL")
        self.assertEqual(code_of(lambda: p_distance("acgt", "ACGT")), "INVALID_SYMBOL")     # chữ thường: không tự sửa
        self.assertEqual(code_of(lambda: p_distance("----", "ACGT")), "INSUFFICIENT_SITES")
        self.assertEqual(code_of(lambda: jc69_distance(0.75)), "SATURATED")
        self.assertEqual(code_of(lambda: jc69_distance(-0.1)), "INVALID_P")
        self.assertEqual(code_of(lambda: distance_matrix({})), "EMPTY_DATA")
        self.assertEqual(code_of(lambda: distance_matrix({"a": "AC", "b": "A"})), "UNEQUAL_LENGTH")
        self.assertEqual(code_of(lambda: distance_matrix({"a": "AC", "b": "AC"}, method="x")), "BAD_METHOD")

    def test_matrix_properties_and_saturation(self):
        aln = {"a": "ACGTACGT", "b": "ACGTACGA", "c": "TGCATGCA"}
        names, D, info = distance_matrix(aln, "p")
        np.testing.assert_allclose(D, D.T)
        self.assertEqual(np.diag(D).max(), 0)
        self.assertAlmostEqual(D[0, 1], 1 / 8)
        self.assertAlmostEqual(D[0, 2], 1.0)
        self.assertEqual(code_of(lambda: distance_matrix(aln, "jc")), "SATURATED")      # p(a,c) = 1 >= 0,75
        names, D2, info2 = distance_matrix(aln, "jc", on_saturated="cap", cap=5.0)
        self.assertEqual(info2["saturated_pairs"], 2)
        self.assertEqual(D2[0, 2], 5.0)
        self.assertAlmostEqual(D2[0, 1], jc69_distance(1 / 8))

    def test_jc_larger_than_p(self):
        for p in (0.01, 0.1, 0.3, 0.6):
            self.assertGreater(jc69_distance(p), p)

    def test_min_sites(self):
        self.assertEqual(code_of(lambda: distance_matrix({"a": "AC--", "b": "ACGT"}, "p", min_sites=3)), "INSUFFICIENT_SITES")


if __name__ == "__main__":
    unittest.main()
