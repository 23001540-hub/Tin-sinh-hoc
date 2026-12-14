import unittest
import numpy as np
from treetools import PhyloError
from treetools.msa import read_fasta, write_fasta, clean_sequences, nw_banded, center_star_msa, trim_alignment


def code_of(fn):
    try:
        fn()
    except PhyloError as e:
        return e.code
    return None


def mutate_with_indels(base, rng, sub=0.03, indel=0.01):
    out = []
    for c in base:
        r = rng.random()
        if r < indel / 2:
            continue                                       # xóa
        if r < indel:
            out.append(c); out.append("ACGT"[rng.integers(4)])   # chèn
            continue
        out.append("ACGT"[rng.integers(4)] if rng.random() < sub else c)
    return "".join(out)


class TestFasta(unittest.TestCase):
    def test_roundtrip(self):
        d = {"a": "ACGT" * 40, "b": "TTTT"}
        self.assertEqual(read_fasta(write_fasta(d)), d)

    def test_errors(self):
        self.assertEqual(code_of(lambda: read_fasta("")), "EMPTY_DATA")
        self.assertEqual(code_of(lambda: read_fasta("ACGT\n>a\nAC")), "FASTA_FORMAT")
        self.assertEqual(code_of(lambda: read_fasta(">a\nAC\n>a\nGG")), "DUP_NAME")
        self.assertEqual(code_of(lambda: read_fasta(">\nAC")), "FASTA_FORMAT")

    def test_header_uses_first_word(self):
        self.assertEqual(list(read_fasta(">NR_001.1 Escherichia coli 16S\nACGT")), ["NR_001.1"])


class TestClean(unittest.TestCase):
    def test_normalize_and_drop(self):
        seqs = {"a": "acgu" * 50, "short": "ACGT", "amb": "N" * 20 + "A" * 100}
        clean, dropped = clean_sequences(seqs, min_length=100)
        self.assertEqual(clean["a"], "ACGT" * 50)
        self.assertEqual({k for k, _ in dropped}, {"short", "amb"})

    def test_invalid_symbol_is_error(self):
        self.assertEqual(code_of(lambda: clean_sequences({"a": "ACGT*" * 50})), "INVALID_SYMBOL")


class TestAlign(unittest.TestCase):
    def test_pair_identity(self):
        a, b, s = nw_banded("ACGTACGT", "ACGTACGT")
        self.assertEqual((a, b, s), ("ACGTACGT", "ACGTACGT", 16))

    def test_pair_with_indel(self):
        a, b, _ = nw_banded("ACGTACGT", "ACGACGT")
        self.assertEqual(a.replace("-", ""), "ACGTACGT")
        self.assertEqual(b.replace("-", ""), "ACGACGT")
        self.assertEqual(len(a), len(b))

    def test_banded_equals_full_when_close(self):
        rng = np.random.default_rng(1)
        base = "".join("ACGT"[i] for i in rng.integers(0, 4, 300))
        other = mutate_with_indels(base, rng)
        full = nw_banded(base, other)
        band = nw_banded(base, other, band=40)
        self.assertEqual(full[2], band[2])

    def test_center_star_preserves_sequences(self):
        rng = np.random.default_rng(2)
        base = "".join("ACGT"[i] for i in rng.integers(0, 4, 400))
        seqs = {f"s{i}": mutate_with_indels(base, rng) for i in range(8)}
        aln = center_star_msa(seqs, band=60)
        self.assertEqual(len({len(v) for v in aln.values()}), 1)
        for k in seqs:
            self.assertEqual(aln[k].replace("-", ""), seqs[k])

    def test_center_star_identical(self):
        seqs = {"a": "ACGTACGTAC", "b": "ACGTACGTAC", "c": "ACGTACGTAC"}
        self.assertEqual(center_star_msa(seqs), seqs)

    def test_trim(self):
        aln = {"a": "AC-T", "b": "AC-T", "c": "ACGT", "d": "A--T"}
        trimmed, n = trim_alignment(aln, 0.5)
        self.assertEqual(n, 3)
        self.assertEqual(trimmed["a"], "ACT")

    def test_too_few(self):
        self.assertEqual(code_of(lambda: center_star_msa({"a": "ACGT"})), "TOO_FEW_TAXA")


if __name__ == "__main__":
    unittest.main()
