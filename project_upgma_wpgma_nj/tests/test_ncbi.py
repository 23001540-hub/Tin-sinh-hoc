import json
import unittest
from treetools import PhyloError
from treetools.ncbi import esearch, efetch_fasta, parse_fasta_record, fetch_16s


def fake_getter(url, timeout=30):
    if "esearch.fcgi" in url:
        if "Nonexistens" in url:
            return json.dumps({"esearchresult": {"idlist": []}})
        return json.dumps({"esearchresult": {"idlist": ["12345"]}})
    if "efetch.fcgi" in url:
        return ">NR_000001.1 Fake organism 16S ribosomal RNA\nACGTACGT\nACGT\n"
    raise AssertionError(url)


class TestNcbiOffline(unittest.TestCase):
    """Kiểm tra logic bằng phản hồi giả (không gọi mạng)."""

    def test_esearch_and_efetch(self):
        self.assertEqual(esearch("x", getter=fake_getter), ["12345"])
        acc, head, seq = parse_fasta_record(efetch_fasta("12345", getter=fake_getter))
        self.assertEqual((acc, seq), ("NR_000001.1", "ACGTACGTACGT"))

    def test_fetch_16s_with_missing(self):
        rows = fetch_16s(["Fake organism", "Nonexistens organism"], getter=fake_getter, delay=0)
        self.assertEqual(rows[0]["status"], "OK")
        self.assertEqual(rows[0]["accession"], "NR_000001.1")
        self.assertEqual(rows[1]["status"], "NOT_FOUND")

    def test_bad_responses(self):
        with self.assertRaises(PhyloError) as c:
            esearch("x", getter=lambda u, timeout=30: json.dumps({"oops": 1}))
        self.assertEqual(c.exception.code, "NCBI_RESPONSE")
        with self.assertRaises(PhyloError) as c:
            efetch_fasta("1", getter=lambda u, timeout=30: "<html>")
        self.assertEqual(c.exception.code, "NCBI_RESPONSE")


if __name__ == "__main__":
    unittest.main()
