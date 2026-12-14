"""Lấy trình tự từ NCBI qua E-utilities (urllib, không cần Biopython). CẦN MẠNG; chạy trên Colab/máy có Internet."""
import json
import time
import urllib.parse
import urllib.request
from datetime import date
from .errors import PhyloError

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"


def _http_get(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": "MAT3390-treetools/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8")


def esearch(term, db="nuccore", retmax=3, getter=_http_get):
    url = EUTILS + "esearch.fcgi?" + urllib.parse.urlencode({"db": db, "term": term, "retmax": retmax, "retmode": "json"})
    data = json.loads(getter(url))
    try:
        return data["esearchresult"]["idlist"]
    except (KeyError, TypeError):
        raise PhyloError("NCBI_RESPONSE", "phản hồi esearch không đúng định dạng")


def efetch_fasta(uid, db="nuccore", getter=_http_get):
    url = EUTILS + "efetch.fcgi?" + urllib.parse.urlencode({"db": db, "id": uid, "rettype": "fasta", "retmode": "text"})
    text = getter(url)
    if not text.startswith(">"):
        raise PhyloError("NCBI_RESPONSE", "phản hồi efetch không phải FASTA")
    return text


def parse_fasta_record(text):
    head, *body = text.strip().splitlines()
    acc = head[1:].split()[0]
    return acc, head[1:], "".join(body)


def fetch_16s(organisms, getter=_http_get, delay=0.4, retmax=1):
    """Với mỗi tên loài: tìm bản ghi RefSeq 16S rRNA, tải FASTA. Trả danh sách bản ghi kèm siêu dữ liệu để tái lập (ngày truy xuất, truy vấn)."""
    rows = []
    for org in organisms:
        term = f'"{org}"[Organism] AND "16S ribosomal RNA"[Title] AND refseq[filter]'
        ids = esearch(term, retmax=retmax, getter=getter)
        time.sleep(delay)
        if not ids:
            rows.append({"organism": org, "query": term, "status": "NOT_FOUND"})
            continue
        acc, title, seq = parse_fasta_record(efetch_fasta(ids[0], getter=getter))
        time.sleep(delay)
        rows.append({"organism": org, "query": term, "uid": ids[0], "accession": acc, "title": title, "length": len(seq),
                     "retrieved": date.today().isoformat(), "sequence": seq, "status": "OK"})
    return rows
