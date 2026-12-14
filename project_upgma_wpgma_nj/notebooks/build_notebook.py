import base64, io, contextlib, json, os, re, sys, traceback
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.chdir(HERE)
os.environ["RESULTS_DIR"] = "/tmp/nb_results"        # không ghi đè kết quả chính thức
sys.path.insert(0, ROOT)
exec(open(os.path.join(HERE, "nb_cells.py")).read())
ns = {"__name__": "__main__"}
cells, n_exec = [], 0
def lines(t):
    ls = t.split("\n"); return [l + "\n" for l in ls[:-1]] + [ls[-1]]
for kind, text in CELLS:
    if kind == "md":
        cells.append({"cell_type": "markdown", "metadata": {}, "source": lines(text)}); continue
    n_exec += 1
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(text, f"<ô {n_exec}>", "exec"), ns)
    except Exception:
        print("LỖI ở ô", n_exec); print(text[:300]); traceback.print_exc(); sys.exit(1)
    out = buf.getvalue()
    outputs = []
    if kind == "code":
        txt = []
        for ln in out.split("\n"):
            m = re.match(r"\[hình\] (.+)$", ln)
            if m:
                if txt:
                    outputs.append({"output_type": "stream", "name": "stdout", "text": lines("\n".join(txt) + "\n")}); txt = []
                b = base64.b64encode(open(m.group(1), "rb").read()).decode()
                outputs.append({"output_type": "display_data", "data": {"image/png": b, "text/plain": ["<Figure>"]}, "metadata": {}})
            else:
                txt.append(ln)
        rest = "\n".join(txt).rstrip("\n")
        if rest:
            outputs.append({"output_type": "stream", "name": "stdout", "text": lines(rest + "\n")})
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": n_exec if kind == "code" else None, "outputs": outputs, "source": lines(text)})
    print(f"--- ô {n_exec} ({kind}) ---"); print(out[:1500])
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
json.dump(nb, open(os.path.join(HERE, "Project_UPGMA_WPGMA_NJ.ipynb"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("OK:", len(cells), "ô")
