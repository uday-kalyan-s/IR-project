"""Print one markdown table: dev and test MRR for every system."""
import json
import re
from pathlib import Path

SYSTEMS = ["bm25", "dense_zs", "hybrid_zs", "dense_ft", "hybrid_ft", "hybrid_ft_rerank", "hybrid_ft_rerank_v2"]


def read_text(path):
    raw = path.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):          # PowerShell may save UTF-16
        return raw.decode("utf-16")
    return raw.decode("utf-8", errors="ignore")


def read_dev(system):
    p = Path("results") / f"dev_{system}.json"
    if not p.exists():
        return None, None, "-"
    m = json.loads(p.read_text(encoding="utf-8"))["metrics"]
    rec = [k for k in m if k.startswith("Recall@") and k != "Recall@5"]
    return m["MRR@1"], m["MRR@5"], f"{m[rec[0]]:.4f}" if rec else "-"


def read_test(system):
    p = Path("results") / f"test_{system}.txt"
    if not p.exists():
        return None, None
    vals = dict(re.findall(r"(MRR@\d+):\s*([\d.]+)", read_text(p)))
    return float(vals["MRR@1"]), float(vals["MRR@5"]) if vals else (None, None)


def fmt(x):
    return "-" if x is None else f"{x:.4f}"


def main():
    print("| System | Dev MRR@1 | Dev MRR@5 | Dev Recall@100 | Test MRR@1 | Test MRR@5 |")
    print("|---|---:|---:|---:|---:|---:|")
    for s in SYSTEMS:
        d1, d5, rec = read_dev(s)
        t1, t5 = read_test(s)
        print(f"| `{s}` | {fmt(d1)} | {fmt(d5)} | {rec} | {fmt(t1)} | {fmt(t5)} |")


if __name__ == "__main__":
    main()