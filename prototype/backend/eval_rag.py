# -*- coding: utf-8 -*-
"""eval_rag.py -- 一键评测：18 条查询 × 6 种配置，输出命中率、耗时与 CSV。

用法:
    python eval_rag.py            # 默认读 queries.json，跑全部配置
    python eval_rag.py --limit 10 # 只跑前 10 条（与报告表 2-1 口径一致）
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import time

from orchestrator import Orchestrator

MODES = ["bm25", "vector", "graph", "hybrid", "no_graph", "no_vector"]


def run(orchestrator, queries, mode, top_k=3):
    top1 = top3 = 0
    times, rows = [], []
    for q in queries:
        t0 = time.perf_counter()
        res = orchestrator.search(q["query"], mode=mode, top_k=top_k)
        times.append((time.perf_counter() - t0) * 1000)
        ids = [s["node_id"] for s in res["sources"]]
        hit1 = bool(ids) and ids[0] == q["expect"]
        hit3 = q["expect"] in ids[:3]
        top1 += hit1
        top3 += hit3
        rows.append({"query": q["query"], "expect": q["expect"],
                     "top3": ids[:3], "hit1": hit1, "hit3": hit3,
                     "ms": round(times[-1], 2)})
    return {"mode": mode, "top1": top1, "top3": top3,
            "avg_ms": round(statistics.mean(times), 2), "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="eval_result.csv")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "queries.json"), encoding="utf-8") as f:
        queries = json.load(f)
    total = len(queries)
    if args.limit:
        queries = queries[:args.limit]

    orch = Orchestrator()
    print(f"语料块数 {len(orch.retriever.corpus)}，查询 {len(queries)} 条\n")

    summary = []
    for mode in MODES:
        r = run(orch, queries, mode)
        summary.append(r)
        n = len(queries)
        print(f"{mode:9s} Top-1 {r['top1']:2d}/{n}   Top-3 {r['top3']:2d}/{n}   "
              f"平均 {r['avg_ms']:7.2f} ms")

    out = os.path.join(here, args.out)
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["mode", "query", "expect", "top3", "hit1", "hit3", "ms"])
        for r in summary:
            for row in r["rows"]:
                w.writerow([r["mode"], row["query"], row["expect"],
                            "|".join(row["top3"]), row["hit1"], row["hit3"], row["ms"]])
    print(f"\nCSV 已写出：{out}")

    # 消融：相对 hybrid 的变化
    by_mode = {r["mode"]: r for r in summary}
    base = by_mode["hybrid"]["top3"]
    print("\n消融（Top-3）:")
    for m in ("hybrid", "no_graph", "no_vector"):
        r = by_mode[m]
        diff = r["top3"] - base
        print(f"  {m:9s} {r['top3']:2d}/{len(queries)}   相对 hybrid {diff:+d}")

    json.dump([{k: v for k, v in r.items() if k != "rows"} for r in summary],
              open(os.path.join(here, "eval_summary.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
