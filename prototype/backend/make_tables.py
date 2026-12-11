# -*- coding: utf-8 -*-
"""make_tables.py -- 单一数据源：一次进程内算出报告需要的全部数字，写入 tables.json。

避免 eval_rag.py / eval_rewrite.py 各自统计导致的跨文件不一致。
"""
from __future__ import annotations

import json
import os
import statistics
import time

from orchestrator import Orchestrator
from rewrite import rewrite

HERE = os.path.dirname(os.path.abspath(__file__))


def hit_stats(orch, queries, mode, use_rewrite=False, top_k=3):
    t1 = t3 = 0
    times, fails, rows = [], [], []
    for q in queries:
        query = rewrite(q["query"])["rewritten"] if use_rewrite else q["query"]
        t0 = time.perf_counter()
        res = orch.search(query, mode=mode, top_k=top_k)
        times.append((time.perf_counter() - t0) * 1000)
        ids = [s["node_id"] for s in res["sources"]]
        h1 = bool(ids) and ids[0] == q["expect"]
        h3 = q["expect"] in ids
        t1 += h1
        t3 += h3
        if not h3:
            fails.append({"query": q["query"], "expect": q["expect"], "top3": ids})
        rows.append({"query": q["query"], "expect": q["expect"], "top3": ids,
                     "hit1": h1, "hit3": h3})
    return {"mode": mode, "n": len(queries), "top1": t1, "top3": t3,
            "avg_ms": round(statistics.mean(times), 2), "fails": fails, "rows": rows}


def main():
    queries = json.load(open(os.path.join(HERE, "queries.json"), encoding="utf-8"))
    orch = Orchestrator()
    out = {"n_all": len(queries), "n_core": 10, "chunks": len(orch.retriever.corpus)}

    modes = ["bm25", "vector", "graph", "hybrid", "no_graph", "no_vector"]
    out["all21"] = {m: hit_stats(orch, queries, m) for m in modes}
    out["core10"] = {m: hit_stats(orch, queries[:10], m) for m in modes}
    out["rewrite"] = {
        "before": hit_stats(orch, queries, "hybrid", use_rewrite=False),
        "after": hit_stats(orch, queries, "hybrid", use_rewrite=True),
    }

    with open(os.path.join(HERE, "tables.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"语料块 {out['chunks']}，查询 {out['n_all']}（核心 {out['n_core']}）\n")
    print(f"{'模式':<10}{'21条 Top-1':>12}{'21条 Top-3':>12}{'10条 Top-1':>12}{'10条 Top-3':>12}{'ms':>8}")
    for m in modes:
        a, c = out["all21"][m], out["core10"][m]
        print(f"{m:<10}{a['top1']:>8}/21{a['top3']:>8}/21{c['top1']:>8}/10{c['top3']:>8}/10{a['avg_ms']:>8}")
    b, af = out["rewrite"]["before"], out["rewrite"]["after"]
    print(f"\n改写前 hybrid：Top-1 {b['top1']}/21  Top-3 {b['top3']}/21")
    print(f"改写后 hybrid：Top-1 {af['top1']}/21  Top-3 {af['top3']}/21")
    fixed = [r for r0, r in zip(b["rows"], af["rows"]) if (not r0["hit3"]) and r["hit3"]]
    broken = [r for r0, r in zip(b["rows"], af["rows"]) if r0["hit3"] and (not r["hit3"])]
    print(f"修好 {len(fixed)} 条，弄坏 {len(broken)} 条")


if __name__ == "__main__":
    main()
