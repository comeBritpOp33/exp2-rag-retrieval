# -*- coding: utf-8 -*-
"""tune_fusion.py -- 加分题 D：RRF 权重与图谱扩展跳数的网格搜索。

输出 Top-1 / Top-3 与平均耗时，最佳配置写回 fusion_config.json。
"""
from __future__ import annotations

import itertools
import json
import os
import statistics
import time

from orchestrator import Orchestrator

HERE = os.path.dirname(os.path.abspath(__file__))
W_VEC = [0.4, 0.6, 0.8, 1.0]
W_GRAPH = [0.4, 0.6, 0.8, 1.0]
HOPS = [1, 2]


def score(orch, queries, w_vec, w_graph, hops):
    top1 = top3 = 0
    times = []
    for q in queries:
        t0 = time.perf_counter()
        bm = orch.retriever.bm25(q["query"], top_k=10)
        ve = orch.retriever.vector(q["query"], top_k=10)
        gr = orch.retriever.graph(q["query"], top_k=10, hops=hops)
        fused = orch.retriever.rrf([bm, ve, gr], weights=[1.0, w_vec, w_graph])
        times.append((time.perf_counter() - t0) * 1000)
        ids = [nid for nid, _ in fused[:3]]
        if ids and ids[0] == q["expect"]:
            top1 += 1
        if q["expect"] in ids:
            top3 += 1
    return top1, top3, round(statistics.mean(times), 2)


def main():
    queries = json.load(open(os.path.join(HERE, "queries.json"), encoding="utf-8"))
    orch = Orchestrator()
    n = len(queries)
    rows = []
    for wv, wg, hops in itertools.product(W_VEC, W_GRAPH, HOPS):
        t1, t3, ms = score(orch, queries, wv, wg, hops)
        rows.append({"w_vector": wv, "w_graph": wg, "hops": hops,
                     "top1": t1, "top3": t3, "avg_ms": ms})
    rows.sort(key=lambda r: (-r["top3"], -r["top1"], r["avg_ms"]))

    print(f"网格 {len(rows)} 组，查询 {n} 条；按 Top-3 → Top-1 → 耗时排序：\n")
    print(f"{'w_vec':>6} {'w_graph':>8} {'hops':>5} {'Top-1':>6} {'Top-3':>6} {'ms':>7}")
    for r in rows[:10]:
        print(f"{r['w_vector']:>6} {r['w_graph']:>8} {r['hops']:>5} "
              f"{r['top1']:>4}/{n} {r['top3']:>4}/{n} {r['avg_ms']:>7}")
    print("...")
    for r in rows[-3:]:
        print(f"{r['w_vector']:>6} {r['w_graph']:>8} {r['hops']:>5} "
              f"{r['top1']:>4}/{n} {r['top3']:>4}/{n} {r['avg_ms']:>7}")

    best = rows[0]
    json.dump({"best": best, "all": rows},
              open(os.path.join(HERE, "fusion_config.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"\n最佳：w_vector={best['w_vector']} w_graph={best['w_graph']} "
          f"hops={best['hops']} → Top-3 {best['top3']}/{n}")


if __name__ == "__main__":
    main()
