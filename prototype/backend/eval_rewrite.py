# -*- coding: utf-8 -*-
"""eval_rewrite.py -- 加分题 A/B：对比「改写前 vs 改写后」，并输出 CSV。"""
from __future__ import annotations

import csv
import json
import os
import statistics
import time

from orchestrator import Orchestrator
from rewrite import rewrite

HERE = os.path.dirname(os.path.abspath(__file__))


def run(orch, queries, use_rewrite: bool):
    top1 = top3 = 0
    times, rows = [], []
    for q in queries:
        base = q["query"]
        rw = rewrite(base) if use_rewrite else {"rewritten": base, "expanded": False}
        t0 = time.perf_counter()
        res = orch.search(rw["rewritten"], mode="hybrid", top_k=3)
        times.append((time.perf_counter() - t0) * 1000)
        ids = [s["node_id"] for s in res["sources"]]
        hit1 = bool(ids) and ids[0] == q["expect"]
        hit3 = q["expect"] in ids[:3]
        top1 += hit1
        top3 += hit3
        rows.append({"query": base, "rewritten": rw["rewritten"], "expect": q["expect"],
                     "top3": "|".join(ids), "hit1": hit1, "hit3": hit3,
                     "expanded": rw["expanded"], "ms": round(times[-1], 2)})
    return {"top1": top1, "top3": top3, "avg_ms": round(statistics.mean(times), 2),
            "rows": rows}


def main():
    queries = json.load(open(os.path.join(HERE, "queries.json"), encoding="utf-8"))
    orch = Orchestrator()
    n = len(queries)

    before = run(orch, queries, use_rewrite=False)
    after = run(orch, queries, use_rewrite=True)

    print(f"查询 {n} 条（mode=hybrid）\n")
    print(f"{'配置':<12}{'Top-1':>8}{'Top-3':>8}{'平均耗时':>10}")
    print(f"{'改写前':<12}{before['top1']:>6}/{n}{before['top3']:>6}/{n}{before['avg_ms']:>8} ms")
    print(f"{'改写后':<12}{after['top1']:>6}/{n}{after['top3']:>6}/{n}{after['avg_ms']:>8} ms")

    print("\n逐条变化（只列出发生变化的）:")
    fixed = broken = 0
    for b, a in zip(before["rows"], after["rows"]):
        if b["hit3"] != a["hit3"]:
            mark = "命中 → 未命中" if b["hit3"] else "未命中 → 命中"
            print(f"  [{mark}] {b['query']}")
            print(f"      expect={b['expect']}")
            print(f"      改前 top3={b['top3']}")
            print(f"      改后 top3={a['top3']}")
            fixed += (not b["hit3"]) and a["hit3"]
            broken += b["hit3"] and (not a["hit3"])
    print(f"\n净收益：修好 {fixed} 条，弄坏 {broken} 条")

    out = os.path.join(HERE, "eval_rewrite.csv")
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["阶段", "query", "rewritten", "expect", "top3", "hit1", "hit3", "expanded", "ms"])
        for tag, res in (("before", before), ("after", after)):
            for r in res["rows"]:
                w.writerow([tag, r["query"], r["rewritten"], r["expect"],
                            r["top3"], r["hit1"], r["hit3"], r["expanded"], r["ms"]])
    print(f"CSV 已写出：{out}")


if __name__ == "__main__":
    main()
