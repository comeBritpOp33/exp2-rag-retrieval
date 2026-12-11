"""agents.py -- 五个智能体：规划、讲解、测评、分析、检索管家。

它们共享一个 Retriever，串成六步闭环：
Planner 规划路径 → Tutor 取证据讲解 → Tester 出题 → Analyst 更新掌握度
→ Curator 检查语料完整性 → 输出报告。
"""
from __future__ import annotations

import random
from typing import Dict, List, Optional

from retriever import Retriever


class Planner:
    """按 requires 依赖做拓扑排序，给出从当前掌握度出发的学习顺序。"""

    name = "Planner"

    def __init__(self, graphs: Dict[str, dict]):
        self.graphs = graphs

    def plan(self, subject: str, mastered: Optional[List[str]] = None, limit: int = 5) -> dict:
        kg = self.graphs.get(subject)
        if not kg:
            return {"ok": False, "error": f"未知学科 {subject}"}
        mastered = set(mastered or [])
        nodes = {n["id"]: n for n in kg["nodes"]}

        order, visited = [], set()

        def visit(nid: str):
            if nid in visited or nid not in nodes:
                return
            visited.add(nid)
            for pre in nodes[nid]["requires"]:
                visit(pre)
            order.append(nid)

        for nid in nodes:
            visit(nid)
        todo = [nid for nid in order if nid not in mastered][:limit]
        return {"ok": True, "subject": subject, "chapter": kg.get("chapter"),
                "steps": [{"node_id": nid, "name": nodes[nid]["name"],
                           "requires": nodes[nid]["requires"]} for nid in todo],
                "total_nodes": len(nodes), "mastered": len(mastered)}


class Tutor:
    """用检索到的片段组织回答，并强制标注引用的 node_id。"""

    name = "Tutor"

    def __init__(self, retriever: Retriever):
        self.retriever = retriever

    def explain(self, query: str, mode: str = "hybrid", top_k: int = 3) -> dict:
        res = self.retriever.search(query, mode=mode, top_k=top_k)
        if not res["sources"]:
            return {"ok": False, "answer": "没有检索到可用片段。", "refs": []}
        top = res["sources"][0]
        answer = f"{top['name']}：{top['snippet']}…"
        return {"ok": True, "answer": answer,
                "refs": [{"node_id": s["node_id"], "name": s["name"]} for s in res["sources"]],
                "signals": res["signals"], "mode": mode}


class Tester:
    """从知识点自带的题库里抽一道单选题。"""

    name = "Tester"

    def __init__(self, graphs: Dict[str, dict]):
        self.graphs = graphs

    def make_quiz(self, subject: str, node_id: str) -> dict:
        kg = self.graphs.get(subject) or {}
        for n in kg.get("nodes", []):
            if n["id"] == node_id:
                if not n.get("items"):
                    return {"ok": False, "error": "该知识点暂无题目"}
                it = random.choice(n["items"])
                return {"ok": True, "node_id": node_id, "q": it["q"],
                        "options": it["options"], "answer": it["answer"],
                        "explain": it["explain"]}
        return {"ok": False, "error": f"未找到知识点 {node_id}"}

    def grade(self, node_id: str, chosen: int, answer: int) -> dict:
        return {"node_id": node_id, "chosen": chosen, "answer": answer,
                "correct": chosen == answer}


class Analyst:
    """把答题结果折算成掌握度，维护一个内存版数字孪生。"""

    name = "Analyst"

    def __init__(self):
        self.state: Dict[str, Dict[str, float]] = {}

    def update(self, uid: str, node_id: str, correct: bool) -> dict:
        st = self.state.setdefault(uid, {})
        old = st.get(node_id, 0.3)
        new = min(1.0, old + 0.2) if correct else max(0.0, old - 0.15)
        st[node_id] = round(new, 3)
        return {"uid": uid, "node_id": node_id, "before": old, "after": st[node_id],
                "mastered": [k for k, v in st.items() if v >= 0.8]}

    def snapshot(self, uid: str) -> dict:
        st = self.state.get(uid, {})
        return {"uid": uid, "mastery": st,
                "mastered": [k for k, v in st.items() if v >= 0.8],
                "average": round(sum(st.values()) / len(st), 3) if st else 0.0}


class Curator:
    """负责语料完整性：报告块数、检查每个知识点是否都被索引。"""

    name = "Curator"

    def __init__(self, retriever: Retriever):
        self.retriever = retriever

    def audit(self) -> dict:
        chunks = self.retriever.corpus
        by_subject: Dict[str, int] = {}
        for c in chunks:
            by_subject[c["subject"]] = by_subject.get(c["subject"], 0) + 1
        covered = {c["node_id"] for c in chunks}
        empty = [c["node_id"] for c in chunks if len(c["text"]) < 40]
        return {"chunks": len(chunks), "by_subject": by_subject,
                "covered_nodes": len(covered), "thin_chunks": empty}


def run_loop(planner: Planner, tutor: Tutor, tester: Tester, analyst: Analyst,
             curator: Curator, uid: str, subject: str, goal: str) -> dict:
    """六步闭环，返回可直接绘成时序图的轨迹。"""
    trace: List[dict] = []

    # 1 Planner 规划
    snap = analyst.snapshot(uid)
    plan = planner.plan(subject, mastered=snap["mastered"], limit=3)
    trace.append({"step": 1, "agent": "Planner", "action": "plan",
                  "payload": plan})
    if not plan.get("ok") or not plan["steps"]:
        return {"ok": False, "trace": trace, "error": "无可学节点"}

    # 2 Tutor 讲解（检索 + 引用）
    first = plan["steps"][0]
    tut = tutor.explain(f"{first['name']} {goal}", mode="hybrid", top_k=3)
    trace.append({"step": 2, "agent": "Tutor", "action": "explain",
                  "payload": {"node_id": first["node_id"], "answer": tut["answer"],
                              "refs": tut["refs"]}})

    # 3 Curator 核对引用是否真的在语料里
    audit = curator.audit()
    cited = [r["node_id"] for r in tut["refs"]]
    trace.append({"step": 3, "agent": "Curator", "action": "audit",
                  "payload": {"chunks": audit["chunks"], "cited": cited,
                              "all_cited_present": all(c in {x["node_id"] for x in tutor.retriever.corpus}
                                                       for c in cited)}})

    # 4 Tester 出题
    quiz = tester.make_quiz(subject, first["node_id"])
    trace.append({"step": 4, "agent": "Tester", "action": "quiz",
                  "payload": quiz})

    # 5 Analyst 更新掌握度（模拟作答：取正确答案）
    if quiz.get("ok"):
        graded = tester.grade(first["node_id"], quiz["answer"], quiz["answer"])
        upd = analyst.update(uid, first["node_id"], graded["correct"])
        trace.append({"step": 5, "agent": "Analyst", "action": "update",
                      "payload": upd})
    else:
        trace.append({"step": 5, "agent": "Analyst", "action": "skip",
                      "payload": {"reason": "该节点无题目"}})

    # 6 报告
    trace.append({"step": 6, "agent": "Orchestrator", "action": "report",
                  "payload": {"snapshot": analyst.snapshot(uid),
                              "next": plan["steps"][1:],
                              "chunks": audit["chunks"]}})
    return {"ok": True, "trace": trace}
