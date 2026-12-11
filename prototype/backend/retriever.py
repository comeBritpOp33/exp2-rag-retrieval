"""retriever.py -- 三路召回与 RRF 融合。

BM25：中文二元词组（bigram）+ 标题命中加权
向量：2048 维哈希 TF-IDF + 余弦相似度（零依赖，可换 bge-m3）
GraphRAG：命中种子知识点后按 requires / 后继做 1 跳扩展
融合：RRF（倒数排名融合），避免不同分数量纲不可比
"""
from __future__ import annotations

import math
import re
import zlib
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

VECTOR_DIM = 2048
# 融合权重（由 tune_fusion.py 网格搜索得到：BM25 : 向量 : 图 = 1.0 : 0.4 : 1.0）
W_BM25, W_VECTOR, W_GRAPH = 1.0, 0.4, 1.0
BM25_K1 = 1.5
BM25_B = 0.75
RRF_K = 60


# ---------------------------------------------------------------- 分词
def tokenize(text: str) -> List[str]:
    """中文取相邻二字组，英文数字按词切；标点全部丢弃。"""
    text = (text or "").lower()
    tokens: List[str] = []
    for seg in re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]+", text):
        if re.match(r"[a-z0-9_]+$", seg):
            tokens.append(seg)
            continue
        chars = list(seg)
        if len(chars) == 1:
            tokens.append(seg)
        else:
            tokens.extend(chars[i] + chars[i + 1] for i in range(len(chars) - 1))
    return tokens


def bucket(tok: str) -> int:
    """用 crc32 而不是内置 hash()：后者按进程随机加盐，会让评测不可复现。"""
    return zlib.crc32(tok.encode("utf-8")) % VECTOR_DIM


def hash_vec(tokens: List[str], weights: Optional[Dict[str, float]] = None) -> List[float]:
    """把 token 哈希到固定维度，得到稀疏向量的稠密表示。"""
    vec = [0.0] * VECTOR_DIM
    for tok in tokens:
        vec[bucket(tok)] += (weights or {}).get(tok, 1.0)
    return vec


def cosine(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


# ---------------------------------------------------------------- 语料
def build_corpus(graphs: Dict[str, dict]) -> List[dict]:
    """把一个知识点的名称、摘要、易错点、题干拼成一个块。"""
    chunks = []
    for subject, kg in graphs.items():
        for n in kg["nodes"]:
            text = " ".join([
                n["name"], n["summary"], n["pitfall"],
                " ".join(it["q"] for it in n.get("items", [])),
            ])
            chunks.append({
                "node_id": n["id"],
                "name": n["name"],
                "subject": subject,
                "chapter": kg.get("chapter", ""),
                "text": text,
                "summary": n["summary"],
                "requires": n.get("requires", []),
            })
    return chunks


class Retriever:
    def __init__(self, corpus: List[dict], graphs: Dict[str, dict]):
        self.corpus = corpus
        self.graphs = graphs
        self.docs_tokens = [tokenize(c["text"]) for c in corpus]
        self.df = Counter()
        for toks in self.docs_tokens:
            self.df.update(set(toks))
        n = len(corpus)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in self.df.items()}
        self.avg_len = sum(len(t) for t in self.docs_tokens) / max(n, 1)

        # 向量侧：TF-IDF 加权后哈希到 2048 维
        self.doc_vecs = []
        for toks in self.docs_tokens:
            tf = Counter(toks)
            weights = {t: tf[t] * self.idf.get(t, 1.0) for t in tf}
            self.doc_vecs.append(hash_vec(toks, weights))

        # 图：node_id -> 后继
        self.successors = defaultdict(list)
        for c in corpus:
            for pre in c["requires"]:
                self.successors[pre].append(c["node_id"])

    # ------------------------------------------------------------ BM25
    def bm25(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        q_tokens = tokenize(query)
        scores = []
        for i, toks in enumerate(self.docs_tokens):
            tf = Counter(toks)
            dl = len(toks)
            s = 0.0
            for t in q_tokens:
                if t not in tf:
                    continue
                idf = self.idf.get(t, 0.0)
                f = tf[t]
                s += idf * f * (BM25_K1 + 1) / (
                    f + BM25_K1 * (1 - BM25_B + BM25_B * dl / self.avg_len))
            # 标题命中加权：查询词出现在知识点名称里，额外加一次
            if any(t in self.corpus[i]["name"].lower() for t in set(q_tokens)):
                s *= 1.25
            if s > 0:
                scores.append((self.corpus[i]["node_id"], s))
        scores.sort(key=lambda x: (-x[1], x[0]))
        return scores[:top_k]

    # ------------------------------------------------------------ 向量
    def vector(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        q_tokens = tokenize(query)
        tf = Counter(q_tokens)
        weights = {t: tf[t] * self.idf.get(t, 1.0) for t in tf}
        q_vec = hash_vec(q_tokens, weights)
        scores = []
        for i, dv in enumerate(self.doc_vecs):
            s = cosine(q_vec, dv)
            if s > 0:
                scores.append((self.corpus[i]["node_id"], s))
        scores.sort(key=lambda x: (-x[1], x[0]))
        return scores[:top_k]

    # ------------------------------------------------------------ 图
    def graph(self, query: str, top_k: int = 10, hops: int = 1) -> List[Tuple[str, float]]:
        """先用 BM25 找种子，再按 requires 反向、后继正向做扩展。"""
        seeds = self.bm25(query, top_k=3)
        if not seeds:
            return []
        by_id = {c["node_id"]: c for c in self.corpus}
        out: Dict[str, float] = {}
        for rank, (nid, _score) in enumerate(seeds):
            base = 1.0 / (rank + 1)
            out[nid] = max(out.get(nid, 0.0), base)
            frontier = [nid]
            for depth in range(hops):
                nxt = []
                for cur in frontier:
                    for pre in by_id[cur]["requires"]:
                        if pre not in nxt:
                            nxt.append(pre)
                    for suc in self.successors.get(cur, []):
                        if suc not in nxt:
                            nxt.append(suc)
                for cand in nxt:
                    out[cand] = max(out.get(cand, 0.0), base / (2 ** (depth + 1)))
                frontier = nxt
        ranked = sorted(out.items(), key=lambda x: (-x[1], x[0]))
        return ranked[:top_k]

    # ------------------------------------------------------------ RRF
    @staticmethod
    def rrf(lists: List[List[Tuple[str, float]]], k: int = RRF_K,
            weights: Optional[List[float]] = None) -> List[Tuple[str, float]]:
        weights = weights or [1.0] * len(lists)
        agg: Dict[str, float] = defaultdict(float)
        for w, lst in zip(weights, lists):
            for rank, (nid, _s) in enumerate(lst, start=1):
                agg[nid] += w / (k + rank)
        return sorted(agg.items(), key=lambda x: (-x[1], x[0]))

    # ------------------------------------------------------------ 四模式
    def search(self, query: str, mode: str = "hybrid", top_k: int = 3,
               graph_hops: int = 1, weights: Optional[List[float]] = None,
               subject: Optional[str] = None) -> dict:
        bm = self.bm25(query, top_k=max(top_k, 10))
        ve = self.vector(query, top_k=max(top_k, 10))
        gr = self.graph(query, top_k=max(top_k, 10), hops=graph_hops)

        if mode == "bm25":
            fused, used = bm, ["bm25"]
        elif mode == "vector":
            fused, used = ve, ["vector"]
        elif mode == "graph":
            fused, used = gr, ["graph"]
        elif mode == "no_graph":
            fused = self.rrf([bm, ve], weights=[W_BM25, W_VECTOR])
            used = ["bm25", "vector"]
        elif mode == "no_vector":
            fused = self.rrf([bm, gr], weights=[W_BM25, W_GRAPH])
            used = ["bm25", "graph"]
        else:
            fused = self.rrf([bm, ve, gr],
                             weights=weights or [W_BM25, W_VECTOR, W_GRAPH])
            used = ["bm25", "vector", "graph"]

        by_id = {c["node_id"]: c for c in self.corpus}
        if subject and subject != "all":
            fused = [(n, s) for n, s in fused if by_id[n]["subject"] == subject]
        sources = []
        for nid, score in fused[:top_k]:
            c = by_id[nid]
            sources.append({
                "node_id": nid,
                "name": c["name"],
                "subject": c["subject"],
                "chapter": c["chapter"],
                "snippet": c["summary"][:80],
                "score": round(score, 6),
            })
        signals = {
            "bm25": [{"node_id": n, "score": round(s, 4)} for n, s in bm[:5]],
            "vector": [{"node_id": n, "score": round(s, 4)} for n, s in ve[:5]],
            "graph": [{"node_id": n, "score": round(s, 4)} for n, s in gr[:5]],
        }
        return {"query": query, "mode": mode, "used": used,
                "sources": sources, "signals": signals}
