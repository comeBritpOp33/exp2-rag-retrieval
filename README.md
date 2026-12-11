# 实验二　RAG 智能体：混合检索与消融

三路召回（BM25 / 哈希 TF-IDF 向量 / GraphRAG）+ RRF 融合，五个智能体串成六步闭环。

## 目录

```
prototype/backend/
  retriever.py     # 分词、BM25、向量、图谱扩展、RRF、六种检索模式
  agents.py        # Planner / Tutor / Tester / Analyst / Curator + 六步闭环
  rewrite.py       # 加分题 A：口语 → 术语的查询改写规则
  build_kg.py      # 生成 5 门课程的知识图谱 JSON
  orchestrator.py  # 启动时加载图谱、自动切分语料、暴露 RAG 方法
  main.py          # /api/rag/stats、/api/search、/api/kg、/api/path、/api/agent/loop、/api/rewrite
  eval_rag.py      # 加分题 B：21 条 × 6 配置一键评测 → CSV
  eval_rewrite.py  # 加分题 A：改写前后对照 → CSV
  tune_fusion.py   # 加分题 D：RRF 权重与跳数网格搜索
  queries.json     # 21 条评测集（query / expect / subject）
  data/kg_*.json   # math / code / linalg / calculus / mycourse 五门课程
prototype/frontend-react/src/components/SearchPanel.jsx   # 加分题 C：检索可视化面板
```

## 运行

```bash
cd prototype/backend
pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8000
# 打开 http://127.0.0.1:8000/app/ → 顶栏「检索实验」
```

## 评测结果（21 条查询）

| 模式 | Top-1 | Top-3 | 平均耗时 |
|---|---|---|---|
| bm25 | 14/21 | 17/21 | 13.33 ms |
| vector | 12/21 | 17/21 | 13.46 ms |
| graph | 14/21 | 17/21 | 13.36 ms |
| hybrid | 14/21 | 17/21 | 15.89 ms |
| no_graph（消融） | 14/21 | 16/21 | 16.31 ms |
| no_vector（消融） | 14/21 | 17/21 | 16.16 ms |

改写后 hybrid：Top-1 18/21、Top-3 21/21（修好 4 条，弄坏 0 条）。
