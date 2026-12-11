import React, { useEffect, useState } from "react";
import { api } from "../api.js";

const MODES = [
  ["hybrid", "hybrid（三路 + RRF）"],
  ["bm25", "bm25（词面）"],
  ["vector", "vector（哈希 TF-IDF）"],
  ["graph", "graph（图谱扩展）"],
  ["no_graph", "no_graph（BM25 + 向量）"],
  ["no_vector", "no_vector（BM25 + 图谱）"],
];

/**
 * SearchPanel —— RAG 检索实验面板
 * 学科下拉（含新登记课程）、六种模式、查询改写开关、
 * sources 列表 + 三路 signal 名次 + RRF 融合示意。
 */
export default function SearchPanel({ open, onClose }) {
  const [stats, setStats] = useState(null);
  const [subject, setSubject] = useState("all");
  const [mode, setMode] = useState("hybrid");
  const [query, setQuery] = useState("延迟加载有什么好处");
  const [useRewrite, setUseRewrite] = useState(false);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!open) return;
    api("/api/rag/stats").then(setStats).catch((e) => setError(e.message));
  }, [open]);

  if (!open) return null;

  async function search() {
    const q = query.trim();
    if (!q) return;
    setLoading(true);
    setError("");
    try {
      let rw = null;
      let sent = q;
      if (useRewrite) {
        rw = await api("/api/rewrite", "POST", { query: q });
        sent = rw.rewritten;
      }
      const data = await api("/api/search", "POST",
        { query: sent, mode, top_k: 3, subject });
      data.rewritten = rw;
      data.sentQuery = sent;
      setResult(data);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }

  const subjects = stats
    ? Object.entries(stats.subjects).map(([k, v]) => [k, `${v}（${stats.nodes[k]} 节点）`])
    : [];

  return (
    <div className="fc-mask" onClick={onClose}>
      <div className="sp-panel" onClick={(e) => e.stopPropagation()}>
        <header className="fc-head">
          <div>
            <strong>RAG 检索实验</strong>
            <span className="fc-sub">
              {stats ? `${stats.chunks} 个语料块` : "加载中…"}
            </span>
          </div>
          <button className="fc-close" onClick={onClose}>×</button>
        </header>

        <div className="sp-controls">
          <label>
            学科
            <select value={subject} onChange={(e) => setSubject(e.target.value)}>
              <option value="all">全部</option>
              {subjects.map(([k, label]) => (
                <option key={k} value={k}>{label}</option>
              ))}
            </select>
          </label>
          <label>
            模式
            <select value={mode} onChange={(e) => setMode(e.target.value)}>
              {MODES.map(([v, label]) => <option key={v} value={v}>{label}</option>)}
            </select>
          </label>
          <label className="sp-check">
            <input type="checkbox" checked={useRewrite}
                   onChange={(e) => setUseRewrite(e.target.checked)} />
            查询改写
          </label>
        </div>

        <div className="fc-input">
          <input value={query} placeholder="输入检索问题"
                 onChange={(e) => setQuery(e.target.value)}
                 onKeyDown={(e) => e.key === "Enter" && search()} />
          <button onClick={search} disabled={loading}>{loading ? "检索中" : "检索"}</button>
        </div>

        {error && <div className="fc-error">{error}</div>}

        <div className="sp-body">
          {result && (
            <>
              {result.rewritten && (
                <div className="fc-note">
                  改写后：{result.rewritten.rewritten}
                </div>
              )}
              <div className="sp-sources">
                <div className="sp-title">sources（命中片段）</div>
                {result.sources.map((s, i) => (
                  <div key={s.node_id} className="sp-source">
                    <span className="sp-rank">{i + 1}</span>
                    <div>
                      <div className="sp-name">
                        {s.name}
                        <code>{s.node_id}</code>
                        <em>{s.subject}/{s.chapter}</em>
                      </div>
                      <div className="sp-snippet">{s.snippet}</div>
                    </div>
                    <span className="sp-score">{s.score.toFixed(4)}</span>
                  </div>
                ))}
              </div>

              <div className="sp-signals">
                <div className="sp-title">signals（三路名次 → RRF）</div>
                <table>
                  <thead>
                    <tr>
                      <th>名次</th><th>BM25</th><th>向量</th><th>图谱</th><th>融合后</th>
                    </tr>
                  </thead>
                  <tbody>
                    {[0, 1, 2, 3, 4].map((i) => {
                      const fused = result.sources[i];
                      const picks = ["bm25", "vector", "graph"].map((ch) => {
                        const arr = result.signals[ch] || [];
                        const idx = fused ? arr.findIndex((x) => x.node_id === fused.node_id) : -1;
                        return idx >= 0 ? `#${idx + 1} ${arr[idx].score.toFixed(3)}` : "—";
                      });
                      return (
                        <tr key={i}>
                          <td>{i + 1}</td>
                          <td>{picks[0]}</td><td>{picks[1]}</td><td>{picks[2]}</td>
                          <td>{fused ? `${fused.node_id} ${fused.score.toFixed(4)}` : "—"}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
