"""rewrite.py -- 加分题 A：查询改写 / 同义词扩展。

学生提问常用口语，语料用的是教材术语，词面几乎不重叠，三路召回同时失效。
这里用一张「口语 → 术语」表把查询扩写成「原查询 + 术语」，再交给检索器。
"""
from __future__ import annotations

import re
from typing import List, Tuple

# (触发正则, 追加的术语)
RULES: List[Tuple[str, str]] = [
    (r"拆成两半|对半|一直加下去", "几何级数 公比 等比 收敛"),
    (r"延迟加载|延后算|用到才算", "生成器 惰性求值 逐个产出 不占内存"),
    (r"记住上次|记住|停在哪", "生成器 yield 挂起 局部变量 状态保留"),
    (r"压扁|压成|降维|还原", "行列式 不可逆 体积 伸缩"),
    (r"阶乘|感叹号", "比值判别法 相邻项 相除"),
    (r"两端|两边|端点", "收敛半径 端点 单独判断"),
    (r"次序|顺序|打乱", "重排 条件收敛 绝对收敛"),
    (r"尖|折|拐", "不可导 尖点 左右导数"),
    (r"内层|一层套一层|嵌套", "链式法则 复合函数 内层导数"),
    (r"名字变|改名|包装", "装饰器 functools.wraps 元信息"),
]


def rewrite(query: str) -> dict:
    """返回 {original, rewritten, hits}；没有命中任何规则时 rewritten 等于原句。"""
    hits = []
    extra = []
    for pattern, terms in RULES:
        if re.search(pattern, query or ""):
            hits.append(pattern)
            extra.append(terms)
    rewritten = (query or "").strip()
    if extra:
        rewritten = rewritten + " " + " ".join(extra)
    return {"original": query, "rewritten": rewritten, "hits": hits,
            "expanded": bool(extra)}
