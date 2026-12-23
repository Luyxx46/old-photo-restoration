# -*- coding: utf-8 -*-
"""
rag_knowledge/retriever.py
==========================
轻量离线 RAG 传统数字图像处理知识库检索器（纯 Python + BM25/词频加权，零外部数据库依赖）。
支持按中文字符 2-gram 与专业术语混合索引，为 Planner 与 Evaluator 智能体精准召回
物理逆序约束、算法路由边界、参数安全区间与伪影排障处方。
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass
class KnowledgeChunk:
    doc_name: str
    section: str
    content: str
    tokens: List[str]


def _tokenize(text: str) -> List[str]:
    """中英混合分词：保留英文/算法标识符完整词元 + 中文双字切分（2-gram），高召回无第三方依赖。"""
    text_l = text.lower()
    en_tokens = re.findall(r"[a-z0-9_]+", text_l)
    cn_runs = re.findall(r"[\u4e00-\u9fff]+", text_l)
    cn_tokens: List[str] = []
    for run in cn_runs:
        if len(run) == 1:
            cn_tokens.append(run)
        else:
            for i in range(len(run) - 1):
                cn_tokens.append(run[i:i + 2])
    return en_tokens + cn_tokens


class DipRagRetriever:
    """加载 rag_knowledge/*.md 并按段落切片建立 BM25 检索索引。"""

    def __init__(self, knowledge_dir: str):
        self.knowledge_dir = knowledge_dir
        self.chunks: List[KnowledgeChunk] = []
        self.idf: Dict[str, float] = {}
        self.avg_len: float = 1.0
        self._load_and_index()

    def _load_and_index(self) -> None:
        if not os.path.isdir(self.knowledge_dir):
            return
        for fname in sorted(os.listdir(self.knowledge_dir)):
            if not fname.endswith(".md"):
                continue
            fpath = os.path.join(self.knowledge_dir, fname)
            with open(fpath, "r", encoding="utf-8") as f:
                raw = f.read()
            # 按二级标题 `## ` 切分语义块
            parts = re.split(r"(?m)^##\s+", raw)
            doc_title = parts[0].strip().splitlines()[0].lstrip("# ") if parts and parts[0].strip() else fname
            for part in parts[1:]:
                lines = part.strip().splitlines()
                if not lines:
                    continue
                sec = lines[0].strip()
                body = "\n".join(lines[1:]).strip()
                full = f"[{doc_title} - {sec}]\n{body}"
                self.chunks.append(KnowledgeChunk(fname, sec, full, _tokenize(full)))

        if not self.chunks:
            return
        n_docs = len(self.chunks)
        self.avg_len = sum(len(c.tokens) for c in self.chunks) / float(n_docs)
        df: Dict[str, int] = {}
        for c in self.chunks:
            for tok in set(c.tokens):
                df[tok] = df.get(tok, 0) + 1
        self.idf = {tok: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0) for tok, freq in df.items()}

    def retrieve(self, query: str, top_k: int = 3) -> List[Dict[str, str]]:
        """返回与查询最相关的 Top-K 知识片段（含来源文件名、章节与相关性分数）。"""
        if not self.chunks:
            return []
        q_tokens = _tokenize(query)
        k1, b = 1.5, 0.75
        scored: List[Tuple[float, KnowledgeChunk]] = []
        for c in self.chunks:
            tf: Dict[str, int] = {}
            for tok in c.tokens:
                tf[tok] = tf.get(tok, 0) + 1
            dl = len(c.tokens)
            score = 0.0
            for qt in q_tokens:
                if qt not in tf:
                    continue
                f = tf[qt]
                idf = self.idf.get(qt, 0.0)
                score += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / self.avg_len))
            scored.append((score, c))

        scored.sort(key=lambda x: x[0], reverse=True)
        out = []
        for sc, c in scored[:top_k]:
            if sc <= 0.0 and out:
                break
            out.append({
                "source": f"{c.doc_name} :: {c.section}",
                "score": round(sc, 3),
                "content": c.content,
            })
        return out
