"""Hybrid retrieval: dense embeddings + BM25 -> RRF fusion -> reranking.

Dense path: Ollama nomic-embed-text when available (Hamza's PC), otherwise a
TF-IDF + truncated-SVD (LSA) dense space computed with numpy. Both are real
dense vectors; the fallback keeps the project runnable and testable anywhere.
Rerank path: sentence-transformers CrossEncoder if installed, otherwise a
transparent cross-feature reranker (coverage / phrase / entity / number match).
"""
import math, re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from .config import DOCS_DIR
from . import llm

TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("the a an and or of to in for on is are was were what how why when which who did do does by with from at as it its our".split())
def tokens(text): return [t for t in TOKEN.findall(text.lower()) if t not in STOP and len(t) > 1]

def chunk_document(name, text, max_words=90, overlap=15):
    """Split on markdown headings first, then sliding window. Keeps section title."""
    chunks, section, buf = [], "Introduction", []
    def flush():
        words = " ".join(buf).split()
        for i in range(0, max(len(words), 1), max_words - overlap):
            piece = " ".join(words[i:i+max_words]).strip()
            if len(piece.split()) >= 8:
                chunks.append({"chunk_id": f"{name}#{len(chunks)}", "source": name,
                               "section": section, "text": piece})
            if i + max_words >= len(words): break
    for line in text.splitlines():
        if line.startswith("## "):
            flush(); buf = []; section = line[3:].strip()
        elif line.startswith("# "):
            section = line[2:].strip()
        elif line.strip():
            buf.append(line.strip())
    flush()
    return chunks

def load_chunks(docs_dir=DOCS_DIR):
    chunks = []
    for p in sorted(Path(docs_dir).glob("*")):
        if p.suffix.lower() in (".md", ".txt"):
            chunks += chunk_document(p.name, p.read_text(encoding="utf-8"))
        elif p.suffix.lower() == ".pdf":
            try:
                import pymupdf
                doc = pymupdf.open(p)
                for i, page in enumerate(doc, 1):
                    for c in chunk_document(p.name, page.get_text()):
                        c["section"] = f"page {i}"; c["chunk_id"] += f"-p{i}"
                        chunks.append(c)
            except ImportError:
                pass  # PDF support is an optional extra; md/txt always work
    return chunks

class HybridIndex:
    # Defaults = tuning-grid winner on the gold set (eval/results.md)
    def __init__(self, chunks, rrf_k=10, dense_weight=1.0, bm25_weight=0.5):
        self.chunks, self.rrf_k = chunks, rrf_k
        self.dense_weight, self.bm25_weight = dense_weight, bm25_weight
        self.doc_tokens = [tokens(c["section"] + " " + c["text"]) for c in chunks]
        self.N = len(chunks)
        self.avgdl = np.mean([len(t) for t in self.doc_tokens]) if self.N else 0
        df = Counter()
        for t in self.doc_tokens: df.update(set(t))
        self.idf = {t: math.log(1 + (self.N - n + 0.5)/(n + 0.5)) for t, n in df.items()}
        self.tf = [Counter(t) for t in self.doc_tokens]
        # --- dense space ---
        self.embedder = "tfidf-svd"
        vecs = llm.embed([c["section"] + ". " + c["text"] for c in chunks])
        if vecs:
            self.embedder = "ollama:nomic-embed-text"
            self.dense = self._norm(np.array(vecs, dtype=float))
        else:
            vocab = sorted(self.idf, key=lambda t: -self.idf[t])[:800]
            self.vocab = {t: i for i, t in enumerate(vocab)}
            M = np.zeros((self.N, len(vocab)))
            for i, tf in enumerate(self.tf):
                for t, n in tf.items():
                    if t in self.vocab: M[i, self.vocab[t]] = (1 + math.log(n)) * self.idf[t]
            if self.N > 2 and M.shape[1] > 2:
                U, S, Vt = np.linalg.svd(M, full_matrices=False)
                k = min(64, len(S))
                self.Vt, self.dense = Vt[:k], self._norm(U[:, :k] * S[:k])
            else:
                self.Vt, self.dense = None, self._norm(M)

    @staticmethod
    def _norm(M):
        n = np.linalg.norm(M, axis=1, keepdims=True); n[n == 0] = 1
        return M / n

    def bm25_scores(self, query, k1=1.2, b=0.75):
        scores = np.zeros(self.N)
        for t in set(tokens(query)):
            if t not in self.idf: continue
            for i in range(self.N):
                f = self.tf[i].get(t, 0)
                if f:
                    dl = len(self.doc_tokens[i])
                    scores[i] += self.idf[t] * f*(k1+1) / (f + k1*(1-b+b*dl/max(self.avgdl,1)))
        return scores

    def dense_scores(self, query):
        vecs = llm.embed([query]) if self.embedder.startswith("ollama") else None
        if vecs:
            q = np.array(vecs[0], dtype=float); q = q / (np.linalg.norm(q) or 1)
            return self.dense @ q
        if self.Vt is None: return np.zeros(self.N)
        v = np.zeros(len(self.vocab))
        for t, n in Counter(tokens(query)).items():
            if t in self.vocab: v[self.vocab[t]] = (1 + math.log(n)) * self.idf.get(t, 0)
        q = self.Vt @ v; q = q / (np.linalg.norm(q) or 1)
        return self.dense @ q

    @staticmethod
    def _rank(scores):
        order = np.argsort(-scores)
        return {int(idx): r+1 for r, idx in enumerate(order) if scores[idx] > 0}

    def search(self, query, top_k=5, mode="hybrid_rerank", pool=20):
        bm, de = self.bm25_scores(query), self.dense_scores(query)
        if mode == "bm25": fused = {i: s for i, s in enumerate(bm) if s > 0}
        elif mode == "dense": fused = {i: float(s) for i, s in enumerate(de) if s > 0}
        else:
            fused = defaultdict(float)
            for i, r in self._rank(bm).items(): fused[i] += self.bm25_weight/(self.rrf_k + r)
            for i, r in self._rank(de).items(): fused[i] += self.dense_weight/(self.rrf_k + r)
        cand = sorted(fused, key=lambda i: -fused[i])[:pool]
        results = []
        for i in cand:
            c = dict(self.chunks[i])
            c.update({"score": float(fused[i]), "bm25": float(bm[i]), "dense": float(de[i])})
            results.append(c)
        if mode == "hybrid_rerank":
            results = self._rerank(query, results)
        return results[:top_k]

    def _rerank(self, query, results):
        """Cross-feature reranker (transparent). Uses CrossEncoder if installed."""
        try:
            from sentence_transformers import CrossEncoder
            model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
            scores = model.predict([(query, r["text"]) for r in results])
            for r, s in zip(results, scores): r["rerank"] = float(s)
            return sorted(results, key=lambda r: -r["rerank"])
        except Exception:
            pass
        qt = set(tokens(query)); qlow = query.lower()
        for r in results:
            ct = set(tokens(r["section"] + " " + r["text"]))
            coverage = len(qt & ct) / max(len(qt), 1)
            phrase = 1.0 if any(p in r["text"].lower() for p in
                                 [" ".join(qlow.split()[i:i+3]) for i in range(max(len(qlow.split())-2,0))]) else 0.0
            numbers = len(set(re.findall(r"\d+", query)) & set(re.findall(r"\d+", r["text"])))
            title = len(qt & set(tokens(r["section"]))) / max(len(qt), 1)
            r["rerank"] = 0.55*coverage + 0.20*phrase + 0.15*title + 0.10*min(numbers, 2)/2
            r["score"] = r["score"] + 0.02 * r["rerank"]
        return sorted(results, key=lambda r: -r["score"])
