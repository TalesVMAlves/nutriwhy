"""RAG over ChromaDB: dense (embeddings) and hybrid (BM25 + dense, reciprocal rank fusion)."""

from __future__ import annotations

import argparse
import contextlib
import re
import threading

from rank_bm25 import BM25Okapi

from bench.config import ROOT, load_run_config
from bench.harness import Result, single_call
from bench.llm import Embedder
from bench.tools import Corpus

INDEX_ROOT = ROOT / "results" / "index"
RRF_K = 60


def chunk_text(text: str, chunk_tokens: int, overlap_tokens: int, whole_below: int) -> list[str]:
    if len(text) / 4 <= whole_below:
        return [text]
    size, overlap = chunk_tokens * 4, overlap_tokens * 4
    lines, chunks, cur = text.splitlines(keepends=True), [], ""
    for line in lines:
        if len(cur) + len(line) > size and cur:
            chunks.append(cur)
            cur = cur[-overlap:]
        cur += line
    if cur.strip():
        chunks.append(cur)
    return chunks


def date_int(path: str) -> int:
    m = re.match(r"records/(\d{4})-(\d{2})-(\d{2})_", path)
    return int("".join(m.groups())) if m else 0


def chunks_for(corpus: Corpus, paths: list[str], rag_cfg: dict) -> list[dict]:
    out = []
    for p in paths:
        for i, text in enumerate(
            chunk_text(
                corpus.read(p),
                rag_cfg["chunk_tokens"],
                rag_cfg["chunk_overlap"],
                rag_cfg["keep_whole_below_tokens"],
            )
        ):
            kind = (
                p.split("_")[-1].removesuffix(".md")
                if p.startswith("records/")
                else ("profile" if p == "profile.md" else "reference")
            )
            out.append(
                {
                    "id": f"{p}#{i}",
                    "text": text,
                    "path": p,
                    "chunk": i,
                    "date": date_int(p),
                    "source_type": kind,
                }
            )
    return out


_CLIENTS: dict[bool, object] = {}
_CLIENT_LOCK = threading.Lock()


def client(mock: bool):
    """One shared Chroma client per index (concurrent PersistentClient creation fails)."""
    import chromadb

    with _CLIENT_LOCK:
        if mock not in _CLIENTS:
            _CLIENTS[mock] = chromadb.PersistentClient(
                path=str(INDEX_ROOT / ("mock" if mock else "real"))
            )
        return _CLIENTS[mock]


def build_index(pids: list[str], mock: bool, run_cfg: dict) -> dict[str, int]:
    """(Re)build all collections. Persona collections hold *all* records; the date filter at query time enforces asked_at."""
    cl, emb, rag_cfg, sizes = client(mock), Embedder(mock=mock, run_cfg=run_cfg), run_cfg["rag"], {}
    end = "9999-12-31"
    scopes = [("reference", Corpus(pids[0], end).reference(), pids[0])]
    scopes += [(pid, ["profile.md"] + Corpus(pid, end).records(), pid) for pid in pids]
    for name, paths, pid in scopes:
        corpus = Corpus(pid, end)
        chunks = chunks_for(corpus, paths, rag_cfg)
        with contextlib.suppress(Exception):  # collection may not exist yet
            cl.delete_collection(name)
        col = cl.create_collection(name, metadata={"hnsw:space": "cosine"})
        vecs = emb.embed(
            [c["text"] for c in chunks], metadata={"stage": "rag_index", "scope": name}
        )
        for i in range(0, len(chunks), 500):
            batch = chunks[i : i + 500]
            col.add(
                ids=[c["id"] for c in batch],
                documents=[c["text"] for c in batch],
                embeddings=vecs[i : i + 500],
                metadatas=[
                    {k: c[k] for k in ("path", "chunk", "date", "source_type")} for c in batch
                ],
            )
        sizes[name] = len(chunks)
    return sizes


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class RAG:
    def __init__(self, run_cfg: dict, mock: bool, hybrid: bool):
        self.cfg, self.mock, self.hybrid = run_cfg["rag"], mock, hybrid
        self.name = "rag_hybrid" if hybrid else "rag_dense"
        self.emb = Embedder(mock=mock, run_cfg=run_cfg)
        self._client = None

    @property
    def cl(self):
        if self._client is None:
            self._client = client(self.mock)
        return self._client

    def _dense(self, q: dict, qvec: list[float], n: int) -> list[dict]:
        asked = int(q["asked_at"].replace("-", ""))
        hits = []
        for name, where in ((q["pid"], {"date": {"$lte": asked}}), ("reference", None)):
            res = self.cl.get_collection(name).query(
                query_embeddings=[qvec],
                n_results=n,
                where=where,
                include=["documents", "metadatas", "distances"],
            )
            for doc, md, dist in zip(
                res["documents"][0], res["metadatas"][0], res["distances"][0], strict=True
            ):
                hits.append({"text": doc, **md, "score": -dist})
        hits.sort(key=lambda h: h["score"], reverse=True)
        return hits[:n]

    def _bm25(self, q: dict, n: int) -> list[dict]:
        asked = int(q["asked_at"].replace("-", ""))
        docs = []
        for name, where in ((q["pid"], {"date": {"$lte": asked}}), ("reference", None)):
            got = self.cl.get_collection(name).get(where=where, include=["documents", "metadatas"])
            docs += [
                {"text": d, **m} for d, m in zip(got["documents"], got["metadatas"], strict=True)
            ]
        scores = BM25Okapi([tokenize(d["text"]) for d in docs]).get_scores(tokenize(q["question"]))
        ranked = sorted(zip(scores, range(len(docs)), strict=True), reverse=True)[:n]
        return [docs[i] for _, i in ranked]

    def retrieve(self, q: dict) -> list[dict]:
        k = self.cfg["top_k"]
        qvec = self.emb.embed([q["question"]], metadata={"stage": "rag_query", "qid": q["qid"]})[0]
        if not self.hybrid:
            return self._dense(q, qvec, k)
        fused: dict[str, dict] = {}
        for ranking in (self._dense(q, qvec, 4 * k), self._bm25(q, 4 * k)):
            for rank, h in enumerate(ranking):
                key = f"{h['path']}#{h['chunk']}"
                fused.setdefault(key, {**h, "rrf": 0.0})["rrf"] += 1 / (RRF_K + rank + 1)
        return sorted(fused.values(), key=lambda h: h["rrf"], reverse=True)[:k]

    def answer(self, q: dict, llm, meta: dict) -> Result:
        hits = self.retrieve(q)
        hits.sort(key=lambda h: (h["date"], h["path"], h["chunk"]))  # reference first, then by date
        context = "\n\n".join(
            f"=== {h['path']} (trecho {h['chunk']}) ===\n{h['text'].strip()}" for h in hits
        )
        res = single_call(llm, q["question"], q["asked_at"], context, meta)
        res.files_seen = list(dict.fromkeys(h["path"] for h in hits))
        return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_run_config()
    pids = [f"p{i:02d}" for i in range(1, cfg["scale"]["personas"] + 1)]
    print(build_index(pids, args.mock, cfg))


if __name__ == "__main__":
    main()
