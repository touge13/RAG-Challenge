from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .indexer import Chunk, IndexBundle
from .utils import truncate_context, normalize_ws


def route_pdfs_from_qemb(bundle: IndexBundle, q_emb: np.ndarray, top_p: int) -> List[int]:
    scores = bundle.pdf_emb @ q_emb
    top = np.argsort(-scores)[:top_p]
    return [int(x) for x in top.tolist()]


def dense_retrieve_from_qemb(bundle: IndexBundle, q_emb: np.ndarray, pdf_ids: List[int], topk: int) -> List[int]:
    cand_ids: List[int] = []
    for pid in pdf_ids:
        cand_ids.extend(bundle.chunk_ids_per_pdf.get(pid, []))
    if not cand_ids:
        return []
    mat = bundle.chunk_emb[cand_ids]
    scores = mat @ q_emb
    order = np.argsort(-scores)[:topk]
    return [cand_ids[int(i)] for i in order.tolist()]


def bm25_retrieve(bundle: IndexBundle, query: str, pdf_ids: List[int], topk: int) -> List[int]:
    from .utils import simple_tokens

    q_toks = simple_tokens(query)
    out: List[Tuple[int, float]] = []
    for pid in pdf_ids:
        bm25 = bundle.bm25_per_pdf.get(pid)
        if bm25 is None:
            continue
        scores = bm25.get_scores(q_toks)
        ids = bundle.chunk_ids_per_pdf.get(pid, [])
        if not ids:
            continue
        k = min(topk, len(ids))
        local_top = np.argsort(-scores)[:k]
        for li in local_top.tolist():
            out.append((ids[int(li)], float(scores[int(li)])))
    out.sort(key=lambda x: x[1], reverse=True)
    return [cid for cid, _ in out[:topk]]


def rerank_cross_encoder(bundle: IndexBundle, reranker: Any, query: str, cand_chunk_ids: List[int], topk: int) -> List[int]:
    if not cand_chunk_ids:
        return []
    pairs = [(query, bundle.chunks[i].text[:1500]) for i in cand_chunk_ids]
    scores = reranker.predict(pairs, batch_size=32)
    order = np.argsort(-np.asarray(scores))[:topk]
    return [cand_chunk_ids[int(i)] for i in order.tolist()]


def build_context_from_chunk_ids(
    bundle: IndexBundle,
    chunk_ids: List[int],
    max_chars: int,
    final_docs: int
) -> Tuple[str, List[Chunk]]:
    chosen_chunks: List[Chunk] = []
    seen_pages = set()
    for cid in chunk_ids:
        ch = bundle.chunks[cid]
        key = (ch.pdf_name, ch.page)
        if key in seen_pages and len(chosen_chunks) >= (final_docs // 2):
            continue
        chosen_chunks.append(ch)
        seen_pages.add(key)
        if len(chosen_chunks) >= final_docs:
            break

    parts = []
    for ch in chosen_chunks:
        parts.append(f"[SOURCE: {ch.pdf_name} page {ch.page}]\n{ch.text}")
    context = truncate_context("\n\n".join(parts), max_chars)
    return context, chosen_chunks


def validate_references(kind: str, chunks: List[Chunk], value: str, relevant_pages: Any) -> List[Dict[str, Any]]:
    kind = (kind or "").lower().strip()
    val = normalize_ws(str(value or ""))

    if not relevant_pages:
        return []

    if val.upper() == "N/A":
        return []
    if kind == "boolean" and val == "False":
        return []

    pages: List[int] = []
    if isinstance(relevant_pages, list):
        for x in relevant_pages:
            try:
                pages.append(int(x))
            except Exception:
                continue
    elif isinstance(relevant_pages, (int, float, str)):
        try:
            pages = [int(relevant_pages)]
        except Exception:
            pages = []
    else:
        pages = []

    if not pages:
        return []

    mentioned = set(pages)

    out: List[Dict[str, Any]] = []
    seen = set()
    for ch in chunks:
        p_idx = int(ch.page)
        if p_idx in mentioned:
            key = (ch.pdf_name, p_idx)
            if key in seen:
                continue
            seen.add(key)
            out.append({"pdf_sha1": ch.pdf_name, "page_index": p_idx})

    return out
