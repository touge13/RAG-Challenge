import asyncio
from typing import Any, Dict, List, Optional, Tuple

import aiohttp
import numpy as np
import torch
from tqdm.auto import tqdm
from sentence_transformers import SentenceTransformer, CrossEncoder

from .config import CFG
from .indexer import IndexBundle, build_or_load_index
from .retrieval import (
    route_pdfs_from_qemb,
    dense_retrieve_from_qemb,
    bm25_retrieve,
    rerank_cross_encoder,
    build_context_from_chunk_ids,
    validate_references,
)
from .prompting import build_prompt_json, build_prompt_compare_json
from .llm_client import query_openrouter
from .utils import (
    load_questions,
    load_checkpoint,
    save_checkpoint,
    save_submission,
    first_none_index,
    resolve_kind,
    safe_json_extract,
    normalize_final_value,
    extract_company_list_from_quotes,
)


def infer_metric_for_compare(q: str) -> str:
    ql = (q or "").lower()
    if "total assets" in ql:
        return "total assets"
    if "total revenue" in ql:
        return "total revenue"
    if "cash flow from operations" in ql:
        return "cash flow from operations (net cash provided by operating activities)"
    if "dividend per share" in ql:
        return "dividend per share"
    return "the requested metric"


def choose_min_max(values: Dict[str, Optional[float]], mode: str) -> str:
    items = [(k, v) for k, v in values.items() if v is not None]
    if not items:
        return "N/A"
    if mode == "highest":
        return max(items, key=lambda x: x[1])[0]
    return min(items, key=lambda x: x[1])[0]


def try_float(s: str) -> Optional[float]:
    if not s or s == "N/A":
        return None
    try:
        return float(str(s).replace(",", ""))
    except Exception:
        return None


async def run_pipeline(cfg: CFG) -> None:
    api_key = cfg.OPENROUTER_API_KEY_ENV
    if not api_key or api_key == "<YOUR_OPENROUTER_API_KEY>":
        raise ValueError("Set cfg.OPENROUTER_API_KEY_ENV (лучше через Kaggle Secrets / env).")

    questions = load_questions(cfg.QUESTIONS_PATH)
    if not questions:
        tqdm.write("No questions loaded.")
        return

    bundle: IndexBundle = build_or_load_index(cfg)

    emb_model = SentenceTransformer("BAAI/bge-m3", device="cpu")
    emb_model.max_seq_length = 512

    reranker = CrossEncoder(
        "BAAI/bge-reranker-v2-m3",
        device="cuda" if torch.cuda.is_available() else "cpu",
        max_length=512
    )

    results: List[Optional[Dict[str, Any]]] = load_checkpoint(cfg, len(questions))
    start_index = first_none_index(results)
    tqdm.write(f"==> total={len(questions)}, resume_from={start_index}")

    sem_llm = asyncio.Semaphore(cfg.MAX_CONCURRENT_REQUESTS)

    async with aiohttp.ClientSession() as session:

        def get_q_emb(query: str) -> np.ndarray:
            return emb_model.encode([query], convert_to_numpy=True, normalize_embeddings=True)[0]

        async def rag_answer(question_text: str, kind: str) -> Tuple[str, List[Dict[str, Any]]]:
            q_emb = get_q_emb(question_text)

            pdf_ids = route_pdfs_from_qemb(bundle, q_emb, cfg.ROUTE_TOP_PDFS)

            dense_ids = dense_retrieve_from_qemb(bundle, q_emb, pdf_ids, cfg.DENSE_TOPK)
            bm25_ids = bm25_retrieve(bundle, question_text, pdf_ids, cfg.BM25_TOPK)

            cand: List[int] = []
            seen = set()
            for x in dense_ids + bm25_ids:
                if x in seen:
                    continue
                seen.add(x)
                cand.append(x)

            cand = cand[: (cfg.RERANK_TOPK * 2)]

            reranked = rerank_cross_encoder(bundle, reranker, question_text, cand, cfg.RERANK_TOPK)

            context, chosen_chunks = build_context_from_chunk_ids(
                bundle, reranked, cfg.MAX_CONTEXT_CHARS, cfg.FINAL_CONTEXT_DOCS
            )

            prompt = build_prompt_json(context, question_text, kind)
            async with sem_llm:
                raw = await query_openrouter(cfg, session, api_key, prompt)

            js = safe_json_extract(raw) or {}
            ans = js.get("answer", "")
            value = normalize_final_value(kind, str(ans))

            relevant_pages = js.get("relevant_pages", [])
            refs = validate_references(kind, chosen_chunks, value, relevant_pages)

            return value, refs

        async def rag_compare_name(question_text: str) -> Tuple[str, List[Dict[str, Any]]]:
            companies = extract_company_list_from_quotes(question_text)
            mode = "highest" if "highest" in (question_text or "").lower() else "lowest"
            metric = infer_metric_for_compare(question_text)

            q_emb = get_q_emb(question_text)
            pdf_ids = route_pdfs_from_qemb(bundle, q_emb, cfg.ROUTE_TOP_PDFS)

            dense_ids = dense_retrieve_from_qemb(bundle, q_emb, pdf_ids, topk=min(96, cfg.DENSE_TOPK * 2))
            bm25_ids = bm25_retrieve(bundle, question_text, pdf_ids, topk=min(120, cfg.BM25_TOPK * 2))

            cand: List[int] = []
            seen = set()
            for x in dense_ids + bm25_ids:
                if x in seen:
                    continue
                seen.add(x)
                cand.append(x)

            cand = cand[:200]
            reranked = rerank_cross_encoder(bundle, reranker, question_text, cand, topk=80)

            context, chosen_chunks = build_context_from_chunk_ids(
                bundle, reranked, cfg.MAX_CONTEXT_CHARS, final_docs=12
            )

            prompt = build_prompt_compare_json(context, question_text, companies, metric)
            async with sem_llm:
                raw = await query_openrouter(cfg, session, api_key, prompt)

            js = safe_json_extract(raw) or {}
            vals = js.get("values", {}) if isinstance(js.get("values", {}), dict) else {}

            parsed: Dict[str, Optional[float]] = {}
            for c in companies:
                v = vals.get(c, "N/A")
                parsed[c] = try_float(str(v))

            chosen = choose_min_max(parsed, mode)

            relevant_pages = js.get("relevant_pages", [])
            refs = validate_references("name", chosen_chunks, chosen, relevant_pages)

            return chosen, refs

        async def process_one(i: int) -> Tuple[int, Dict[str, Any]]:
            qobj = questions[i]
            question_text = qobj.get("text", str(qobj))
            kind = resolve_kind(qobj)

            tqdm.write(f"\n[{i+1}/{len(questions)}] kind={kind} Q: {question_text}")

            if kind == "name" and ("which of the companies" in (question_text or "").lower()) and ('"' in (question_text or "")):
                value, refs = await rag_compare_name(question_text)
            else:
                value, refs = await rag_answer(question_text, kind)

            return i, {"question_text": question_text, "value": value, "references": refs}

        idxs = list(range(start_index, len(questions)))
        q: asyncio.Queue[int] = asyncio.Queue()
        for i in idxs:
            q.put_nowait(i)

        pbar = tqdm(total=len(idxs), desc="Answering", unit="q")

        async def worker():
            while True:
                try:
                    i = q.get_nowait()
                except asyncio.QueueEmpty:
                    return
                try:
                    j, item = await process_one(i)
                    results[j] = item
                    save_checkpoint(cfg, results)
                finally:
                    q.task_done()
                    pbar.update(1)

        workers = [asyncio.create_task(worker()) for _ in range(int(cfg.QUESTION_WORKERS))]
        await q.join()
        for w in workers:
            w.cancel()
        pbar.close()

    if any(x is None for x in results):
        tqdm.write("WARNING: Not all questions answered yet. Submission NOT written (only checkpoint saved).")
        return

    final_answers: List[Dict[str, Any]] = [x for x in results if x is not None]
    save_submission(cfg, final_answers)
    tqdm.write("==> DONE. You can upload submission JSON.")
