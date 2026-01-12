import os
import pickle
from glob import glob
from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
from tqdm.auto import tqdm
import torch

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from .config import CFG
from .utils import simple_tokens, cuda_gc


@dataclass
class Chunk:
    text: str
    pdf_id: int
    pdf_name: str
    page: int


@dataclass
class IndexBundle:
    chunks: List[Chunk]
    chunk_emb: np.ndarray
    pdf_emb: np.ndarray
    pdf_names: List[str]
    bm25_per_pdf: Dict[int, Any]
    tokenized_per_pdf: Dict[int, List[List[str]]]
    chunk_ids_per_pdf: Dict[int, List[int]]


def encode_texts_adaptive(
    model: SentenceTransformer,
    texts: List[str],
    batch_size: int,
    normalize: bool = True
) -> np.ndarray:
    bs = batch_size
    while True:
        try:
            return model.encode(
                texts,
                batch_size=bs,
                convert_to_numpy=True,
                normalize_embeddings=normalize,
                show_progress_bar=True
            )
        except RuntimeError as e:
            msg = str(e).lower()
            if "out of memory" in msg or ("cuda" in msg and "memory" in msg):
                tqdm.write(f"[OOM] encode batch_size={bs} failed. Reducing...")
                cuda_gc()
                if bs <= 4:
                    raise
                bs = max(4, bs // 2)
                continue
            raise


def build_or_load_index(cfg: CFG) -> IndexBundle:
    os.makedirs(cfg.WORKDIR, exist_ok=True)
    if os.path.exists(cfg.INDEX_PATH):
        with open(cfg.INDEX_PATH, "rb") as f:
            return pickle.load(f)

    emb_model = SentenceTransformer(cfg.INDEX_EMB_MODEL, device=cfg.INDEX_DEVICE)
    emb_model.max_seq_length = int(cfg.INDEX_MAX_SEQ_LEN)
    if cfg.INDEX_FP16 and cfg.INDEX_DEVICE.startswith("cuda"):
        emb_model = emb_model.half()

    pdf_files = sorted(glob(os.path.join(cfg.PDF_DIR, "*.pdf")))
    if not pdf_files:
        raise FileNotFoundError(f"No PDFs in: {cfg.PDF_DIR}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=cfg.CHUNK_SIZE,
        chunk_overlap=cfg.CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )

    chunks: List[Chunk] = []
    pdf_names: List[str] = []
    chunk_ids_per_pdf: Dict[int, List[int]] = {}

    tqdm.write("[INDEX] Loading + chunking PDFs...")
    for pdf_id, pdf_path in enumerate(tqdm(pdf_files, desc="PDFs", unit="pdf")):
        pdf_name = os.path.basename(pdf_path)
        pdf_names.append(pdf_name)

        loader = PyMuPDFLoader(pdf_path)
        pages = loader.load()

        for p in pages:
            p.metadata["page"] = int(p.metadata.get("page", 0)) + 1

        for pdoc in pages:
            page = int(pdoc.metadata.get("page", 1))
            for d in splitter.split_documents([pdoc]):
                txt = d.page_content
                if not txt or len(txt.strip()) < 40:
                    continue
                idx = len(chunks)
                chunks.append(Chunk(text=txt, pdf_id=pdf_id, pdf_name=pdf_name, page=page))
                chunk_ids_per_pdf.setdefault(pdf_id, []).append(idx)

    tqdm.write(f"[INDEX] Total chunks: {len(chunks)}")

    tqdm.write("[INDEX] Embedding chunks...")
    texts = [c.text for c in chunks]
    chunk_emb = encode_texts_adaptive(
        emb_model,
        texts,
        batch_size=int(cfg.INDEX_BATCH_SIZE),
        normalize=True
    )

    del emb_model
    cuda_gc()

    P = len(pdf_names)
    D = chunk_emb.shape[1]
    pdf_emb = np.zeros((P, D), dtype=np.float32)
    for pdf_id in range(P):
        ids = chunk_ids_per_pdf.get(pdf_id, [])
        if not ids:
            continue
        pdf_emb[pdf_id] = chunk_emb[ids].mean(axis=0)

    tqdm.write("[INDEX] Building BM25 per PDF...")
    tokenized_per_pdf: Dict[int, List[List[str]]] = {}
    bm25_per_pdf: Dict[int, Any] = {}
    for pdf_id in range(P):
        ids = chunk_ids_per_pdf.get(pdf_id, [])
        toks = [simple_tokens(chunks[i].text) for i in ids]
        tokenized_per_pdf[pdf_id] = toks
        bm25_per_pdf[pdf_id] = BM25Okapi(toks) if toks else None

    bundle = IndexBundle(
        chunks=chunks,
        chunk_emb=chunk_emb.astype(np.float32),
        pdf_emb=pdf_emb.astype(np.float32),
        pdf_names=pdf_names,
        bm25_per_pdf=bm25_per_pdf,
        tokenized_per_pdf=tokenized_per_pdf,
        chunk_ids_per_pdf=chunk_ids_per_pdf,
    )

    with open(cfg.INDEX_PATH, "wb") as f:
        pickle.dump(bundle, f)

    tqdm.write(f"[INDEX] Saved -> {cfg.INDEX_PATH}")
    return bundle
