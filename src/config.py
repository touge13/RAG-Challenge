import os
from dataclasses import dataclass

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


@dataclass
class CFG:
    SUBMISSION_NAME: str = "Grudinin_v5"
    EMAIL: str = "st119027@student.spbu.ru"

    PDF_DIR: str = "data/pdfs"
    QUESTIONS_PATH: str = "data/questions.json"

    WORKDIR: str = "."
    INDEX_PATH: str = "index_v5.pkl"
    OUTPUT_FILENAME: str = ""
    CHECKPOINT_PATH: str = ""

    # OpenRouter
    OPENROUTER_MODEL: str = "xiaomi/mimo-v2-flash:free"
    OPENROUTER_URL: str = "https://openrouter.ai/api/v1/chat/completions"
    OPENROUTER_API_KEY_ENV: str = "<YOUR_OPENROUTER_API_KEY>"

    # Chunking
    CHUNK_SIZE: int = 1600
    CHUNK_OVERLAP: int = 250

    # Routing
    ROUTE_TOP_PDFS: int = 8

    # Retrieval
    DENSE_TOPK: int = 48
    BM25_TOPK: int = 80
    RERANK_TOPK: int = 64
    FINAL_CONTEXT_DOCS: int = 8
    MAX_CONTEXT_CHARS: int = 15000

    # LLM
    LLM_TEMPERATURE: float = 0.0
    LLM_MAX_TOKENS: int = 256
    LLM_MAX_RETRIES: int = 6

    # Concurrency (LLM)
    MAX_CONCURRENT_REQUESTS: int = 2

    # Concurrency (questions worker pool)
    QUESTION_WORKERS: int = 1

    # Index build
    INDEX_EMB_MODEL: str = "BAAI/bge-m3"
    INDEX_DEVICE: str = "cuda"
    INDEX_FP16: bool = True
    INDEX_MAX_SEQ_LEN: int = 512
    INDEX_BATCH_SIZE: int = 128


def make_cfg() -> CFG:
    cfg = CFG()
    cfg.OUTPUT_FILENAME = os.path.join(cfg.WORKDIR, f"submission_{cfg.SUBMISSION_NAME}.json")
    cfg.CHECKPOINT_PATH = os.path.join(cfg.WORKDIR, f"checkpoint_{cfg.SUBMISSION_NAME}.pkl")
    return cfg
