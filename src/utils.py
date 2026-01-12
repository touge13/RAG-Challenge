import os
import re
import json
import pickle
import gc
from typing import Any, Dict, List, Optional
from tqdm.auto import tqdm
import torch

from .config import CFG


def normalize_ws(s: str) -> str:
    s = (s or "").replace("\u00a0", " ")
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()


def truncate_context(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n[TRUNCATED]"


def simple_tokens(s: str) -> List[str]:
    s = (s or "").lower()
    return re.findall(r"[a-z0-9]+", s)


def extract_company_list_from_quotes(q: str) -> List[str]:
    comps = re.findall(r'"([^"]+)"', q or "")
    out, seen = [], set()
    for c in comps:
        c = normalize_ws(c)
        if not c:
            continue
        k = c.lower()
        if k in seen:
            continue
        seen.add(k)
        out.append(c)
    return out


def load_questions(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        out = []
        for i, q in enumerate(data):
            if isinstance(q, dict):
                q = dict(q)
                q.setdefault("id", i)
                out.append(q)
            else:
                out.append({"id": i, "text": str(q)})
        return out

    if isinstance(data, dict):
        qs = data.get("questions", [])
        out = []
        for i, q in enumerate(qs):
            if isinstance(q, dict):
                q = dict(q)
                q.setdefault("id", i)
                out.append(q)
            else:
                out.append({"id": i, "text": str(q)})
        return out

    return []


def save_submission(cfg: CFG, answers: List[Dict[str, Any]]) -> None:
    submission = {
        "team_email": cfg.EMAIL,
        "submission_name": cfg.SUBMISSION_NAME,
        "answers": answers,
    }
    with open(cfg.OUTPUT_FILENAME, "w", encoding="utf-8") as f:
        json.dump(submission, f, ensure_ascii=False, indent=4)
    tqdm.write(f"[SUBMISSION] saved ({len(answers)} answers) -> {cfg.OUTPUT_FILENAME}")


def save_checkpoint(cfg: CFG, results: List[Optional[Dict[str, Any]]]) -> None:
    with open(cfg.CHECKPOINT_PATH, "wb") as f:
        pickle.dump(results, f)


def load_checkpoint(cfg: CFG, n_questions: int) -> List[Optional[Dict[str, Any]]]:
    if not os.path.exists(cfg.CHECKPOINT_PATH):
        return [None] * n_questions
    try:
        with open(cfg.CHECKPOINT_PATH, "rb") as f:
            res = pickle.load(f)
        if not isinstance(res, list):
            return [None] * n_questions
        if len(res) < n_questions:
            res = res + [None] * (n_questions - len(res))
        if len(res) > n_questions:
            res = res[:n_questions]
        return res
    except Exception:
        return [None] * n_questions


def first_none_index(results: List[Optional[Dict[str, Any]]]) -> int:
    for i, x in enumerate(results):
        if x is None:
            return i
    return len(results)


def cuda_gc():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# Kind detection
def get_kind_from_qobj(q: Dict[str, Any]) -> str:
    for k in ["kind", "type", "answer_type", "question_type", "label", "output_type"]:
        v = q.get(k)
        if isinstance(v, str) and v.strip():
            vv = v.strip().lower()
            if vv in {"bool"}:
                return "boolean"
            if vv in {"numeric"}:
                return "number"
            return vv
    return ""


def infer_kind_from_text(qtext: str) -> str:
    q = (qtext or "").lower().strip()
    if "which of the companies" in q and ('"' in q) and ("lowest" in q or "highest" in q):
        return "name"
    if "which leadership positions changed" in q or "leadership positions changed" in q:
        return "names"
    if q.startswith("did "):
        return "boolean"
    if any(x in q for x in [
        "what was the value", "what is the value", "how many", "number of ",
        "cash flow from operations", "total revenue", "total assets",
        "dividend per share", "capacity (mw)", "capacity", "employees let go",
        "at year-end", "year end"
    ]):
        return "number"
    return "unknown"


def resolve_kind(qobj: Dict[str, Any]) -> str:
    k = get_kind_from_qobj(qobj)
    if k in {"boolean", "number", "name", "names"}:
        return k
    inferred = infer_kind_from_text(qobj.get("text", ""))
    return inferred if inferred != "unknown" else "unknown"


# Answer parsing via JSON
def safe_json_extract(s: str) -> Optional[dict]:
    if not s:
        return None
    s = s.strip()
    s = re.sub(r"^```[a-zA-Z0-9]*\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    m = re.search(r"\{.*\}", s, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def normalize_final_value(kind: str, ans: str) -> str:
    ans = normalize_ws(ans or "")
    if not ans:
        return "N/A"
    if kind == "boolean":
        a = ans.lower()
        if a in {"true", "false"}:
            return "True" if a == "true" else "False"
        return "False"
    if kind == "number":
        if re.search(r"\b(n/?a|not available|unknown|not disclosed)\b", ans, re.I):
            return "N/A"
        m = re.search(r"[-+]?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?", ans.replace(",", ""))
        if not m:
            return "N/A"
        try:
            val = float(m.group(0))
        except Exception:
            return "N/A"
        if abs(val - round(val)) < 1e-9:
            return str(int(round(val)))
        return f"{val:.10f}".rstrip("0").rstrip(".")
    if re.search(r"\b(n/?a|not available|unknown|not disclosed)\b", ans, re.I):
        return "N/A"
    ans = ans.replace('"', "").strip()
    if len(ans) > 120:
        ans = ans[:120].strip()
    return ans or "N/A"
