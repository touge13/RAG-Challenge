from typing import List


def build_prompt_json(context: str, question: str, kind: str) -> str:
    kind = (kind or "").lower().strip()

    if kind == "boolean":
        schema = '{"answer": "True or False", "relevant_pages": [1, 2]}'
        rules = "answer must be exactly True or False. If not explicitly supported by context, answer False."
    elif kind == "number":
        schema = '{"answer": "a number or N/A", "relevant_pages": [1, 2]}'
        rules = "answer must be only a number (no commas, no units) or N/A if missing."
    else:
        schema = '{"answer": "short string or N/A", "relevant_pages": [1, 2]}'
        rules = "answer must be short (name/title) or N/A if missing."

    return f"""You are a meticulous financial auditor.

Return STRICT JSON only, matching this schema:
{schema}

Rules:
- {rules}
- relevant_pages must be a list of page numbers (integers) that directly support the answer.
- Choose up to 3 pages. If answer is N/A or False, relevant_pages must be [].
- No extra keys. No explanation text.

CONTEXT:
{context}

QUESTION:
{question}
"""


def build_prompt_compare_json(context: str, question: str, companies: List[str], metric: str) -> str:
    comp_list = ", ".join([f'"{c}"' for c in companies])
    schema = '{"values": {"Company A": "number or N/A", "Company B": "number or N/A"}, "relevant_pages": [1,2]}'
    return f"""You are a meticulous financial auditor.

Return STRICT JSON only, matching this schema:
{schema}

Rules:
- For each company in [{comp_list}], return the numeric value for: {metric}.
- Return only a number (no commas, no units) or N/A if not found.
- relevant_pages must be a list of page numbers (integers) that support the extracted values.
- Choose up to 3 pages. If all values are N/A, relevant_pages must be [].
- No extra keys. No explanations.

CONTEXT:
{context}

QUESTION:
{question}
"""
