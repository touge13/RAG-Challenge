import asyncio
import aiohttp

from .config import CFG


async def query_openrouter(cfg: CFG, session: aiohttp.ClientSession, api_key: str, prompt: str) -> str:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com",
        "X-Title": "Financial Report QA",
    }
    payload = {
        "model": cfg.OPENROUTER_MODEL,
        "messages": [
            {"role": "system", "content": "Return STRICT JSON only. No explanations."},
            {"role": "user", "content": prompt},
        ],
        "temperature": cfg.LLM_TEMPERATURE,
        "max_tokens": cfg.LLM_MAX_TOKENS,
        "stream": False,
    }
    timeout = aiohttp.ClientTimeout(total=85)

    for attempt in range(cfg.LLM_MAX_RETRIES):
        try:
            async with session.post(cfg.OPENROUTER_URL, json=payload, headers=headers, timeout=timeout) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    return (data["choices"][0]["message"]["content"] or "").strip()
                if resp.status == 429:
                    retry_after = resp.headers.get("Retry-After")
                    wait_s = int(retry_after) if retry_after and retry_after.isdigit() else (2 + attempt * 2)
                    await asyncio.sleep(wait_s)
                    continue
                await asyncio.sleep(1 + attempt)
        except Exception:
            await asyncio.sleep(1 + attempt)
    return ""
