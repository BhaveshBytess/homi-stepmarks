"""Raw httpx Mistral client. No framework -- a framework would add surface
without adding insight.

The API key is read from the environment at run time and never written to disk.
"""
import json
import os
import re
import time

import httpx

MODEL = "mistral-small-latest"
URL = "https://api.mistral.ai/v1/chat/completions"

_last_call = [0.0]
MIN_INTERVAL = 1.1        # free-tier throttle, seconds between calls


class LLMError(RuntimeError):
    pass


def _key():
    k = os.environ.get("MISTRAL_API_KEY", "").strip()
    if not k:
        raise LLMError(
            "MISTRAL_API_KEY is not set. Pass it as an env var for the run only:\n"
            "  export MISTRAL_API_KEY=$(grep '^MISTRAL_API_KEY=' "
            "\"d:/MY WORK/slide-faithful/.env\" | cut -d= -f2)"
        )
    return k


def _throttle():
    gap = time.time() - _last_call[0]
    if gap < MIN_INTERVAL:
        time.sleep(MIN_INTERVAL - gap)
    _last_call[0] = time.time()


def chat_json(prompt, max_retries=5):
    """Call the model and parse one JSON object out of the reply.

    Returns (parsed_dict_or_None, raw_text). A parse failure returns None so the
    caller can COUNT it rather than silently dropping the item -- a silently
    dropped failure would flatter whichever arm fails more.
    """
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "response_format": {"type": "json_object"},
    }
    headers = {"Authorization": f"Bearer {_key()}", "Content-Type": "application/json"}

    last_exc = None
    for attempt in range(max_retries):
        _throttle()
        try:
            r = httpx.post(URL, json=body, headers=headers, timeout=90)
            if r.status_code == 429:
                time.sleep(2 ** attempt + 2)
                continue
            r.raise_for_status()
            text = r.json()["choices"][0]["message"]["content"]
            return _parse(text), text
        except httpx.HTTPError as exc:
            last_exc = exc
            time.sleep(2 ** attempt)

    raise LLMError(f"failed after {max_retries} attempts: {last_exc}")


def _parse(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return None
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None


def render_steps(item):
    return "\n".join(f"{i}. {s}" for i, s in enumerate(item["steps"], 1))
