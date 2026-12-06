import os
import time
import mock_llm

BASE_DELAY = 0.05
MODEL = "openai/gpt-4o-mini"
LIVE_URL = "https://openrouter.ai/api/v1/chat/completions"


def _post(url, headers, payload):
    """Send one request: mock by default, real endpoint when LLM_MODE=live."""
    if os.environ.get("LLM_MODE", "").lower() == "live":
        import requests
        return requests.post(LIVE_URL, headers=headers, json=payload, timeout=60)
    return mock_llm.post(url, headers=headers, json=payload)


def call_llm(messages, temperature=0.0, max_tokens=300, url=None, api_key=None, return_meta=False):
    """Call the chat API and return the reply text.

    Retries only on 429 (up to 3 retries, waiting BASE_DELAY * 2**n before retry n).
    Raises RuntimeError at once for 400, 401 and 404. With return_meta=True it returns
    (text, finish_reason, retries_used) instead of just the text.
    """
    live = os.environ.get("LLM_MODE", "").lower() == "live"
    if api_key is None:
        api_key = os.environ.get("LLM_API_KEY", "mock-key") if not live else os.environ["LLM_API_KEY"]
    target = url if url is not None else (LIVE_URL if live else mock_llm.URL)
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {"model": MODEL, "messages": messages,
               "temperature": temperature, "max_tokens": max_tokens}
    retries = 0
    while True:
        resp = _post(target, headers, payload)
        code = resp.status_code
        if code == 200:
            choice = resp.json()["choices"][0]
            if choice.get("finish_reason") == "length":
                print("note: reply was cut off (finish_reason = length)")
            text = choice["message"]["content"]
            return (text, choice.get("finish_reason"), retries) if return_meta else text
        if code == 429 and retries < 3:
            time.sleep(BASE_DELAY * 2 ** retries)
            retries += 1
            continue
        if code in (400, 401, 404):
            raise RuntimeError(f"LLM request failed with status {code}: {resp.text}")
        raise RuntimeError(f"LLM request failed with status {code} after {retries} retries: {resp.text}")