import mock_llm
from llm_client import call_llm

H = {"Content-Type": "application/json"}
ok = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}

# (a) 401 and 404
mock_llm.reset()
print("no auth header ->", mock_llm.post(mock_llm.URL, headers=H, json=ok).status_code)
mock_llm.reset()
print("wrong url      ->", mock_llm.post("https://example.com/x", headers={**H, "Authorization": "Bearer k"}, json=ok).status_code)

# (b) finish_reason length
mock_llm.reset()
_, fin, _ = call_llm([{"role": "user", "content": "hello"}], max_tokens=3, return_meta=True)
print("max_tokens=3 finish_reason ->", fin)

# (c) no memory
mock_llm.reset()
print("alone     ->", call_llm([{"role": "user", "content": "What is my name?"}]))
mock_llm.reset()
print("with turn ->", call_llm([{"role": "user", "content": "My name is Asha."},
                                {"role": "assistant", "content": "Nice to meet you, Asha."},
                                {"role": "user", "content": "What is my name?"}]))

# (d) 30 calls, 3 rate limits recovered, 33 posts
mock_llm.reset()
recovered = 0
for i in range(30):
    _, _, r = call_llm([{"role": "user", "content": f"call {i}"}], return_meta=True)
    recovered += r
print("rate limits recovered:", recovered, "| total posts:", mock_llm._state["calls"])