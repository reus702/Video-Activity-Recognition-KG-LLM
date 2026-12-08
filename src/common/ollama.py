import json
from urllib.request import Request, urlopen


MODEL = "qwen3:4b-instruct-2507-q4_K_M"
OLLAMA = "http://127.0.0.1:11434"


def request(path, timeout, body=None):
    payload = None if body is None else json.dumps(body, allow_nan=False).encode("utf-8")
    query = Request(OLLAMA + path, data=payload, headers={"Content-Type": "application/json"})
    with urlopen(query, timeout=timeout) as response:
        return json.load(response)
