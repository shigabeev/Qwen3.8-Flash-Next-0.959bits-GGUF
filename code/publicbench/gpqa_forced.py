"""Run all GPQA Diamond prompts with llama.cpp constrained to one answer choice."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import urllib.request

from generate import NoRedirect, SEED
from gpqa import parse_answer


GRAMMAR = 'root ::= "Answer: " [ABCD]'


def answer(task, port, model):
    address = f"http://127.0.0.1:{port}/v1/chat/completions"
    body = {
        "model": model, "temperature": 0.0, "seed": SEED, "max_tokens": 8, "grammar": GRAMMAR,
        "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "system", "content": task["system"]}, {"role": "user", "content": task["prompt"]}],
    }
    request = urllib.request.Request(address, json.dumps(body).encode(), {"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    with opener.open(request, timeout=180) as reply:
        response = json.load(reply)
    choice = response["choices"][0]
    content = choice["message"]["content"]
    if content not in {"Answer: " + label for label in "ABCD"} or not parse_answer(content):
        raise RuntimeError(f"Unexpected grammar response for {task['id']}: {content!r}")
    return {"id": task["id"], "suite": task["suite"], "response": content,
            "finish_reason": choice["finish_reason"], "usage": response.get("usage", {})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    data = args.tasks.read_bytes()
    items = [json.loads(line) for line in data.splitlines() if line.strip()]
    if len(items) != 198 or any(row["suite"] != "gpqa_diamond" for row in items):
        raise ValueError("Expected all 198 GPQA Diamond items")
    protocol = {"tasks_sha256": sha256(data).hexdigest(), "driver_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
                "model": args.model, "temperature": 0.0, "seed": SEED, "max_tokens": 8, "grammar": GRAMMAR,
                "workers": args.workers, "thinking": False}
    args.output.with_suffix(".protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    with args.output.open("x", buffering=1) as output, ThreadPoolExecutor(args.workers) as pool:
        for index, response in enumerate(pool.map(lambda task: answer(task, args.port, args.model), items), 1):
            output.write(json.dumps(response, ensure_ascii=False) + "\n")
            if index % 50 == 0 or index == len(items):
                print(f"{args.model}: forced GPQA {index}/{len(items)}", flush=True)


if __name__ == "__main__":
    main()
