"""Generate matched, resumable benchmark responses via a loopback llama.cpp API."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import time
import urllib.error
import urllib.request


TOKEN_LIMITS = {"humaneval": 768, "humaneval_plus": 768, "humaneval+": 768, "humanevalplus": 1024,
                "gsm8k": 448, "gpqa_diamond": 16}
SEED = 217
MAX_BYTES = 2 * 1024 * 1024


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def sample(record, port, model):
    limit = record.get("max_tokens", TOKEN_LIMITS[record["suite"]])
    messages = [{"role": "user", "content": record["prompt"]}]
    if record.get("system"):
        messages.insert(0, {"role": "system", "content": record["system"]})
    data = {
        "model": model, "messages": messages, "temperature": 0.0, "seed": SEED,
        "max_tokens": limit, "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(data).encode(), headers={"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    for attempt in range(3):
        started = time.monotonic()
        try:
            with opener.open(request, timeout=240) as response:
                raw = response.read(MAX_BYTES + 1)
            if len(raw) > MAX_BYTES:
                raise ValueError("The API response exceeded its byte cap")
            parsed = json.loads(raw)
            choice = parsed["choices"][0]
            message = choice["message"]
            return {
                "id": record["id"], "suite": record["suite"],
                "response": message.get("content") or "",
                "finish_reason": choice.get("finish_reason"),
                "reasoning_tokens_visible": len(message.get("reasoning_content") or ""),
                "usage": parsed.get("usage", {}), "timings": parsed.get("timings", {}),
                "wall_seconds": time.monotonic() - started,
            }
        except urllib.error.HTTPError as error:
            detail = error.read(4096).decode(errors="replace")
            if attempt == 2 or error.code < 500:
                raise RuntimeError(f"HTTP {error.code}, {record['id']}: {detail}") from error
        except (OSError, TimeoutError) as error:
            if attempt == 2:
                raise RuntimeError(f"Inference failed for {record['id']}: {error}") from error
        time.sleep(3 + 2 * attempt)
    raise AssertionError("Non-terminating retry")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.workers <= 16 or not 1 <= args.port <= 65535:
        parser.error("Invalid worker count or port")
    tasks = []
    hashes = {}
    for path in args.tasks:
        raw = path.read_bytes()
        hashes[path.name] = sha256(raw).hexdigest()
        tasks.extend(json.loads(line) for line in raw.splitlines() if line.strip())
    ids = {record["id"] for record in tasks}
    if len(ids) != len(tasks):
        raise ValueError("Duplicate benchmark IDs")
    for task in tasks:
        if task["suite"] not in TOKEN_LIMITS and "max_tokens" not in task:
            raise ValueError(f"No token cap for suite {task['suite']}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest = args.output.with_suffix(".protocol.json")
    protocol = {
        "input_sha256": hashes, "task_count": len(tasks), "driver_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "model": args.model, "temperature": 0.0, "seed": SEED, "thinking": False,
        "workers": args.workers, "token_limits": TOKEN_LIMITS,
    }
    if manifest.exists():
        if json.loads(manifest.read_text()) != protocol:
            raise ValueError("Resumed run would change its benchmark protocol")
    else:
        manifest.write_text(json.dumps(protocol, indent=2) + "\n")
    done = set()
    if args.output.exists():
        for line in args.output.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                name = record["id"]
                if name in done or name not in ids:
                    raise ValueError(f"Unexpected or duplicate saved response {name}")
                done.add(name)
    todo = [record for record in tasks if record["id"] not in done]
    print(f"{args.model}: {len(done)}/{len(tasks)} complete, running {len(todo)}", flush=True)
    with args.output.open("a", encoding="utf-8", buffering=1) as stream, ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(sample, record, args.port, args.model) for record in todo]
        try:
            for future in as_completed(futures):
                result = future.result()
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                done.add(result["id"])
                if len(done) % 20 == 0 or len(done) == len(tasks):
                    print(f"{args.model}: {len(done)}/{len(tasks)}", flush=True)
        except BaseException:
            for future in futures:
                future.cancel()
            raise


if __name__ == "__main__":
    main()
