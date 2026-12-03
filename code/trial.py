"""Run a single GGUF trial against the frozen local evaluator."""

import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent
ENGINE = Path("/var/tmp/codex-qwen38-1000/runtime/system-cuda/llama-b12359/llama-server")


def wait_for_model(server, port, timeout=180):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"llama-server exited with code {server.returncode}")
        try:
            with urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as response:
                if json.load(response).get("status") == "ok":
                    return
        except (URLError, TimeoutError):
            pass
        time.sleep(1)
    raise TimeoutError("llama-server did not become healthy within 180 seconds")


def model_bytes(args):
    model_parts = [args.model]
    if args.ple:
        model_parts.append(args.ple)
    elif args.model.name.endswith("-00001-of-00002.gguf"):
        model_parts.append(args.model.with_name(args.model.name.replace("-00001-of-00002", "-00002-of-00002")))
    if args.lora:
        model_parts.append(args.lora)
    return sum(part.stat().st_size for part in model_parts)


def evaluation(args, directory):
    for suite in args.suite:
        output = directory / f"{suite}.json"
        if output.exists():
            if json.loads(output.read_bytes()).get("complete"):
                continue
            output.rename(output.with_name(f"{suite}.incomplete-{time.time_ns()}.json"))
        script = "evalplus_subset.py" if suite == "plus" else "eval.py"
        command = [sys.executable, str(ROOT / script), "--port", str(args.port), "--model", "subbit",
                   "--variant", args.name, "--output", str(output),
                   "--max-tokens", str(args.max_tokens), "--request-timeout", "90",
                   "--sandbox", args.sandbox, "--image", args.image]
        if suite != "plus":
            command += ["--suite", suite]
        if args.baseline:
            command += ["--baseline", str(args.baseline / f"{suite}.json")]
        if args.limit and suite != "plus":
            command += ["--limit", str(args.limit)]
        with (directory / f"{suite}.log").open("a") as log:
            for attempt in range(2):
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=1200)
                if output.is_file() or result.returncode == 0 or attempt == 1:
                    break
                time.sleep(2)
        if not output.is_file() or not json.loads(output.read_bytes()).get("complete"):
            raise RuntimeError(f"Evaluator did not finish (exit {result.returncode}); see {directory}/{suite}.log")


def run(args):
    if args.sandbox == "docker" and (ROOT / "docker-unavailable.flag").is_file():
        raise RuntimeError("The pinned Docker grading environment is temporarily unavailable")
    directory = args.output / args.name
    directory.mkdir(parents=True, exist_ok=True)
    model_file_size = model_bytes(args)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", args.port))
        args.port = probe.getsockname()[1]
    command = [str(args.engine), "-m", str(args.model), "--alias", "subbit", "--host", "127.0.0.1",
               "--port", str(args.port), "--ctx-size", "4096", "--parallel", "1", "--threads", "6",
               "--tensor-split", "19,23", "--load-mode", "mmap", "--lazy-mode", "on",
               "--cache-type-k", "f16", "--cache-type-v", "f16", "--jinja", "--reasoning-format", "deepseek",
               "--chat-template-kwargs", '{"enable_thinking":false}', "--temp", "0", "--seed", "42"]
    if args.ple:
        command += ["--ple", str(args.ple)]
    if args.lora:
        command += ["--lora-scaled", f"{args.lora}:1.0"]
    if args.cpu_moe:
        command += ["--n-cpu-moe", str(args.cpu_moe)]
    version = subprocess.run([str(args.engine), "--version"], capture_output=True, text=True, check=True)
    submitted = {
        "name": args.name, "command": command, "engine": (version.stdout + version.stderr).strip(),
        "model_file_bytes": model_file_size,
        "effective_bits_per_original_text_parameter": 8 * model_file_size / 176_943_899_520,
        "protocol": {"context": 4096, "temperature": 0, "thinking": False, "kv": "f16"},
    }
    (directory / "model.json").write_text(json.dumps(submitted, indent=2) + "\n")
    current = time.monotonic()
    with (directory / "server.log").open("a") as log:
        server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                  env={**os.environ, "CUDA_VISIBLE_DEVICES": "0,1"})
        try:
            wait_for_model(server, args.port)
            load_seconds = time.monotonic() - current
            print(f"{args.name}: model healthy after {load_seconds:.1f}s", flush=True)
            evaluation(args, directory)
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
    submitted["load_seconds"] = load_seconds
    submitted["trial_seconds"] = time.monotonic() - current
    (directory / "model.json").write_text(json.dumps(submitted, indent=2) + "\n")
    print(f"{args.name}: finished ({submitted['effective_bits_per_original_text_parameter']:.3f} BPW)", flush=True)


def stop(_signal, _frame):
    raise KeyboardInterrupt()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--ple", type=Path)
    parser.add_argument("--lora", type=Path)
    parser.add_argument("--engine", type=Path, default=ENGINE)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--suite", nargs="+", choices=("dev", "holdout", "plus"), default=["dev"])
    parser.add_argument("--port", type=int, default=0, help="0 allocates a fresh loopback port per trial")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--cpu-moe", type=int, default=0)
    parser.add_argument("--sandbox", choices=("docker", "bwrap"), default="docker")
    parser.add_argument("--image", default="python:3.11-slim")
    args = parser.parse_args()
    if not args.name or Path(args.name).name != args.name:
        parser.error("--name must be a single directory name")
    signal.signal(signal.SIGTERM, stop)
    run(args)


if __name__ == "__main__":
    main()
