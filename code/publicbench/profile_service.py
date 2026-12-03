"""Exercise a deployed llama.cpp router preset and measure its CUDA worker."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from threading import Event, Thread
import time
import urllib.error
import urllib.request

from vram import write_line


def systemd_main_pid():
    output = subprocess.check_output(["systemctl", "show", "-p", "MainPID", "--value", "qwen-auto.service"], text=True)
    pid = int(output.strip())
    if pid <= 1:
        raise RuntimeError("The inference router has no live MainPID")
    return pid


def find_worker(parent, alias):
    children = set()
    for children_path in Path(f"/proc/{parent}/task").glob("*/children"):
        try:
            children.update(children_path.read_text().split())
        except FileNotFoundError:
            continue
    for pid in children:
        try:
            args = Path(f"/proc/{pid}/cmdline").read_bytes().decode().strip("\0").split("\0")
        except FileNotFoundError:
            continue
        if "--alias" in args and args[args.index("--alias") + 1] == alias:
            return int(pid)
    return None


def run(args, directory):
    router = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = f"http://127.0.0.1:{args.port}"

    def rpc(path, payload=None, timeout=180):
        data = json.dumps(payload).encode() if payload is not None else None
        request = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
        try:
            with router.open(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            raise RuntimeError(f"{path}: HTTP {error.code}: {error.read(4096).decode(errors='replace')}") from error

    def status():
        return next(entry["status"]["value"] for entry in rpc("/v1/models", timeout=5)["data"] if entry["id"] == args.model)

    def mark(phase):
        with (directory / "events.jsonl").open("a") as stream:
            write_line(stream, {"time_ns": time.time_ns(), "phase": phase})

    parent_pid = args.router_pid or systemd_main_pid()
    if status() not in {"unloaded", "sleeping"}:
        raise RuntimeError(f"{args.model} is already in use")
    all_ready = rpc("/v1/models", timeout=5)["data"]
    if any(row["status"]["value"] not in {"unloaded", "sleeping"} for row in all_ready):
        raise RuntimeError("Another router model is currently in use")
    pidfile = directory / "worker.pid"
    samples = directory / "samples.jsonl"
    monitor = subprocess.Popen([sys.executable, str(Path(__file__).with_name("vram.py")), "sample",
                                "--output", str(samples), "--pid-file", str(pidfile), "--interval", "0.4"])
    stop_pid_watch = Event()

    def watch_pid():
        while not stop_pid_watch.wait(0.15):
            pid = find_worker(parent_pid, args.model)
            if pid:
                temporary = pidfile.with_suffix(".tmp")
                temporary.write_text(str(pid) + "\n")
                temporary.replace(pidfile)
                return

    watcher = Thread(target=watch_pid, daemon=True)
    watcher.start()
    try:
        mark("pre_load")
        time.sleep(2)
        mark("loading")
        started = time.monotonic()
        if not rpc("/models/load", {"model": args.model})["success"]:
            raise RuntimeError("Router rejected the model load")
        until = started + 220
        while status() != "loaded":
            if time.monotonic() > until:
                raise TimeoutError(f"{args.model} did not reach loaded state")
            time.sleep(0.5)
        load_seconds = time.monotonic() - started
        mark("loaded_idle")
        time.sleep(2.5)
        props = rpc(f"/props?model={args.model}")
        (directory / "props.json").write_text(json.dumps(props, indent=2) + "\n")
        mark("short_generation")
        prompt = "Reply with the words SUBBIT READY, exactly."
        smoke = rpc("/v1/chat/completions", {"model": args.model, "temperature": 0, "max_tokens": 40,
                                             "messages": [{"role": "user", "content": prompt}]})
        reply = smoke["choices"][0]["message"]["content"].strip()
        if reply.rstrip(".") != "SUBBIT READY":
            raise RuntimeError(f"Unexpected inference smoke test reply: {reply!r}")
        mark("long_generation")
        context = "".join(f"Ledger entry {row:05d}: {row % 31} spare bolts in one green container.\n"
                          for row in range(915))
        answer = rpc("/v1/chat/completions", {
            "model": args.model, "temperature": 0, "max_tokens": 256, "cache_prompt": False,
            "messages": [{"role": "user", "content": context + "\nWrite a short description of the above ledger."}],
        }, timeout=360)
        output = {"model": args.model, "engine_argv": next(
            entry["status"]["args"] for entry in rpc("/v1/models")["data"] if entry["id"] == args.model
        ), "load_seconds": load_seconds, "short": smoke, "long": answer}
        (directory / "profile.json").write_text(json.dumps(output, indent=2) + "\n")
        print(f"{args.model} loaded in {load_seconds:.1f}s, short smoke output {reply!r}, "
              f"long test prompt usage {answer.get('usage', {})}", flush=True)
        mark("post_generation")
        time.sleep(2)
    finally:
        stop_pid_watch.set()
        watcher.join(timeout=2)
        try:
            if status() in {"loaded", "sleeping", "loading"}:
                mark("unloading")
                rpc("/models/unload", {"model": args.model}, timeout=45)
                time.sleep(2)
        finally:
            if monitor.poll() is None:
                monitor.send_signal(signal.SIGTERM)
                monitor.wait(timeout=12)
            subprocess.run([sys.executable, str(Path(__file__).with_name("vram.py")), "summarize", str(samples),
                            "--events", str(directory / "events.jsonl"), "--json"],
                           stdout=(directory / "vram.json").open("w"), check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="flash-next-subbit")
    parser.add_argument("--port", type=int, default=18085)
    parser.add_argument("--router-pid", type=int, help="PID for a temporary standalone test router")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    run(args, args.output)


if __name__ == "__main__":
    main()
