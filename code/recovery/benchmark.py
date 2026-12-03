"""Evaluate an under-budget proposal on the pinned Flash-Next public benchmarks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request


ROOT = Path(__file__).resolve().parent.parent
PUBLIC = ROOT / "publicbench"
sys.path.insert(0, str(PUBLIC))
from gpqa_forced import answer as choice_answer
from paired import metric_rows, paired_statistics


ORIGINAL_TEXT_ELEMENTS = 176943899520
CAP_BYTES = ORIGINAL_TEXT_ELEMENTS // 8
TASKS = (
    ("tasks-humanevalplus.jsonl", 24), ("tasks-gsm8k.jsonl", 24), ("gpqa_diamond.tasks.jsonl", 32),
)
MAIN_METRICS = ("humanevalplus", "gsm8k", "gpqa_diamond")


def load_jsonl(path):
    with path.open(encoding="utf-8", newline="\n") as source:
        return [json.loads(line) for line in source if line.strip()]


def screen_rows(rows, count):
    key = lambda row: sha256(("flash-next-kd-screen-v1:" + row["id"]).encode()).digest()
    chosen = {row["id"] for row in sorted(rows, key=key)[:count]}
    return [row for row in rows if row["id"] in chosen]


def suite(mode, run):
    manifests = []
    for filename, count in TASKS:
        original = PUBLIC / filename
        if mode == "screen":
            fixed = run / filename
            examples = screen_rows(load_jsonl(original), count)
            expected = "".join(json.dumps(row, separators=(",", ":"), ensure_ascii=False) + "\n" for row in examples)
            if fixed.exists() and fixed.read_text() != expected:
                raise ValueError(f"Screen prompts changed: {fixed}")
            fixed.write_text(expected)
            manifests.append(fixed)
        else:
            manifests.append(original)
    return manifests


def base_grades(role):
    path = PUBLIC / f"bench-{role}" / "grades.json"
    ordinary = json.loads(path.read_text())["tasks"]
    forced = json.loads((PUBLIC / "gpqa-forced" / role / "grades.json").read_text())["tasks"]
    return metric_rows({"tasks": [row for row in ordinary if row["suite"] != "gpqa_diamond"] + forced})


def compare(output, result, mode):
    candidate = metric_rows(result)
    screen_ids = {row["id"] for filename, count in TASKS for row in screen_rows(load_jsonl(PUBLIC / filename), count)}
    records = {}
    for role in ("reference", "candidate"):
        anchor = base_grades(role)
        records[role] = {}
        for suffix in (("", "-outside-screen") if mode == "full" else ("",)):
            metrics = {}
            for name, new in candidate.items():
                eligible = {key for key in new if not suffix or key not in screen_ids}
                left = {key: anchor[name][key] for key in sorted(eligible)}
                right = {key: new[key] for key in sorted(eligible)}
                metrics[name] = paired_statistics(left, right, reps=10000)
            records[role][f"metrics{suffix}"] = metrics
    quality = sum(result["summary"][metric]["accuracy"] for metric in MAIN_METRICS) / len(MAIN_METRICS)
    out = {"selection_quality": quality, "against_sc117": records["reference"], "against_e192": records["candidate"]}
    (output / "paired.json").write_text(json.dumps(out, indent=2) + "\n")
    for name, item in out["against_sc117"]["metrics"].items():
        print(f"{name}: {item['reference_passed']}/{item['n']} → {item['candidate_passed']}/{item['n']} "
              f"({item['delta_pct_points']:+.1f} pp)", flush=True)


def artifact(args):
    inputs = [args.model.resolve(strict=True)]
    if args.ple:
        inputs.append(args.ple.resolve(strict=True))
    elif args.model.name.endswith("-00001-of-00002.gguf"):
        peer = args.model.with_name(args.model.name.replace("-00001-of-00002", "-00002-of-00002"))
        inputs.append(peer.resolve(strict=True))
    if args.adapter:
        inputs.append(args.adapter.resolve(strict=True))
    items = [{"file": str(item), "bytes": item.stat().st_size} for item in inputs]
    total = sum(row["bytes"] for row in items)
    if total >= CAP_BYTES:
        raise ValueError(f"Requires {total:,} bytes, above the strict {CAP_BYTES:,}-byte budget")
    return {"files": items, "bytes": total, "effective_bpw": 8 * total / ORIGINAL_TEXT_ELEMENTS}


def request_settings(args, run, port, gpu=None):
    original = (PUBLIC / "bench-candidate/engine-argv.txt").read_text().splitlines()
    command = list(original)
    command[command.index("-m") + 1] = str(args.model.resolve())
    command[command.index("--port") + 1] = str(port)
    if gpu is not None:
        split = command.index("--tensor-split")
        del command[split:split + 2]
    if args.ple:
        command += ["--ple", str(args.ple.resolve())]
    if args.adapter:
        command += ["--lora-scaled", f"{args.adapter.resolve()}:{args.scale:g}"]
    (run / "engine-argv.txt").write_text("\n".join(command) + "\n")
    (run / "engine-env.json").write_text(json.dumps({"CUDA_VISIBLE_DEVICES": "0,1" if gpu is None else str(gpu)}) + "\n")
    return command


def wait_health(port, process, log):
    deadline = time.monotonic() + 200
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while time.monotonic() < deadline:
        if process.poll() is not None:
            tail = log.read_text(errors="replace").splitlines()[-16:]
            raise RuntimeError(f"llama.cpp exited with {process.returncode}: " + "\n".join(tail))
        try:
            with opener.open(f"http://127.0.0.1:{port}/health", timeout=2) as answer:
                if json.load(answer)["status"] == "ok":
                    return
        except OSError:
            time.sleep(1)
    raise TimeoutError("llama.cpp did not become ready")


def generate_choices(tasks, out, port):
    prompts = load_jsonl(tasks)
    records = load_jsonl(out) if out.is_file() else []
    done = {row["id"] for row in records}
    prompts = [row for row in prompts if row["id"] not in done]
    with out.open("a", buffering=1) as stream, ThreadPoolExecutor(4) as workers:
        results = workers.map(lambda row: choice_answer(row, port, "candidate"), prompts)
        for index, reply in enumerate(results, 1):
            stream.write(json.dumps(reply, ensure_ascii=False) + "\n")
            if index % 25 == 0 or index == len(prompts):
                print(f"GPQA forced choice {index}/{len(prompts)}", flush=True)


def decode(args, run, manifests, gpu=None):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    log = run / "engine.log"
    command = request_settings(args, run, port, gpu)
    with log.open("a") as stdout:
        server = subprocess.Popen(command, stdout=stdout, stderr=subprocess.STDOUT,
                                  env={**os.environ, "CUDA_VISIBLE_DEVICES": "0,1" if gpu is None else str(gpu)})
        try:
            wait_health(port, server, log)
            for task_path, basename in zip(manifests[:2], ("coding", "math"), strict=True):
                subprocess.run([sys.executable, "-u", str(PUBLIC / "generate.py"), "--port", str(port), "--model", "candidate",
                                "--workers", "4", "--tasks", str(task_path), "--output", str(run / f"{basename}.jsonl")], check=True)
            generate_choices(manifests[2], run / "forced.jsonl", port)
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


def decode_on_two_workers(args, run, manifests):
    jobs = []
    for gpu in range(2):
        folder = run / f"gpu{gpu}"
        folder.mkdir(exist_ok=True)
        manifest = []
        for source in manifests:
            target = folder / source.name
            rows = load_jsonl(source)[gpu::2]
            target.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
            manifest.append(target)
        jobs.append((folder, manifest, gpu))
    print("Evaluating the slow expert adapter with one independent four-slot worker per GPU", flush=True)
    def complete(directory, tasks):
        for key, manifest in zip(("coding", "math", "forced"), tasks, strict=True):
            output = directory / f"{key}.jsonl"
            if not output.is_file():
                return False
            observed = [row["id"] for row in load_jsonl(output)]
            expected = {row["id"] for row in load_jsonl(manifest)}
            if len(observed) != len(expected) or set(observed) != expected:
                return False
        return True

    with ThreadPoolExecutor(max_workers=2) as queue:
        active = [queue.submit(decode, args, directory, tasks, gpu)
                  for directory, tasks, gpu in jobs if not complete(directory, tasks)]
        for future in active:
            future.result()
    for basename in ("coding", "math", "forced"):
        (run / f"{basename}.jsonl").write_bytes(b"".join(
            (directory / f"{basename}.jsonl").read_bytes() for directory, _, _ in jobs
        ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--ple", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--mode", choices=("screen", "full"), default="screen")
    args = parser.parse_args()
    if Path(args.name).name != args.name:
        raise ValueError("Trial name must be a plain directory name")
    measured = artifact(args)
    run = Path(__file__).resolve().parent / "runs" / args.name / args.mode
    run.mkdir(parents=True, exist_ok=True)
    recipe = run / "artifact.json"
    measured["adapter_scale"] = args.scale if args.adapter else None
    if recipe.is_file() and json.loads(recipe.read_text()) != measured:
        raise ValueError("Trial resume would change the measured artifact")
    recipe.write_text(json.dumps(measured, indent=2) + "\n")
    manifests = suite(args.mode, run)
    print(f"{args.name}: {measured['bytes']:,} bytes, {measured['effective_bpw']:.6f} BPW", flush=True)
    output = run / "grades.json"
    if not output.is_file():
        if args.mode == "full" and args.name == "reap16-4head-recovery":
            decode_on_two_workers(args, run, manifests)
        else:
            decode(args, run, manifests)
        responses = run / "responses.jsonl"
        responses.write_bytes(b"".join((run / f"{name}.jsonl").read_bytes() for name in ("coding", "math", "forced")))
        subprocess.run([sys.executable, "-u", str(PUBLIC / "grade.py"), "--tasks", *map(str, manifests),
                        "--responses", str(responses), "--output", str(output)], check=True)
    outcome = json.loads(output.read_text())
    if not outcome["complete"]:
        raise ValueError("Missing tasks in comparison")
    compare(run, outcome, args.mode)


if __name__ == "__main__":
    main()
