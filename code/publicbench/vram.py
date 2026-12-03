"""Sample NVIDIA board memory and VRAM attributed to a llama-server worker."""

import argparse
import csv
import json
from pathlib import Path
import signal
from statistics import median
import subprocess
from threading import Event
import time


GPU_COLUMNS = "index,uuid,name,memory.total,memory.used"
PROCESS_COLUMNS = "gpu_uuid,pid,used_gpu_memory"


def nvidia_smi(query):
    command = ["nvidia-smi", query, "--format=csv,noheader,nounits"]
    result = subprocess.run(command, capture_output=True, text=True, timeout=5, check=False)
    if result.returncode != 0:
        message = result.stderr.strip() or result.stdout.strip() or "no output"
        raise RuntimeError(f"{command[1]} exited {result.returncode}: {message}")
    rows = csv.reader(result.stdout.splitlines(), skipinitialspace=True)
    return [row for row in rows if row and not row[0].startswith("No running processes found")]


def mib(value):
    value = value.strip()
    if value.isdecimal():
        return int(value)
    return None


def target_pids(args):
    if args.pid_file is None:
        return sorted(set(args.pid or [])), None
    try:
        contents = args.pid_file.read_text()
    except FileNotFoundError:
        return [], None
    except OSError as exc:
        return [], str(exc)
    try:
        pids = [int(token) for token in contents.replace(",", " ").split()]
        if any(pid <= 0 for pid in pids):
            raise ValueError("PIDs must be positive")
    except ValueError as exc:
        return [], str(exc)
    return sorted(set(pids)), None


def memory_sample(pids, pid_error):
    start = time.time_ns()
    devices, processes, errors = [], [], {}
    try:
        for index, uuid, name, total, used in nvidia_smi(f"--query-gpu={GPU_COLUMNS}"):
            devices.append({"index": int(index), "uuid": uuid, "name": name,
                            "total_mib": mib(total), "global_used_mib": mib(used)})
        if not devices:
            raise RuntimeError("nvidia-smi reported no devices")
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        errors["gpu_query"] = str(exc)
        devices = []
    try:
        for uuid, pid, used in nvidia_smi(f"--query-compute-apps={PROCESS_COLUMNS}"):
            processes.append({"gpu_uuid": uuid, "pid": int(pid), "used_mib": mib(used)})
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        errors["process_query"] = str(exc)
        processes = []
    if pid_error:
        errors["pid_file"] = pid_error
    for device in devices:
        values = [item["used_mib"] for item in processes
                  if item["gpu_uuid"] == device["uuid"] and item["pid"] in pids]
        device["target_used_mib"] = (sum(values) if pids and "process_query" not in errors
                                     and all(value is not None for value in values) else None)
    ended = time.time_ns()
    return {"time_ns": (start + ended) // 2, "query_elapsed_ms": (ended - start) / 1e6,
            "target_pids": pids, "devices": devices, "processes": processes, "errors": errors}


def write_line(stream, record):
    stream.write(json.dumps(record, separators=(",", ":")) + "\n")


def sample(args):
    stopped = Event()

    def stop(_signal, _frame):
        stopped.set()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    started = time.monotonic()
    with args.output.open("x", buffering=1) as stream:
        while not stopped.is_set():
            cycle = time.monotonic()
            write_line(stream, memory_sample(*target_pids(args)))
            elapsed = time.monotonic() - started
            if args.duration is not None and elapsed >= args.duration:
                break
            delay = max(0.0, args.interval - (time.monotonic() - cycle))
            if args.duration is not None:
                delay = min(delay, max(0.0, args.duration - elapsed))
            stopped.wait(delay)


def mark(args):
    with args.output.open("a", buffering=1) as stream:
        write_line(stream, {"time_ns": time.time_ns(), "phase": args.phase})


def read_lines(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def stats(values):
    values = [value for value in values if value is not None]
    if not values:
        return {"samples": 0, "min_mib": None, "median_mib": None, "peak_mib": None}
    return {"samples": len(values), "min_mib": min(values), "median_mib": median(values),
            "peak_mib": max(values)}


def simultaneous_total(row, device_uuids, key):
    values = {device["uuid"]: device[key] for device in row["devices"]}
    if values.keys() != device_uuids or any(value is None for value in values.values()):
        return None
    return sum(values.values())


def summarize_phase(rows, inventory):
    uuids = set(inventory)
    per_device = {}
    for uuid, info in sorted(inventory.items(), key=lambda item: item[1]["index"]):
        devices = [device for row in rows for device in row["devices"] if device["uuid"] == uuid]
        per_device[uuid] = {**info, "global": stats([device["global_used_mib"] for device in devices]),
                            "target": stats([device["target_used_mib"] for device in devices])}
    return {
        "samples": len(rows),
        "samples_with_query_errors": sum(bool(row["errors"]) for row in rows),
        "target_pids": sorted({pid for row in rows for pid in row["target_pids"]}),
        "all_gpus_global": stats([simultaneous_total(row, uuids, "global_used_mib") for row in rows]),
        "all_gpus_target": stats([simultaneous_total(row, uuids, "target_used_mib") for row in rows]),
        "devices": per_device,
    }


def summarize(args):
    rows = sorted(read_lines(args.input), key=lambda row: row["time_ns"])
    if not rows:
        raise SystemExit("No VRAM samples found")
    inventory = {device["uuid"]: {key: device[key] for key in ("index", "name", "total_mib")}
                 for row in rows for device in row["devices"]}
    if not inventory:
        raise SystemExit(f"No NVIDIA GPU measurements found. First error: {rows[0]['errors']}")
    output = {"units": "MiB", "overall": summarize_phase(rows, inventory), "phases": []}
    if args.events:
        events = sorted(read_lines(args.events), key=lambda event: event["time_ns"])
        spans = [(rows[0]["time_ns"], "before_first_mark")] + [(event["time_ns"], event["phase"]) for event in events]
        for i, (start, phase) in enumerate(spans):
            end = spans[i + 1][0] if i + 1 < len(spans) else rows[-1]["time_ns"] + 1
            samples = [row for row in rows if start <= row["time_ns"] < end]
            if samples or i:
                output["phases"].append({"phase": phase, **summarize_phase(samples, inventory)})
    if args.json:
        print(json.dumps(output, indent=2))
        return
    print("Values are MiB. Combined peaks use simultaneous samples.")
    for group in [{"phase": "all samples", **output["overall"]}, *output["phases"]]:
        print(f"\n{group['phase']} ({group['samples']} samples, {group['samples_with_query_errors']} with query errors)")
        for device in group["devices"].values():
            print(f"  GPU {device['index']} {device['name']} ({device['total_mib']} MiB): "
                  f"{describe(device['target'], device['global'])}")
        print(f"  Both GPUs: {describe(group['all_gpus_target'], group['all_gpus_global'])}")


def describe(target, global_memory):
    def format_stats(summary):
        if not summary["samples"]:
            return "unavailable"
        return f"{summary['median_mib']:g} median, {summary['peak_mib']:g} peak"

    return f"target {format_stats(target)}; board {format_stats(global_memory)}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sampling = commands.add_parser("sample", help="Continuously sample board and target memory")
    sampling.add_argument("--output", type=Path, required=True, help="New JSONL file")
    sampling.add_argument("--interval", type=float, default=0.5, help="Target sample interval in seconds")
    sampling.add_argument("--duration", type=float, help="Optional sampling duration in seconds")
    pids = sampling.add_mutually_exclusive_group()
    pids.add_argument("--pid", type=int, action="append", help="Worker process ID; repeat to monitor multiple workers")
    pids.add_argument("--pid-file", type=Path, help="Text file containing the current target worker PID(s)")
    sampling.set_defaults(run=sample)
    marking = commands.add_parser("mark", help="Append a phase change marker")
    marking.add_argument("--output", type=Path, required=True, help="Event JSONL file")
    marking.add_argument("phase", help="Phase name, beginning immediately")
    marking.set_defaults(run=mark)
    summary = commands.add_parser("summarize", help="Summarize observed memory by GPU and phase")
    summary.add_argument("input", type=Path, help="JSONL file from the sampler")
    summary.add_argument("--events", type=Path, help="Event JSONL file from the marker")
    summary.add_argument("--json", action="store_true", help="Emit a machine-readable summary")
    summary.set_defaults(run=summarize)
    args = parser.parse_args()
    if args.command == "sample":
        if args.interval <= 0 or (args.duration is not None and args.duration <= 0):
            parser.error("The sampling interval and duration must be positive")
        if args.pid and min(args.pid) <= 0:
            parser.error("Worker process IDs must be positive")
    args.run(args)


if __name__ == "__main__":
    main()
