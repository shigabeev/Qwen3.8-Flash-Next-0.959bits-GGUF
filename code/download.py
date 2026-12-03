"""Download pinned Flash-Next inputs and reuse byte-identical local shards."""

import hashlib
import json
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download


MODELS = {
    "coder": (
        "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF", "d1d94679ac2fecd5ebe7af7c32e532bf3ca9c469",
        [f"IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-0000{i}-of-00002.gguf" for i in (1, 2)],
    ),
    "q2": (
        "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF", "8f752f8ae475984833f74edf84d9e43c5d1eaf98",
        [f"Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-0000{i}-of-00002.gguf" for i in (1, 2)],
    ),
    "ninnix": (
        "Ninnix96/Qwen3.8-Flash-Next-GSQ-RCO-Coder-22GB-gguf", "8d5623a3b03b3400be954c1448a9fad8fc524b2c",
        [f"Qwen3.8-Flash-Next-GSQ-RCO-Coder-22GB-IQ2_XXS-0000{i}-of-00002.gguf" for i in (1, 2)],
    ),
    "reap": (
        "anik-jha/Qwen3.8-Flash-Next-24GB-GGUF", "5ac3f8a3d9fe74c2daeabceb4e0c67dee0de6003",
        ["Qwen3.8-Flash-Next-24GB-REAP25-UD-IQ4_XS.gguf",
         "recovery-adapter/Qwen3.8-Flash-Next-24GB-REAP25-adapter.gguf"],
    ),
}


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def known_files():
    known = {}
    base = Path("/var/tmp/codex-qwen38-1000")
    manifest = base / "model-SHA256SUMS"
    if manifest.is_file():
        for line in manifest.read_text().splitlines():
            digest, name = line.split(maxsplit=1)
            for location in (base / name.lstrip("*"), base / "models" / Path(name).name):
                if location.is_file():
                    known[digest] = location
                    break
    for manifest_path in Path("models").glob("*/download.json"):
        for file in json.loads(manifest_path.read_text())["files"]:
            candidate = Path(file["path"])
            if candidate.is_file():
                known[file["sha256"]] = candidate
    return known


def main():
    label = sys.argv[1]
    repo, revision, files = MODELS[label]
    root = Path("models") / label
    root.mkdir(parents=True, exist_ok=True)
    ready = root / "download.json"
    if ready.exists():
        print(f"Already staged {label}")
        return
    api = HfApi()
    info = api.model_info(repo, revision=revision, files_metadata=True, token=False, timeout=25)
    remote = {file.rfilename: file for file in info.siblings}
    known = known_files()
    print(f"{label} pinned to {repo}@{info.sha}", flush=True)
    manifest = []
    for file_number, filename in enumerate(files):
        expected = remote[filename]
        digest = expected.lfs.sha256
        if label == "ninnix" and file_number == 1:
            known.update(known_files())
        path = root / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file():
            reusable = known.get(digest)
            if reusable and reusable.stat().st_size == expected.size:
                path.symlink_to(reusable.resolve())
                print(f"Reused identical verified blob {path}", flush=True)
            else:
                print(f"Downloading {filename} ({expected.size:,} bytes)", flush=True)
                path = Path(hf_hub_download(repo, filename, revision=info.sha, local_dir=root, token=False))
        if path.stat().st_size != expected.size or sha256(path) != digest:
            raise ValueError(f"Size or SHA-256 mismatch for {path}")
        manifest.append({"path": str(path), "bytes": expected.size, "sha256": digest})
        print(f"Verified {path}", flush=True)
    temporary = ready.with_suffix(".tmp")
    temporary.write_text(json.dumps({"repo": repo, "revision": info.sha, "files": manifest}, indent=2) + "\n")
    os.replace(temporary, ready)


if __name__ == "__main__":
    main()
