"""Download and verify the pinned exact-target teacher-trained recovery release."""
import hashlib
import json
import os
from pathlib import Path

from huggingface_hub import hf_hub_download


REPO = "anik-jha/Qwen3.8-Flash-Next-16GB-GGUF"
REVISION = "34541a95416402e67e5f066023e58fa60d5bc10a"
FILES = {
    "Qwen3.8-Flash-Next-16GB-REAP25-IQ2_XXS.gguf":
       (13045640480, "30985a6da954eb6419686d2fe70160c0f7123e3b1d63165899fa908f89ee1fa9"),
    "recovery-adapter/Qwen3.8-Flash-Next-16GB-REAP25-adapter.gguf":
       (1916951840, "5d059ee068c0e508dc887e5b35035f04394a933374d235f485f94b42839e25b9"),
}


def main():
    target = Path("recovery/models/reap16")
    manifest = target / "download.json"
    if manifest.is_file():
        return
    records = []
    for name, (size, checksum) in FILES.items():
        print(f"Downloading pinned {name} ({size:,} bytes)", flush=True)
        path = Path(hf_hub_download(REPO, name, revision=REVISION, local_dir=target, token=False))
        with path.open("rb") as data:
            digest = hashlib.file_digest(data, "sha256").hexdigest()
        if path.stat().st_size != size or checksum != digest:
            raise ValueError(f"Verified manifest differs for {path}")
        print(f"Verified {path}", flush=True)
        records.append({"path": str(path), "bytes": size, "sha256": checksum})
    pending = manifest.with_suffix(".pending")
    pending.write_text(json.dumps({"repo": REPO, "revision": REVISION, "files": records}, indent=2) + "\n")
    os.replace(pending, manifest)


if __name__ == "__main__":
    main()
