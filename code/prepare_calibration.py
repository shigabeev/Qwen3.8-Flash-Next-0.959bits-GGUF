"""Make a fixed coding and shell corpus distinct from the grading fixtures."""

import hashlib
import importlib.util
import json
from pathlib import Path
import sys


MODULES = ("argparse", "contextlib", "csv", "difflib", "fnmatch", "heapq", "pathlib", "textwrap")
SHELL_TEXT = """# Examples of shell data and project tasks
find src -type f -name '*.py' -print | sort
awk -F '\t' 'NR > 1 { sum[$2] += $3 } END { for (key in sum) print key, sum[key] }' report.tsv | sort
printf '%s\n' alpha beta alpha gamma | sort | uniq -c
LC_ALL=C sort -t, -k2,2n values.csv
sed -n '/begin summary/,/end summary/p' experiment.log
for item in inputs/*.csv; do basename "$item"; done
printf '%s\n' 'set up a temporary build directory and compare normalized artifacts'
printf '%s\n' 'read a small project and run its unit tests before proposing a change'
"""


parts, sources = [], {}
for module in MODULES:
    origin = Path(importlib.util.find_spec(module).origin)
    text = origin.read_text(encoding="utf-8")
    source = text.splitlines(keepends=True)
    indices = (len(source) // 5, len(source) // 2, 3 * len(source) // 4)
    sections = ["".join(source[index:index + 80]) for index in indices]
    entry = f"# Python standard library, {module}\n" + "\n\n".join(sections)
    parts.append(entry)
    sources[module] = hashlib.sha256(origin.read_bytes()).hexdigest()

interleaved = "\n\n".join(part + "\n\n" + SHELL_TEXT for part in parts)
Path("calibration.txt").write_text(interleaved, encoding="utf-8")
Path("calibration.json").write_text(json.dumps({
    "python": sys.version,
    "source_sha256": sources,
    "corpus_sha256": hashlib.sha256(interleaved.encode()).hexdigest(),
}, indent=2) + "\n")
