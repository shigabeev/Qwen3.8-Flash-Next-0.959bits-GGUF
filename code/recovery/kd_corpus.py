"""Tokenize independent supervised continuations using the exact SC117 tokenizer."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess

from gguf import GGUFReader


SEPARATOR = "<|vision_pad|>"
MATH_SYSTEM = "Solve the math word problem. Show your work briefly, then on the final line write #### followed by the final numeric answer only, with no units."
CODE_SYSTEM = "You are a Python programming assistant. Implement the requested function to satisfy its docstring and examples. Return a single fenced python code block containing the entire function and any necessary imports and helpers. Do not include demo calls or input/output code."


def read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def encode_chat(system, prompt, reply):
    prefix = (f"<|im_start|>system\n{system}<|im_end|>\n"
              f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return prefix, reply + "<|im_end|>\n"


def tasks(math, code, n_math, n_code):
    math_rows = read_jsonl(math)
    code_rows = read_jsonl(code)
    if len(math_rows) != 7473:
        raise ValueError("Expected the full official 7,473-item GSM8K training split")
    picks = random.Random(217).sample(range(len(math_rows)), n_math)
    examples = []
    for index in picks:
        row = math_rows[index]
        reasoning = re.sub(r"<<[^<>]*>>", "", row["answer"])
        examples.append((f"GSM8K-train/{index}", encode_chat(MATH_SYSTEM, row["question"], reasoning)))
    clean = []
    for row in code_rows:
        if int(row["task_id"]) < 601 or len(row["code"]) > 3000:
            continue
        if not any(isinstance(node, ast.FunctionDef) for node in ast.walk(ast.parse(row["code"]))):
            continue
        prompt = "Implement the Python function.\n\n" + row["text"] + "\n\nExamples:\n" + "\n".join(row["test_list"][:2])
        solution = "```python\n" + row["code"].strip() + "\n```"
        clean.append((f"MBPP-train/{row['task_id']}", encode_chat(CODE_SYSTEM, prompt, solution)))
    examples.extend(random.Random(218).sample(clean, n_code))
    random.Random(219).shuffle(examples)
    return examples


def split_on(items, marker):
    current = []
    groups = []
    for token in items:
        if token == marker:
            groups.append(current)
            current = []
        else:
            current.append(token)
    return groups + [current]


def token_id(model, literal):
    field = GGUFReader(model).fields["tokenizer.ggml.tokens"]
    wanted = literal.encode()
    return next(i for i, part in enumerate(field.data) if field.parts[part].tobytes() == wanted)


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--gsm-train", type=Path, required=True)
    parser.add_argument("--mbpp", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--math-items", type=int, default=144)
    parser.add_argument("--code-items", type=int, default=112)
    args = parser.parse_args()
    examples = tasks(args.gsm_train, args.mbpp, args.math_items, args.code_items)
    segments = [text for _, pair in examples for text in pair]
    if any(SEPARATOR in text for text in segments):
        raise ValueError("One example already contains the document separator")
    args.output_dir.mkdir(parents=True)
    text = args.output_dir / "chat-source.txt"
    text.write_text(SEPARATOR.join(segments), encoding="utf-8")
    ids_path = args.output_dir / "tokenizer-output.json"
    with ids_path.open("w") as out, (args.output_dir / "tokenizer.log").open("w") as log:
        command = [str(args.tokenizer), "-m", str(args.model), "-f", str(text), "--ids", "--no-bos", "--no-escape"]
        subprocess.run(command, stdout=out, stderr=log, check=True, timeout=300)
    parts = split_on(json.loads(ids_path.read_text()), token_id(args.model, SEPARATOR))
    if len(parts) != len(segments):
        raise ValueError("Tokenized boundaries disagree with the source document count")
    records = []
    tokens = args.output_dir / "tokens.txt"
    with tokens.open("w") as out:
        for (identifier, _), prefix, target in zip(examples, parts[::2], parts[1::2], strict=True):
            if not prefix or not target:
                raise ValueError(f"Empty assistant prefix or target for {identifier}")
            if len(prefix) + len(target) > 1000:
                continue
            records.append({"id": identifier, "prefix_tokens": len(prefix), "target_tokens": len(target)})
            out.write(" ".join(map(str, (len(prefix), *prefix, *target))) + "\n")
    manifest = {
        "sequences": records, "tokens_sha256": checksum(tokens), "source_sha256": checksum(text),
        "gsm_train_sha256": checksum(args.gsm_train), "mbpp_sha256": checksum(args.mbpp),
        "assistant_targets": sum(row["target_tokens"] for row in records),
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{len(records)} tokenized train-source conversations, {manifest['assistant_targets']:,} assistant tokens", flush=True)


if __name__ == "__main__":
    main()
