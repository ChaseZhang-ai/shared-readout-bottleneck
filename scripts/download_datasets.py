#!/usr/bin/env python3
"""Download the 5 public benchmark datasets directly on high-bandwidth host and verify SHA-256."""
import hashlib, json, urllib.request
from pathlib import Path

out = Path("data/raw")
out.mkdir(parents=True, exist_ok=True)

EXPECTED = {
    "gpqa_diamond.csv": "41d1213cd7a49986",
    "math500_test.jsonl": "35dc41080a368085",
    "mmlu_pro_test.parquet": "0e24a191921c2f45",
    "arc_challenge_test.parquet": "62f03257e737aed2",
    "gsm8k_test.parquet": "ee7b8da9e381df27",
}

def download(url: str, name: str):
    dest = out / name
    req = urllib.request.Request(url, headers={"User-Agent": "python"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    dest.write_bytes(data)
    h = hashlib.sha256(data).hexdigest()[:16]
    assert h == EXPECTED[name], f"SHA mismatch for {name}: {h} != {EXPECTED[name]}"
    print(f"OK {name}: {len(data):,} bytes sha256={h}")

download("https://huggingface.co/datasets/Wanfq/gpqa/resolve/main/gpqa_diamond.csv", "gpqa_diamond.csv")
download("https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl", "math500_test.jsonl")

for repo, subdir, fname in [
    ("TIGER-Lab/MMLU-Pro", "data", "mmlu_pro_test.parquet"),
    ("allenai/ai2_arc", "ARC-Challenge", "arc_challenge_test.parquet"),
    ("openai/gsm8k", "main", "gsm8k_test.parquet"),
]:
    tree = json.loads(urllib.request.urlopen(f"https://huggingface.co/api/datasets/{repo}/tree/main/{subdir}").read())
    for f in tree:
        if "test" in f["path"] and f["path"].endswith(".parquet"):
            download(f"https://huggingface.co/datasets/{repo}/resolve/main/{f['path']}", fname)
            break
