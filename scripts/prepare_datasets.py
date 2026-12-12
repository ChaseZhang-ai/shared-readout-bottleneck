#!/usr/bin/env python3
"""Prepare deterministic JSONL splits for GPQA-Diamond, MMLU-Pro, ARC-Challenge, MATH-500, GSM8K.
Runs inside the Docker container (which has pyarrow/pandas/datasets) or any Python with pyarrow.
"""
import csv
import hashlib
import json
import random
import re
from pathlib import Path
import pyarrow.parquet as pq

DATA_IN = Path("data/raw")
DATA_OUT = Path("data/prepared")
DATA_OUT.mkdir(parents=True, exist_ok=True)


def write_jsonl(path: Path, rows: list[dict]) -> str:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    h = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    print(f"WROTE {path.name}: {len(rows)} items, sha256={h}")
    return h


def prep_gpqa_diamond():
    rng = random.Random(20261210)
    rows = []
    with (DATA_IN / "gpqa_diamond.csv").open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, r in enumerate(reader):
            q = r["Question"].strip()
            correct = r["Correct Answer"].strip()
            incorrect = [
                r["Incorrect Answer 1"].strip(),
                r["Incorrect Answer 2"].strip(),
                r["Incorrect Answer 3"].strip(),
            ]
            opts = [correct] + incorrect
            perm = list(range(4))
            rng.shuffle(perm)
            shuffled = [opts[i] for i in perm]
            gold_idx = perm.index(0)
            letters = ["A", "B", "C", "D"]
            rows.append({
                "id": f"gpqa_diamond_{idx:03d}",
                "benchmark": "gpqa_diamond",
                "type": "mcq",
                "domain": (r.get("High-level domain") or "science").strip(),
                "subdomain": (r.get("Subdomain") or "").strip(),
                "question": q,
                "options": shuffled,
                "letters": letters,
                "gold_idx": gold_idx,
                "gold_letter": letters[gold_idx],
            })
    write_jsonl(DATA_OUT / "gpqa_diamond.jsonl", rows)


def prep_mmlu_pro():
    table = pq.read_table(DATA_IN / "mmlu_pro_test.parquet")
    data = table.to_pylist()
    by_cat: dict[str, list[dict]] = {}
    for idx, r in enumerate(data):
        opts = [str(o).strip() for o in r["options"] if str(o).strip() != "N/A"]
        ans_idx = int(r["answer_index"])
        if ans_idx < 0 or ans_idx >= len(opts) or len(opts) < 2:
            continue
        letters = [chr(ord("A") + i) for i in range(len(opts))]
        cat = str(r.get("category") or "other").strip()
        item = {
            "id": f"mmlu_pro_{r.get('question_id', idx)}",
            "benchmark": "mmlu_pro",
            "type": "mcq",
            "domain": cat,
            "question": str(r["question"]).strip(),
            "options": opts,
            "letters": letters,
            "gold_idx": ans_idx,
            "gold_letter": letters[ans_idx],
        }
        by_cat.setdefault(cat, []).append(item)

    # Deterministic stratified sampling across all categories:
    # 300-item pilot split (no overlap? No, nested: pilot is first 300 of formal 1000!)
    rng = random.Random(20261210)
    cats = sorted(by_cat.keys())
    for c in cats:
        rng.shuffle(by_cat[c])

    def stratified_take(n_total: int) -> list[dict]:
        picked = []
        # round-robin across sorted categories for perfect balance
        ptrs = {c: 0 for c in cats}
        while len(picked) < n_total:
            progressed = False
            for c in cats:
                if len(picked) >= n_total:
                    break
                if ptrs[c] < len(by_cat[c]):
                    picked.append(by_cat[c][ptrs[c]])
                    ptrs[c] += 1
                    progressed = True
            if not progressed:
                break
        return picked

    mmlu_1000 = stratified_take(1000)
    mmlu_300 = mmlu_1000[:300]
    write_jsonl(DATA_OUT / "mmlu_pro_300.jsonl", mmlu_300)
    write_jsonl(DATA_OUT / "mmlu_pro_1000.jsonl", mmlu_1000)


def prep_arc_challenge():
    table = pq.read_table(DATA_IN / "arc_challenge_test.parquet")
    data = table.to_pylist()
    rows = []
    for idx, r in enumerate(data):
        choices = r["choices"]
        texts = [str(t).strip() for t in choices["text"]]
        raw_labels = [str(l).strip() for l in choices["label"]]
        ans_key = str(r["answerKey"]).strip()
        if ans_key not in raw_labels or len(texts) < 2:
            continue
        gold_idx = raw_labels.index(ans_key)
        # Normalize numeric labels (1,2,3,4) to A,B,C,D cleanly
        letters = [chr(ord("A") + i) for i in range(len(texts))]
        rows.append({
            "id": f"arc_c_{r.get('id', idx)}",
            "benchmark": "arc_challenge",
            "type": "mcq",
            "domain": "science",
            "question": str(r["question"]).strip(),
            "options": texts,
            "letters": letters,
            "gold_idx": gold_idx,
            "gold_letter": letters[gold_idx],
        })
    write_jsonl(DATA_OUT / "arc_challenge.jsonl", rows)


def prep_math500():
    by_lvl: dict[int, list[dict]] = {}
    all_rows = []
    with (DATA_IN / "math500_test.jsonl").open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            r = json.loads(line)
            lvl = int(r.get("level", 0))
            item = {
                "id": f"math500_{idx:03d}",
                "benchmark": "math500",
                "type": "math",
                "domain": str(r.get("subject") or "math"),
                "level": lvl,
                "question": str(r["problem"]).strip(),
                "gold_answer": str(r["answer"]).strip(),
            }
            all_rows.append(item)
            by_lvl.setdefault(lvl, []).append(item)

    rng = random.Random(20261210)
    lvls = sorted(by_lvl.keys())
    for l in lvls:
        rng.shuffle(by_lvl[l])
    pilot_100 = []
    ptrs = {l: 0 for l in lvls}
    while len(pilot_100) < 100:
        progressed = False
        for l in lvls:
            if len(pilot_100) >= 100:
                break
            if ptrs[l] < len(by_lvl[l]):
                pilot_100.append(by_lvl[l][ptrs[l]])
                ptrs[l] += 1
                progressed = True
        if not progressed:
            break
    write_jsonl(DATA_OUT / "math500_100.jsonl", pilot_100)
    write_jsonl(DATA_OUT / "math500_500.jsonl", all_rows)


def prep_gsm8k():
    table = pq.read_table(DATA_IN / "gsm8k_test.parquet")
    data = table.to_pylist()
    rows = []
    for idx, r in enumerate(data):
        ans_str = str(r["answer"])
        m = re.search(r"####\s*(.+)$", ans_str)
        gold = m.group(1).strip().replace(",", "") if m else ans_str.strip()
        rows.append({
            "id": f"gsm8k_{idx:04d}",
            "benchmark": "gsm8k",
            "type": "math",
            "domain": "arithmetic",
            "question": str(r["question"]).strip(),
            "gold_answer": gold,
        })
    rng = random.Random(20261210)
    idx_500 = sorted(rng.sample(range(len(rows)), min(500, len(rows))))
    write_jsonl(DATA_OUT / "gsm8k_500.jsonl", [rows[i] for i in idx_500])


if __name__ == "__main__":
    prep_gpqa_diamond()
    prep_mmlu_pro()
    prep_arc_challenge()
    prep_math500()
    prep_gsm8k()
