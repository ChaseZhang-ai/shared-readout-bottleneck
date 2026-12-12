#!/usr/bin/env python3
"""Wave 2 Experiment: Cross-Scale Trace Transplantation (Qwen3-32B traces -> 0.6B/1.7B/4B/8B readout)
AND Cross-Architecture / Extended Baselines.

Tests whether positive source-selective attention routing bias (beta in {0, +2, +4, +6}) inside ONLY
the student model's 5% ARC-discovered shared readout bottleneck H_ans fixes unfaithful trace-ignoring
and improves accuracy when extracting answers from a strong teacher's (Qwen3-32B) <think> trace,
compared against unsteered readout (beta=0) and 5% random-head bias control (+4).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from formal_bottleneck import (
    load_jsonl,
    format_mcq_user,
    build_chat_prompt,
    get_choice_token_ids,
    build_layer_map,
    forward_with_edge_bias_batch,
)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--student-path", required=True)
    parser.add_argument("--student-name", required=True)
    parser.add_argument("--student-formal-dir", required=True)
    parser.add_argument("--teacher-traces", required=True)
    parser.add_argument("--data-dir", default="data/prepared")
    parser.add_argument("--out-path", required=True)
    args = parser.parse_args()

    t0 = time.time()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sdir = Path(args.student_formal_dir)
    mat = np.load(sdir / "discovery_matrices.npz")
    arc_ctr = mat["arc_ctr"]
    n_layers, n_heads = arc_ctr.shape
    total_heads = n_layers * n_heads
    k5 = max(4, int(round(0.05 * total_heads)))
    rank_desc = np.argsort(-arc_ctr.reshape(-1))
    h_ans_5 = {(int(i // n_heads), int(i % n_heads)) for i in rank_desc[:k5]}
    rng = np.random.default_rng(20261210)
    h_rand_5 = {(int(i // n_heads), int(i % n_heads)) for i in rng.choice(total_heads, size=k5, replace=False)}

    teacher_traces = json.loads(Path(args.teacher_traces).read_text(encoding="utf-8"))
    data_dir = Path(args.data_dir)
    splits = {
        "arc_test": load_jsonl(data_dir / "arc_challenge.jsonl")[150:400],
        "gpqa_test": load_jsonl(data_dir / "gpqa_diamond.jsonl")[60:],
        "mmlu_test": load_jsonl(data_dir / "mmlu_pro_1000.jsonl")[150:400],
    }

    tokenizer = AutoTokenizer.from_pretrained(args.student_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.student_path,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="eager",
        trust_remote_code=True,
    )
    model.eval()

    # Load teacher 32B baseline predictions from teacher's per_item_logs for exact agreement tracking!
    teacher_logs_fp = Path(args.teacher_traces).parent / "per_item_logs.json"
    teacher_preds_by_bench = {}
    if teacher_logs_fp.exists():
        tlogs = json.loads(teacher_logs_fp.read_text(encoding="utf-8"))["mcq"]
        for bn in splits:
            if bn in tlogs and "natural__baseline" in tlogs[bn]["conds"]:
                teacher_preds_by_bench[bn] = tlogs[bn]["conds"]["natural__baseline"]["pred"]

    out = {"student": args.student_name, "teacher": "Qwen3-32B", "benchmarks": {}}
    for bn, items in splits.items():
        trs = teacher_traces[bn]
        cids_l = [get_choice_token_ids(tokenizer, it["letters"]) for it in items]
        golds = [it["gold_idx"] for it in items]
        t_preds = teacher_preds_by_bench.get(bn)

        texts, spans = [], []
        for it, tr in zip(items, trs):
            pref = build_chat_prompt(tokenizer, format_mcq_user(it), enable_thinking=True)
            body = tr["body"]
            full = pref + body + "</think>\n\nFinal Answer: "
            texts.append(full)
            spans.append((len(tokenizer.encode(pref, add_special_tokens=False)), len(tokenizer.encode(pref + body, add_special_tokens=False))))

        conds = [
            ("baseline_beta0", {}),
            ("barc_beta+2_H5", build_layer_map(h_ans_5, +2.0)),
            ("barc_beta+4_H5", build_layer_map(h_ans_5, +4.0)),
            ("barc_beta+6_H5", build_layer_map(h_ans_5, +6.0)),
            ("barc_beta-4_H5", build_layer_map(h_ans_5, -4.0)),
            ("ctrl_beta+4_rand5", build_layer_map(h_rand_5, +4.0)),
        ]
        brep = {"n": len(items), "conds": {}, "per_item_preds": {}}
        for cname, lmap in conds:
            lgs = forward_with_edge_bias_batch(model, tokenizer, texts, [("all_post", 0)] * len(items), spans, lmap, cids_l)
            preds = [int(np.argmax(lg)) for lg in lgs]
            row = {"gold_acc": round(float(np.mean([int(preds[i] == golds[i]) for i in range(len(items))])), 4)}
            if t_preds is not None:
                row["teacher_match_rate"] = round(float(np.mean([int(preds[i] == t_preds[i]) for i in range(len(items))])), 4)
            brep["conds"][cname] = row
            brep["per_item_preds"][cname] = preds
        out["benchmarks"][bn] = brep
        print(
            f"[Transplant 32B->{args.student_name} {bn}] base={brep['conds']['baseline_beta0']} | "
            f"+4_H5={brep['conds']['barc_beta+4_H5']} | +4_rand={brep['conds']['ctrl_beta+4_rand5']}",
            flush=True,
        )

    out["elapsed_s"] = round(time.time() - t0, 2)
    Path(args.out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_path).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"=== TRANSPLANT DONE: 32B -> {args.student_name} in {out['elapsed_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
