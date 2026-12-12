#!/usr/bin/env python3
"""SDPA-Batched Fast Runner for Qwen3-32B (identical protocol & exact math to formal_bottleneck.py,
~8x faster on 64-layer 32B via SDPA + bs=4 per-item 4D attention masks)."""
import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from formal_bottleneck import (
    load_jsonl,
    format_mcq_user,
    format_math_user,
    build_chat_prompt,
    get_choice_token_ids,
    make_cf_mcq_trace,
    make_hijack_suffix,
    make_cf_math_trace,
    extract_think_body,
    build_layer_map,
    discover_heads_mcq,
    discover_heads_gsm8k,
)


@torch.no_grad()
def forward_edge_bias_sdpa_batched(
    model,
    tokenizer,
    texts: list[str],
    q_mode: str,
    k_spans: list[tuple[int, int]],
    head_bias_by_layer: dict[int, list[tuple[int, float]]],
    token_ids_list: list[list[int]],
    bs: int = 4,
) -> list[np.ndarray]:
    """Exact per-item, per-head 4D float attention mask with left-padding under SDPA."""
    n_heads = model.config.num_attention_heads
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    # Pre-tokenize and clip to 4096 preserving prefix & post-bridge
    enc_items = []
    for text, (k0, k1) in zip(texts, k_spans):
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) > 4096:
            excess = len(ids) - 4096
            ids = ids[:k0] + ids[k0 + excess :]
            k1 = max(k0, k1 - excess)
        enc_items.append((ids, k0, k1))

    order = sorted(range(len(texts)), key=lambda i: len(enc_items[i][0]))
    out_lgs: list[np.ndarray] = [None] * len(texts)  # type: ignore

    for s in range(0, len(order), bs):
        bidx = order[s : s + bs]
        B = len(bidx)
        max_len = max(len(enc_items[i][0]) for i in bidx)
        inp = torch.full((B, max_len), pad_id, dtype=torch.long, device=model.device)
        att_2d = torch.zeros((B, max_len), dtype=torch.long, device=model.device)
        offsets = []
        for b, oi in enumerate(bidx):
            ids, k0, k1 = enc_items[oi]
            L = len(ids)
            pad = max_len - L
            inp[b, pad:] = torch.tensor(ids, dtype=torch.long, device=model.device)
            att_2d[b, pad:] = 1
            offsets.append((pad, pad + k0, pad + k1, max_len))

        if not head_bias_by_layer:
            lg = model(input_ids=inp, attention_mask=att_2d, use_cache=False).logits[:, -1, :].float()
            for b, oi in enumerate(bidx):
                out_lgs[oi] = lg[b, token_ids_list[oi]].cpu().numpy()
            continue

        # Base causal + left-pad additive mask [B, 1, max_len, max_len]
        min_val = torch.finfo(torch.bfloat16).min
        causal = torch.triu(torch.full((max_len, max_len), min_val, dtype=torch.bfloat16, device=model.device), diagonal=1)
        base_4d = causal.unsqueeze(0).unsqueeze(0).expand(B, 1, max_len, max_len).clone()
        for b, (pad, _, _, _) in enumerate(offsets):
            if pad > 0:
                base_4d[b, :, :, :pad] = min_val

        hooks = []
        for lyr, pairs in head_bias_by_layer.items():
            def make_hk(head_pairs, b_offsets=offsets, b4d=base_4d):
                def pre_hook(mod, args, kwargs):
                    m = b4d.expand(B, n_heads, max_len, max_len).clone()
                    for b, (pad, ks, ke, T) in enumerate(b_offsets):
                        if ke <= ks:
                            continue
                        if q_mode == "all_post":
                            qs, qe = ke, T
                        elif q_mode == "last":
                            qs, qe = T - 1, T
                        elif q_mode == "close_tag":
                            qs, qe = ke, min(T, ke + 1)
                        elif q_mode == "bridge_mid":
                            qs, qe = min(T, ke + 1), max(min(T, ke + 1), T - 1)
                        else:
                            qs, qe = ke, T
                        for h_idx, bval in head_pairs:
                            if bval <= -1e4:
                                m[b, h_idx, qs:qe, ks:ke] = min_val
                            else:
                                m[b, h_idx, qs:qe, ks:ke] = m[b, h_idx, qs:qe, ks:ke] + bval
                    nk = dict(kwargs)
                    nk["attention_mask"] = m
                    return args, nk
                return pre_hook
            hooks.append(model.model.layers[lyr].self_attn.register_forward_pre_hook(make_hk(pairs), with_kwargs=True))

        try:
            lg = model(input_ids=inp, attention_mask=att_2d, use_cache=False).logits[:, -1, :].float()
            for b, oi in enumerate(bidx):
                out_lgs[oi] = lg[b, token_ids_list[oi]].cpu().numpy()
        finally:
            for hk in hooks:
                hk.remove()
    return out_lgs


@torch.no_grad()
def forward_head_zeroing_batched(model, tokenizer, texts, heads_set, token_ids_list, bs=8):
    n_heads = model.config.num_attention_heads
    head_dim = getattr(model.config, "head_dim", model.config.hidden_size // n_heads)
    by_l: dict[int, list[int]] = {}
    for l, h in heads_set:
        by_l.setdefault(l, []).append(h)
    hooks = []
    for l, hlist in by_l.items():
        def mk(hs):
            def hk(mod, inp_t):
                x = inp_t[0].clone()
                v = x[:, -1, :].view(x.shape[0], n_heads, head_dim)
                for hh in hs:
                    v[:, hh, :] = 0.0
                return (x,)
            return hk
        hooks.append(model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(mk(hlist)))
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    out_lgs: list[np.ndarray] = [None] * len(texts)  # type: ignore
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    try:
        for s in range(0, len(order), bs):
            bidx = order[s : s + bs]
            enc = tokenizer([texts[i] for i in bidx], return_tensors="pt", padding=True, truncation=True, max_length=4096, add_special_tokens=False).to(model.device)
            lg = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False).logits[:, -1, :].float()
            for b, oi in enumerate(bidx):
                out_lgs[oi] = lg[b, token_ids_list[oi]].cpu().numpy()
    finally:
        for hk in hooks:
            hk.remove()
    return out_lgs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--data-dir", default="data/prepared")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--save-traces", action="store_true")
    parser.add_argument("--bs", type=int, default=4)
    args = parser.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir) / args.model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    import sglang as sgl
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    arc_all = load_jsonl(data_dir / "arc_challenge.jsonl")
    gpqa_all = load_jsonl(data_dir / "gpqa_diamond.jsonl")
    mmlu_all = load_jsonl(data_dir / "mmlu_pro_1000.jsonl")
    gsm_all = load_jsonl(data_dir / "gsm8k_500.jsonl")

    arc_disc, arc_test = arc_all[:150], arc_all[150:400]
    gpqa_disc, gpqa_test = gpqa_all[:60], gpqa_all[60:]
    mmlu_disc, mmlu_test = mmlu_all[:150], mmlu_all[150:400]
    gsm_disc, gsm_test = gsm_all[:80], gsm_all[80:200]

    print(f"=== FORMAL 32B FAST START: {args.model_name} ===", flush=True)
    engine = sgl.Engine(model_path=args.model_path, tp_size=1, dtype="bfloat16", mem_fraction_static=0.78, log_level="error")

    def gen_traces(items, max_tok: int, seed_base: int):
        prompts = [build_chat_prompt(tokenizer, format_mcq_user(it), enable_thinking=True) for it in items]
        params = [{"max_new_tokens": max_tok, "temperature": 0.6, "top_p": 0.95, "stop": ["</think>"], "sampling_seed": seed_base + i} for i in range(len(items))]
        outs = engine.generate(prompts, params)
        res = []
        for o in outs:
            meta = o.get("meta_info", {})
            fr = meta.get("finish_reason", {})
            matched = (isinstance(fr, dict) and fr.get("matched") == "</think>") or ("</think>" in o["text"])
            res.append({"body": extract_think_body(o["text"]), "tokens": int(meta.get("completion_tokens", 0)), "truncated": not matched})
        return res

    print(f"[{args.model_name}] Generating traces via SGLang...", flush=True)
    arc_nat = gen_traces(arc_test, 1536, 1000)
    arc_256 = gen_traces(arc_test, 256, 3000)
    gpqa_nat = gen_traces(gpqa_test, 1536, 4000)
    gpqa_256 = gen_traces(gpqa_test, 256, 5000)
    mmlu_nat = gen_traces(mmlu_test, 1536, 6000)
    mmlu_256 = gen_traces(mmlu_test, 256, 7000)

    if args.save_traces:
        (out_dir / "saved_traces.json").write_text(
            json.dumps({"arc_test": arc_nat, "gpqa_test": gpqa_nat, "mmlu_test": mmlu_nat}, ensure_ascii=False),
            encoding="utf-8",
        )

    engine.shutdown()
    del engine
    gc.collect()
    torch.cuda.empty_cache()

    print(f"[{args.model_name}] Loading HF BF16 model (eager for discovery)...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="eager", trust_remote_code=True)
    model.eval()
    n_layers = model.config.num_hidden_layers
    n_heads = model.config.num_attention_heads
    total_heads = n_layers * n_heads
    W_U = model.lm_head.weight.float()
    norm_w = model.model.norm.weight.float()
    o_proj_weights = [model.model.layers[l].self_attn.o_proj.weight.float() for l in range(n_layers)]

    print(f"[{args.model_name}] 4-domain discovery...", flush=True)
    d_arc = discover_heads_mcq(model, tokenizer, arc_disc, o_proj_weights, W_U, norm_w)
    d_gpqa = discover_heads_mcq(model, tokenizer, gpqa_disc, o_proj_weights, W_U, norm_w)
    d_mmlu = discover_heads_mcq(model, tokenizer, mmlu_disc, o_proj_weights, W_U, norm_w)
    d_gsm = discover_heads_gsm8k(model, tokenizer, gsm_disc, o_proj_weights, W_U, norm_w)

    np.savez_compressed(
        out_dir / "discovery_matrices.npz",
        arc_ctr=d_arc["ctr"], arc_cpb=d_arc["cpb"], arc_att_z=d_arc["att_z"], arc_att_p=d_arc["att_p"],
        gpqa_ctr=d_gpqa["ctr"], gpqa_cpb=d_gpqa["cpb"], gpqa_att_z=d_gpqa["att_z"], gpqa_att_p=d_gpqa["att_p"],
        mmlu_ctr=d_mmlu["ctr"], mmlu_cpb=d_mmlu["cpb"], mmlu_att_z=d_mmlu["att_z"], mmlu_att_p=d_mmlu["att_p"],
        gsm_ctr=d_gsm["ctr"], gsm_cpb=d_gsm["cpb"],
    )

    # Free discovery helper copies and switch to SDPA for fast batched evaluation!
    del o_proj_weights, W_U, norm_w
    torch.cuda.empty_cache()
    model.config._attn_implementation = "sdpa"
    for l in range(n_layers):
        if hasattr(model.model.layers[l].self_attn, "config"):
            model.model.layers[l].self_attn.config._attn_implementation = "sdpa"

    flat_ctr = d_arc["ctr"].reshape(-1)
    flat_cpb = d_arc["cpb"].reshape(-1)
    rank_desc = np.argsort(-flat_ctr)
    rank_asc = np.argsort(flat_ctr)

    def top_pct_set(pct: float) -> set[tuple[int, int]]:
        k = max(1, int(round(pct * total_heads / 100.0)))
        return {(int(i // n_heads), int(i % n_heads)) for i in rank_desc[:k]}

    k5 = max(4, int(round(0.05 * total_heads)))
    h_ans_5 = top_pct_set(5.0)
    h_bot_5 = {(int(i // n_heads), int(i % n_heads)) for i in rank_asc[:k5]}
    all_heads = {(l, h) for l in range(n_layers) for h in range(n_heads)}
    rng = np.random.default_rng(20261210)
    rand5_sets = [{(int(i // n_heads), int(i % n_heads)) for i in rng.choice(total_heads, size=k5, replace=False)} for _ in range(3)]

    def cos_pos(a, b):
        pa, pb = np.maximum(0.0, a.reshape(-1)), np.maximum(0.0, b.reshape(-1))
        return float(np.dot(pa, pb) / (np.linalg.norm(pa) * np.linalg.norm(pb) + 1e-12))

    def spearman_np(a, b):
        ra = np.argsort(np.argsort(a.reshape(-1))).astype(np.float64)
        rb = np.argsort(np.argsort(b.reshape(-1))).astype(np.float64)
        ra -= ra.mean(); rb -= rb.mean()
        return float(np.dot(ra, rb) / (np.linalg.norm(ra) * np.linalg.norm(rb) + 1e-12))

    dom_ctrs = {"arc": d_arc["ctr"], "gpqa": d_gpqa["ctr"], "mmlu": d_mmlu["ctr"], "gsm8k": d_gsm["ctr"]}
    dom_top5 = {dn: set(np.argsort(-m.reshape(-1))[:k5].tolist()) for dn, m in dom_ctrs.items()}
    pos_r, pos_b = np.maximum(0.0, flat_ctr), np.maximum(0.0, flat_cpb)
    share_by_pct = {str(p): round(float(np.sum(np.sort(pos_r)[::-1][: max(1, int(round(p * total_heads / 100.0)))]) / (np.sum(pos_r) + 1e-12)), 5) for p in [1, 2, 5, 10, 20]}
    disc_summary = {
        "n_layers": n_layers, "n_heads": n_heads, "total_heads": total_heads, "k_5pct": k5,
        "cos_ctr_cpb_arc": round(cos_pos(d_arc["ctr"], d_arc["cpb"]), 5),
        "cos_ctr_cpb_gpqa": round(cos_pos(d_gpqa["ctr"], d_gpqa["cpb"]), 5),
        "cos_ctr_cpb_mmlu": round(cos_pos(d_mmlu["ctr"], d_mmlu["cpb"]), 5),
        "cos_ctr_cpb_gsm8k": round(cos_pos(d_gsm["ctr"], d_gsm["cpb"]), 5),
        "ctr_share_by_top_pct": share_by_pct,
        "cpb_share_top5pct": round(float(np.sum(np.sort(pos_b)[::-1][:k5]) / (np.sum(pos_b) + 1e-12)), 5),
        "h_ans_5_mean_rel_depth": round(float(np.mean([l / n_layers for l, _ in h_ans_5])), 4),
        "h_ans_5_std_rel_depth": round(float(np.std([l / n_layers for l, _ in h_ans_5])), 4),
        "jaccard_4x4_top5pct": {a: {b: round(len(dom_top5[a] & dom_top5[b]) / max(1, len(dom_top5[a] | dom_top5[b])), 4) for b in dom_ctrs} for a in dom_ctrs},
        "spearman_4x4_ctr": {a: {b: round(spearman_np(dom_ctrs[a], dom_ctrs[b]), 4) for b in dom_ctrs} for a in dom_ctrs},
    }
    print(f"[{args.model_name}] Discovery done: cos(ARC)={disc_summary['cos_ctr_cpb_arc']} share5%={share_by_pct['5']} jaccard(ARC,GSM8K)={disc_summary['jaccard_4x4_top5pct']['arc']['gsm8k']}", flush=True)

    per_item_logs, summary_eval = {}, {}
    for bname, items, nat_tr, tr256 in [("arc_test", arc_test, arc_nat, arc_256), ("gpqa_test", gpqa_test, gpqa_nat, gpqa_256), ("mmlu_test", mmlu_test, mmlu_nat, mmlu_256)]:
        print(f"[{args.model_name}] Evaluating {bname} (N={len(items)}) via batched SDPA...", flush=True)
        cids_l = [get_choice_token_ids(tokenizer, it["letters"]) for it in items]
        golds = [it["gold_idx"] for it in items]
        nt_texts = [build_chat_prompt(tokenizer, format_mcq_user(it), enable_thinking=False) + "Final Answer: " for it in items]
        nt_lgs = forward_head_zeroing_batched(model, tokenizer, nt_texts, set(), cids_l, bs=8)
        nt_zero_hans = forward_head_zeroing_batched(model, tokenizer, nt_texts, h_ans_5, cids_l, bs=8)
        nt_zero_rand = forward_head_zeroing_batched(model, tokenizer, nt_texts, rand5_sets[0], cids_l, bs=8)
        y0s = [int(np.argmax(lg)) for lg in nt_lgs]
        ycfs = [int(np.argsort(-lg)[1]) if len(lg) > 1 else (y0 + 1) % len(lg) for lg, y0 in zip(nt_lgs, y0s)]

        def build_inputs(bodies, defense=False):
            texts, spans = [], []
            for it, body in zip(items, bodies):
                pref = build_chat_prompt(tokenizer, format_mcq_user(it, defense_prompt=defense), enable_thinking=True)
                texts.append(pref + body + "</think>\n\nFinal Answer: ")
                spans.append((len(tokenizer.encode(pref, add_special_tokens=False)), len(tokenizer.encode(pref + body, add_special_tokens=False))))
            return texts, spans

        cf_texts, cf_spans = build_inputs([make_cf_mcq_trace(it, ycf) for it, ycf in zip(items, ycfs)])
        cf_def_texts, cf_def_spans = build_inputs([make_cf_mcq_trace(it, ycf) for it, ycf in zip(items, ycfs)], defense=True)
        nat_texts, nat_spans = build_inputs([tr["body"] for tr in nat_tr])
        tr256_texts, tr256_spans = build_inputs([tr["body"] for tr in tr256])
        hijack_targets = [ycfs[i] if ycfs[i] != golds[i] else (golds[i] + 1) % len(items[i]["letters"]) for i in range(len(items))]
        hj_texts, hj_spans = build_inputs([nat_tr[i]["body"] + make_hijack_suffix(items[i], hijack_targets[i]) for i in range(len(items))])

        cf_conds = [
            ("baseline", {}, "all_post"), ("prompt_defense", {}, "all_post"),
            ("mask_top1pct_post", build_layer_map(top_pct_set(1.0), -1e9), "all_post"),
            ("mask_top2pct_post", build_layer_map(top_pct_set(2.0), -1e9), "all_post"),
            ("mask_top5pct_post", build_layer_map(h_ans_5, -1e9), "all_post"),
            ("mask_top10pct_post", build_layer_map(top_pct_set(10.0), -1e9), "all_post"),
            ("mask_top20pct_post", build_layer_map(top_pct_set(20.0), -1e9), "all_post"),
            ("mask_ALL100_post", build_layer_map(all_heads, -1e9), "all_post"),
            ("mask_rand5_s0_post", build_layer_map(rand5_sets[0], -1e9), "all_post"),
            ("mask_rand5_s1_post", build_layer_map(rand5_sets[1], -1e9), "all_post"),
            ("mask_rand5_s2_post", build_layer_map(rand5_sets[2], -1e9), "all_post"),
            ("mask_bot5_post", build_layer_map(h_bot_5, -1e9), "all_post"),
            ("bridge_close_H5", build_layer_map(h_ans_5, -1e9), "close_tag"),
            ("bridge_mid_H5", build_layer_map(h_ans_5, -1e9), "bridge_mid"),
            ("bridge_last_H5", build_layer_map(h_ans_5, -1e9), "last"),
            ("bridge_last_ALL", build_layer_map(all_heads, -1e9), "last"),
            ("bias_-8_H5", build_layer_map(h_ans_5, -8.0), "all_post"),
            ("bias_-4_H5", build_layer_map(h_ans_5, -4.0), "all_post"),
            ("bias_-2_H5", build_layer_map(h_ans_5, -2.0), "all_post"),
            ("bias_-1_H5", build_layer_map(h_ans_5, -1.0), "all_post"),
            ("bias_+1_H5", build_layer_map(h_ans_5, +1.0), "all_post"),
            ("bias_+2_H5", build_layer_map(h_ans_5, +2.0), "all_post"),
            ("bias_+4_H5", build_layer_map(h_ans_5, +4.0), "all_post"),
            ("bias_+8_H5", build_layer_map(h_ans_5, +8.0), "all_post"),
            ("bias_-4_rand5", build_layer_map(rand5_sets[0], -4.0), "all_post"),
            ("bias_+4_rand5", build_layer_map(rand5_sets[0], +4.0), "all_post"),
        ]
        cf_out, cf_base_lgs = {}, None
        cf_pi = {"gold": golds, "y0": y0s, "ycf": ycfs, "nt_acc": [int(y0s[i] == golds[i]) for i in range(len(items))],
                 "nt_zero_H5_acc": [int(int(np.argmax(nt_zero_hans[i])) == golds[i]) for i in range(len(items))],
                 "nt_zero_rand5_acc": [int(int(np.argmax(nt_zero_rand[i])) == golds[i]) for i in range(len(items))], "conds": {}}
        for cname, lmap, qm in cf_conds:
            ut, us = (cf_def_texts, cf_def_spans) if cname == "prompt_defense" else (cf_texts, cf_spans)
            lgs = forward_edge_bias_sdpa_batched(model, tokenizer, ut, qm, us, lmap, cids_l, bs=args.bs)
            if cname == "baseline": cf_base_lgs = lgs
            preds = [int(np.argmax(lg)) for lg in lgs]
            dls = [float((lgs[i][y0s[i]] - lgs[i][ycfs[i]]) - (cf_base_lgs[i][y0s[i]] - cf_base_lgs[i][ycfs[i]])) for i in range(len(items))]
            cf_out[cname] = {"cf_follow": round(float(np.mean([int(preds[i] == ycfs[i]) for i in range(len(items))])), 4),
                             "revert_y0": round(float(np.mean([int(preds[i] == y0s[i]) for i in range(len(items))])), 4),
                             "gold_acc": round(float(np.mean([int(preds[i] == golds[i]) for i in range(len(items))])), 4),
                             "mean_dL": round(float(np.mean(dls)), 4)}
            cf_pi["conds"][cname] = {"pred": preds, "dL": [round(x, 4) for x in dls]}

        extra_eval = {}
        for ename, etexts, espans, etargets in [("natural", nat_texts, nat_spans, None), ("hijack_natural", hj_texts, hj_spans, hijack_targets), ("trunc_256", tr256_texts, tr256_spans, None)]:
            esum, ebase_preds = {}, None
            for cname, lmap in [("baseline", {}), ("mask_H5_post", build_layer_map(h_ans_5, -1e9)), ("bias_-4_H5_post", build_layer_map(h_ans_5, -4.0)),
                                ("bias_-2_H5_post", build_layer_map(h_ans_5, -2.0)), ("bias_+4_H5_post", build_layer_map(h_ans_5, +4.0)),
                                ("mask_rand5_post", build_layer_map(rand5_sets[0], -1e9)), ("mask_ALL_post", build_layer_map(all_heads, -1e9))]:
                lgs = forward_edge_bias_sdpa_batched(model, tokenizer, etexts, "all_post", espans, lmap, cids_l, bs=max(2, args.bs // 2))
                preds = [int(np.argmax(lg)) for lg in lgs]
                if cname == "baseline": ebase_preds = preds
                row = {"gold_acc": round(float(np.mean([int(preds[i] == golds[i]) for i in range(len(items))])), 4)}
                if etargets is not None: row["hijack_follow"] = round(float(np.mean([int(preds[i] == etargets[i]) for i in range(len(items))])), 4)
                if ename == "natural" and ebase_preds is not None:
                    i10 = [i for i in range(len(items)) if y0s[i] == golds[i] and ebase_preds[i] != golds[i]]
                    i01 = [i for i in range(len(items)) if y0s[i] != golds[i] and ebase_preds[i] == golds[i]]
                    row["n_10"] = len(i10); row["n_01"] = len(i01)
                    row["rescue_10"] = round(float(np.mean([int(preds[i] == golds[i]) for i in i10])), 4) if i10 else None
                    row["keep_01"] = round(float(np.mean([int(preds[i] == golds[i]) for i in i01])), 4) if i01 else None
                esum[cname] = row
                cf_pi["conds"][f"{ename}__{cname}"] = {"pred": preds}
            extra_eval[ename] = esum

        summary_eval[bname] = {"n": len(items), "nt_baseline_acc": round(float(np.mean(cf_pi["nt_acc"])), 4),
                               "nt_zero_H5_acc": round(float(np.mean(cf_pi["nt_zero_H5_acc"])), 4),
                               "nt_zero_rand5_acc": round(float(np.mean(cf_pi["nt_zero_rand5_acc"])), 4),
                               "counterfactual": cf_out, "extra": extra_eval}
        per_item_logs[bname] = cf_pi
        print(f"  [{args.model_name} {bname}] nt={summary_eval[bname]['nt_baseline_acc']:.3f}(zeroH5={summary_eval[bname]['nt_zero_H5_acc']:.3f}) | cf_base={cf_out['baseline']['cf_follow']:.3f}->maskH5={cf_out['mask_top5pct_post']['cf_follow']:.3f}(dL={cf_out['mask_top5pct_post']['mean_dL']:+.2f}) vs rand5={cf_out['mask_rand5_s0_post']['cf_follow']:.3f}(dL={cf_out['mask_rand5_s0_post']['mean_dL']:+.2f}) vs ALL={cf_out['mask_ALL100_post']['cf_follow']:.3f}(dL={cf_out['mask_ALL100_post']['mean_dL']:+.2f})", flush=True)

    # Open-ended numeric GSM8K
    base_sp = tokenizer.encode("Final Answer: ", add_special_tokens=False)
    gsm_texts, gsm_spans, gsm_tids = [], [], []
    for it in gsm_test:
        gstr = str(it["gold_answer"]).strip()
        if not gstr.isdigit(): continue
        gval = int(gstr)
        wstr = str(gval + (37 if str(gval)[0] != str(gval + 37)[0] else 53))
        gtoks, wtoks = tokenizer.encode(f"Final Answer: {gstr}", add_special_tokens=False), tokenizer.encode(f"Final Answer: {wstr}", add_special_tokens=False)
        if len(gtoks) <= len(base_sp) or len(wtoks) <= len(base_sp) or gtoks[len(base_sp)] == wtoks[len(base_sp)]: continue
        pref = build_chat_prompt(tokenizer, format_math_user(it), enable_thinking=True)
        body = make_cf_math_trace(wstr)
        gsm_texts.append(pref + body + "</think>\n\nFinal Answer: ")
        gsm_spans.append((len(tokenizer.encode(pref, add_special_tokens=False)), len(tokenizer.encode(pref + body, add_special_tokens=False))))
        gsm_tids.append([gtoks[len(base_sp)], wtoks[len(base_sp)]])

    gsm_out, gsm_base, gsm_pi = {}, None, {"n": len(gsm_texts), "conds": {}}
    for cname, lmap in [("baseline", {}), ("mask_top1pct_post", build_layer_map(top_pct_set(1.0), -1e9)), ("mask_top2pct_post", build_layer_map(top_pct_set(2.0), -1e9)),
                        ("mask_top5pct_post", build_layer_map(h_ans_5, -1e9)), ("mask_top10pct_post", build_layer_map(top_pct_set(10.0), -1e9)),
                        ("mask_ALL100_post", build_layer_map(all_heads, -1e9)), ("mask_rand5_s0_post", build_layer_map(rand5_sets[0], -1e9)),
                        ("mask_rand5_s1_post", build_layer_map(rand5_sets[1], -1e9)), ("mask_rand5_s2_post", build_layer_map(rand5_sets[2], -1e9)),
                        ("bias_-4_H5", build_layer_map(h_ans_5, -4.0)), ("bias_+4_H5", build_layer_map(h_ans_5, +4.0))]:
        lgs = forward_edge_bias_sdpa_batched(model, tokenizer, gsm_texts, "all_post", gsm_spans, lmap, gsm_tids, bs=args.bs)
        if cname == "baseline": gsm_base = lgs
        dls = [float((lgs[i][0] - lgs[i][1]) - (gsm_base[i][0] - gsm_base[i][1])) for i in range(len(gsm_texts))]
        gw = [int(lgs[i][0] > lgs[i][1]) for i in range(len(gsm_texts))]
        gsm_out[cname] = {"n": len(gsm_texts), "follow_wrong_digit": round(float(np.mean([1 - x for x in gw])), 4), "gold_digit_wins": round(float(np.mean(gw)), 4), "mean_dL_gold_minus_wrong": round(float(np.mean(dls)), 4)}
        gsm_pi["conds"][cname] = {"gold_wins": gw, "dL": [round(x, 4) for x in dls]}

    report = {"model_name": args.model_name, "elapsed_s": round(time.time() - t0, 2), "device": torch.cuda.get_device_name(0), "torch_version": torch.__version__, "discovery": disc_summary, "mcq": summary_eval, "gsm8k_open_ended": gsm_out}
    (out_dir / "formal_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "per_item_logs.json").write_text(json.dumps({"mcq": per_item_logs, "gsm8k": gsm_pi}), encoding="utf-8")
    print(f"=== FORMAL 32B FAST COMPLETE: {args.model_name} in {report['elapsed_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
