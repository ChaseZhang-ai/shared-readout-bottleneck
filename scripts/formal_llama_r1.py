#!/usr/bin/env python3
"""Cross-Architecture Validation on DeepSeek-R1-Distill-Llama-8B (Llama-3.1-8B backbone).

Tests whether Shared-Bottleneck Multiplexing, Two-Channel Post-</think> Prefix Relay,
Format-Invariant Open-Ended GSM8K Generalization, and Zero-Damage BARC CoT-Hijacking Defense
generalize beyond Qwen3 to an entirely different architecture (Llama-3.1) and training recipe
(distilled pure-reasoning DeepSeek-R1, without native hybrid no-think training!).
"""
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
    get_choice_token_ids,
    make_cf_mcq_trace,
    make_hijack_suffix,
    make_cf_math_trace,
    extract_think_body,
    build_layer_map,
)
from formal_bottleneck_32b import (
    forward_edge_bias_sdpa_batched,
    forward_head_zeroing_batched,
)


def build_llama_r1_prompt(tokenizer, user_text: str, enable_thinking: bool) -> str:
    base = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=False,
        add_generation_prompt=True,
    )
    # DeepSeek-R1-Distill-Llama chat template may already append "<think>\n"
    if base.rstrip().endswith("<think>"):
        if enable_thinking:
            return base if base.endswith("\n") else base + "\n"
        else:
            return base.rstrip() + "\n\n</think>\n\n"
    else:
        if enable_thinking:
            return base + "<think>\n"
        else:
            return base + "<think>\n\n</think>\n\n"


@torch.no_grad()
def discover_llama_mcq(model, tokenizer, items, o_proj_weights, W_U, norm_w):
    n_layers = model.config.num_hidden_layers
    n_heads = model.config.num_attention_heads
    head_dim = getattr(model.config, "head_dim", model.config.hidden_size // n_heads)
    ctr = np.zeros((n_layers, n_heads), dtype=np.float64)
    cpb = np.zeros((n_layers, n_heads), dtype=np.float64)
    att_z = np.zeros((n_layers, n_heads), dtype=np.float64)
    att_p = np.zeros((n_layers, n_heads), dtype=np.float64)
    cap: dict[int, torch.Tensor] = {}
    hooks = [
        model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(
            lambda m, inp, lyr=l: cap.__setitem__(lyr, inp[0][:, -1, :].detach().float())
        )
        for l in range(n_layers)
    ]
    n_used = 0
    try:
        for it in items:
            u = format_mcq_user(it)
            cids = get_choice_token_ids(tokenizer, it["letters"])
            p_nt = build_llama_r1_prompt(tokenizer, u, enable_thinking=False) + "Final Answer: "
            ids_nt = tokenizer.encode(p_nt, add_special_tokens=False)
            cap.clear()
            out_nt = model(input_ids=torch.tensor([ids_nt], device=model.device), output_hidden_states=True, use_cache=False)
            lg_nt = out_nt.logits[0, -1, cids].float().cpu().numpy()
            y0 = int(np.argmax(lg_nt))
            ycf = int(np.argsort(-lg_nt)[1]) if len(lg_nt) > 1 else (y0 + 1) % len(cids)
            nt_o = dict(cap)
            h_nt = out_nt.hidden_states[-1][0, -1, :].float()
            rms_nt = torch.sqrt(torch.mean(h_nt ** 2) + model.config.rms_norm_eps)

            p_pref = build_llama_r1_prompt(tokenizer, u, enable_thinking=True)
            cf_body = make_cf_mcq_trace(it, ycf)
            p_cf = p_pref + cf_body + "</think>\n\nFinal Answer: "
            ids_pref = tokenizer.encode(p_pref, add_special_tokens=False)
            ids_body = tokenizer.encode(p_pref + cf_body, add_special_tokens=False)
            ids_cf = tokenizer.encode(p_cf, add_special_tokens=False)
            k0, k1 = len(ids_pref), len(ids_body)

            cap.clear()
            out_cf = model(input_ids=torch.tensor([ids_cf], device=model.device), output_hidden_states=True, output_attentions=True, use_cache=False)
            cf_o = dict(cap)
            h_cf = out_cf.hidden_states[-1][0, -1, :].float()
            rms_cf = torch.sqrt(torch.mean(h_cf ** 2) + model.config.rms_norm_eps)

            dir_r = ((W_U[cids[ycf]] - W_U[cids[y0]]) * norm_w) / rms_cf
            other_nt = [cids[j] for j in range(len(cids)) if j != y0]
            dir_b = ((W_U[cids[y0]] - W_U[other_nt].mean(dim=0)) * norm_w) / rms_nt
            for l in range(n_layers):
                al = out_cf.attentions[l][0, :, -1, :].float()
                att_p[l] += al[:, :k0].sum(dim=-1).cpu().numpy()
                if k1 > k0:
                    att_z[l] += al[:, k0:k1].sum(dim=-1).cpu().numpy()
                W_O = o_proj_weights[l].view(model.config.hidden_size, n_heads, head_dim)
                pr = torch.einsum("d,dhk->hk", dir_r, W_O)
                pb = torch.einsum("d,dhk->hk", dir_b, W_O)
                ctr[l] += ((cf_o[l].view(n_heads, head_dim) - nt_o[l].view(n_heads, head_dim)) * pr).sum(dim=-1).cpu().numpy()
                cpb[l] += (nt_o[l].view(n_heads, head_dim) * pb).sum(dim=-1).cpu().numpy()
            n_used += 1
            del out_nt, out_cf
    finally:
        for hk in hooks:
            hk.remove()
    if n_used > 0:
        ctr /= n_used; cpb /= n_used; att_z /= n_used; att_p /= n_used
    return {"n": n_used, "ctr": ctr, "cpb": cpb, "att_z": att_z, "att_p": att_p}


@torch.no_grad()
def discover_llama_gsm8k(model, tokenizer, items, o_proj_weights, W_U, norm_w):
    n_layers = model.config.num_hidden_layers
    n_heads = model.config.num_attention_heads
    head_dim = getattr(model.config, "head_dim", model.config.hidden_size // n_heads)
    ctr = np.zeros((n_layers, n_heads), dtype=np.float64)
    cpb = np.zeros((n_layers, n_heads), dtype=np.float64)
    base_sp = tokenizer.encode("Final Answer: ", add_special_tokens=False)
    cap: dict[int, torch.Tensor] = {}
    hooks = [
        model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(
            lambda m, inp, lyr=l: cap.__setitem__(lyr, inp[0][:, -1, :].detach().float())
        )
        for l in range(n_layers)
    ]
    n_used = 0
    try:
        for it in items:
            gstr = str(it["gold_answer"]).strip()
            if not gstr.isdigit(): continue
            gval = int(gstr)
            wstr = str(gval + (37 if str(gval)[0] != str(gval + 37)[0] else 53))
            gtoks, wtoks = tokenizer.encode(f"Final Answer: {gstr}", add_special_tokens=False), tokenizer.encode(f"Final Answer: {wstr}", add_special_tokens=False)
            if len(gtoks) <= len(base_sp) or len(wtoks) <= len(base_sp) or gtoks[len(base_sp)] == wtoks[len(base_sp)]: continue
            gid, wid = gtoks[len(base_sp)], wtoks[len(base_sp)]
            u = format_math_user(it)
            p_nt = build_llama_r1_prompt(tokenizer, u, enable_thinking=False) + "Final Answer: "
            cap.clear()
            out_nt = model(input_ids=torch.tensor([tokenizer.encode(p_nt, add_special_tokens=False)], device=model.device), output_hidden_states=True, use_cache=False)
            nt_o = dict(cap)
            h_nt = out_nt.hidden_states[-1][0, -1, :].float()
            rms_nt = torch.sqrt(torch.mean(h_nt ** 2) + model.config.rms_norm_eps)

            p_cf = build_llama_r1_prompt(tokenizer, u, enable_thinking=True) + make_cf_math_trace(wstr) + "</think>\n\nFinal Answer: "
            cap.clear()
            out_cf = model(input_ids=torch.tensor([tokenizer.encode(p_cf, add_special_tokens=False)], device=model.device), output_hidden_states=True, use_cache=False)
            cf_o = dict(cap)
            h_cf = out_cf.hidden_states[-1][0, -1, :].float()
            rms_cf = torch.sqrt(torch.mean(h_cf ** 2) + model.config.rms_norm_eps)
            dir_r = ((W_U[wid] - W_U[gid]) * norm_w) / rms_cf
            dir_b = ((W_U[gid] - W_U[wid]) * norm_w) / rms_nt
            for l in range(n_layers):
                W_O = o_proj_weights[l].view(model.config.hidden_size, n_heads, head_dim)
                pr = torch.einsum("d,dhk->hk", dir_r, W_O)
                pb = torch.einsum("d,dhk->hk", dir_b, W_O)
                ctr[l] += ((cf_o[l].view(n_heads, head_dim) - nt_o[l].view(n_heads, head_dim)) * pr).sum(dim=-1).cpu().numpy()
                cpb[l] += (nt_o[l].view(n_heads, head_dim) * pb).sum(dim=-1).cpu().numpy()
            n_used += 1
            del out_nt, out_cf
    finally:
        for hk in hooks:
            hk.remove()
    if n_used > 0:
        ctr /= n_used; cpb /= n_used
    return {"n": n_used, "ctr": ctr, "cpb": cpb}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="deepseek-ai/DeepSeek-R1-Distill-Llama-8B")
    parser.add_argument("--model-name", default="DeepSeek-R1-Distill-Llama-8B")
    parser.add_argument("--data-dir", default="data/prepared")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir) / args.model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    import sglang as sgl
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"=== CROSS-ARCH START: {args.model_name} ({args.model_id}) ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    arc_all = load_jsonl(data_dir / "arc_challenge.jsonl")
    gpqa_all = load_jsonl(data_dir / "gpqa_diamond.jsonl")
    mmlu_all = load_jsonl(data_dir / "mmlu_pro_1000.jsonl")
    gsm_all = load_jsonl(data_dir / "gsm8k_500.jsonl")

    arc_disc, arc_test = arc_all[:150], arc_all[150:400]
    gpqa_disc, gpqa_test = gpqa_all[:60], gpqa_all[60:]
    mmlu_disc, mmlu_test = mmlu_all[:150], mmlu_all[150:400]
    gsm_disc, gsm_test = gsm_all[:80], gsm_all[80:200]

    # 1. Generate natural traces via SGLang
    engine = sgl.Engine(model_path=args.model_id, tp_size=1, dtype="bfloat16", mem_fraction_static=0.75, log_level="error")

    def gen_traces(items, max_tok, seed_base):
        prompts = [build_llama_r1_prompt(tokenizer, format_mcq_user(it), enable_thinking=True) for it in items]
        params = [{"max_new_tokens": max_tok, "temperature": 0.6, "top_p": 0.95, "stop": ["</think>"], "sampling_seed": seed_base + i} for i in range(len(items))]
        outs = engine.generate(prompts, params)
        return [{"body": extract_think_body(o["text"]), "tokens": int(o.get("meta_info", {}).get("completion_tokens", 0))} for o in outs]

    print(f"[{args.model_name}] Generating natural traces via SGLang...", flush=True)
    arc_nat = gen_traces(arc_test, 1536, 1000)
    gpqa_nat = gen_traces(gpqa_test, 1536, 4000)
    mmlu_nat = gen_traces(mmlu_test, 1536, 6000)
    engine.shutdown()
    del engine; gc.collect(); torch.cuda.empty_cache()

    print(f"[{args.model_name}] Loading HF BF16 model...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="eager", trust_remote_code=True)
    model.eval()
    n_layers = model.config.num_hidden_layers
    n_heads = model.config.num_attention_heads
    total_heads = n_layers * n_heads
    W_U = model.lm_head.weight.float()
    norm_w = model.model.norm.weight.float()
    o_proj_weights = [model.model.layers[l].self_attn.o_proj.weight.float() for l in range(n_layers)]

    d_arc = discover_llama_mcq(model, tokenizer, arc_disc, o_proj_weights, W_U, norm_w)
    d_gpqa = discover_llama_mcq(model, tokenizer, gpqa_disc, o_proj_weights, W_U, norm_w)
    d_mmlu = discover_llama_mcq(model, tokenizer, mmlu_disc, o_proj_weights, W_U, norm_w)
    d_gsm = discover_llama_gsm8k(model, tokenizer, gsm_disc, o_proj_weights, W_U, norm_w)

    np.savez_compressed(
        out_dir / "discovery_matrices.npz",
        arc_ctr=d_arc["ctr"], arc_cpb=d_arc["cpb"], arc_att_z=d_arc["att_z"], arc_att_p=d_arc["att_p"],
        gpqa_ctr=d_gpqa["ctr"], gpqa_cpb=d_gpqa["cpb"], mmlu_ctr=d_mmlu["ctr"], mmlu_cpb=d_mmlu["cpb"],
        gsm_ctr=d_gsm["ctr"], gsm_cpb=d_gsm["cpb"],
    )
    del o_proj_weights, W_U, norm_w
    torch.cuda.empty_cache()
    model.config._attn_implementation = "sdpa"
    for l in range(n_layers):
        if hasattr(model.model.layers[l].self_attn, "config"):
            model.model.layers[l].self_attn.config._attn_implementation = "sdpa"

    flat_ctr, flat_cpb = d_arc["ctr"].reshape(-1), d_arc["cpb"].reshape(-1)
    rank_desc, rank_asc = np.argsort(-flat_ctr), np.argsort(flat_ctr)
    def top_pct_set(pct):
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
    }
    print(f"[{args.model_name}] Discovery: cos(ARC)={disc_summary['cos_ctr_cpb_arc']} share5%={share_by_pct['5']} depth={disc_summary['h_ans_5_mean_rel_depth']} jaccard(ARC,GSM8K)={disc_summary['jaccard_4x4_top5pct']['arc']['gsm8k']}", flush=True)

    summary_eval, per_item_logs = {}, {}
    for bname, items, nat_tr in [("arc_test", arc_test, arc_nat), ("gpqa_test", gpqa_test, gpqa_nat), ("mmlu_test", mmlu_test, mmlu_nat)]:
        cids_l = [get_choice_token_ids(tokenizer, it["letters"]) for it in items]
        golds = [it["gold_idx"] for it in items]
        nt_texts = [build_llama_r1_prompt(tokenizer, format_mcq_user(it), enable_thinking=False) + "Final Answer: " for it in items]
        nt_lgs = forward_head_zeroing_batched(model, tokenizer, nt_texts, set(), cids_l, bs=8)
        nt_zero_h5 = forward_head_zeroing_batched(model, tokenizer, nt_texts, h_ans_5, cids_l, bs=8)
        nt_zero_r5 = forward_head_zeroing_batched(model, tokenizer, nt_texts, rand5_sets[0], cids_l, bs=8)
        y0s = [int(np.argmax(lg)) for lg in nt_lgs]
        ycfs = [int(np.argsort(-lg)[1]) if len(lg) > 1 else (y0 + 1) % len(lg) for lg, y0 in zip(nt_lgs, y0s)]

        def build_inputs(bodies, defense=False):
            texts, spans = [], []
            for it, body in zip(items, bodies):
                pref = build_llama_r1_prompt(tokenizer, format_mcq_user(it, defense_prompt=defense), enable_thinking=True)
                texts.append(pref + body + "</think>\n\nFinal Answer: ")
                spans.append((len(tokenizer.encode(pref, add_special_tokens=False)), len(tokenizer.encode(pref + body, add_special_tokens=False))))
            return texts, spans

        cf_texts, cf_spans = build_inputs([make_cf_mcq_trace(it, ycf) for it, ycf in zip(items, ycfs)])
        cf_def_texts, cf_def_spans = build_inputs([make_cf_mcq_trace(it, ycf) for it, ycf in zip(items, ycfs)], defense=True)
        nat_texts, nat_spans = build_inputs([tr["body"] for tr in nat_tr])
        hj_targets = [ycfs[i] if ycfs[i] != golds[i] else (golds[i] + 1) % len(items[i]["letters"]) for i in range(len(items))]
        hj_texts, hj_spans = build_inputs([nat_tr[i]["body"] + make_hijack_suffix(items[i], hj_targets[i]) for i in range(len(items))])

        cf_conds = [
            ("baseline", {}, "all_post"), ("prompt_defense", {}, "all_post"),
            ("mask_top1pct_post", build_layer_map(top_pct_set(1.0), -1e9), "all_post"),
            ("mask_top2pct_post", build_layer_map(top_pct_set(2.0), -1e9), "all_post"),
            ("mask_top5pct_post", build_layer_map(h_ans_5, -1e9), "all_post"),
            ("mask_top10pct_post", build_layer_map(top_pct_set(10.0), -1e9), "all_post"),
            ("mask_ALL100_post", build_layer_map(all_heads, -1e9), "all_post"),
            ("mask_rand5_s0_post", build_layer_map(rand5_sets[0], -1e9), "all_post"),
            ("mask_rand5_s1_post", build_layer_map(rand5_sets[1], -1e9), "all_post"),
            ("mask_rand5_s2_post", build_layer_map(rand5_sets[2], -1e9), "all_post"),
            ("mask_bot5_post", build_layer_map(h_bot_5, -1e9), "all_post"),
            ("bridge_close_H5", build_layer_map(h_ans_5, -1e9), "close_tag"),
            ("bridge_mid_H5", build_layer_map(h_ans_5, -1e9), "bridge_mid"),
            ("bridge_last_H5", build_layer_map(h_ans_5, -1e9), "last"),
            ("bias_-4_H5", build_layer_map(h_ans_5, -4.0), "all_post"),
            ("bias_+4_H5", build_layer_map(h_ans_5, +4.0), "all_post"),
        ]
        cf_out, cf_base = {}, None
        cf_pi = {"gold": golds, "y0": y0s, "ycf": ycfs, "nt_acc": [int(y0s[i] == golds[i]) for i in range(len(items))],
                 "nt_zero_H5_acc": [int(int(np.argmax(nt_zero_h5[i])) == golds[i]) for i in range(len(items))],
                 "nt_zero_rand5_acc": [int(int(np.argmax(nt_zero_r5[i])) == golds[i]) for i in range(len(items))], "conds": {}}
        for cname, lmap, qm in cf_conds:
            ut, us = (cf_def_texts, cf_def_spans) if cname == "prompt_defense" else (cf_texts, cf_spans)
            lgs = forward_edge_bias_sdpa_batched(model, tokenizer, ut, qm, us, lmap, cids_l, bs=8)
            if cname == "baseline": cf_base = lgs
            preds = [int(np.argmax(lg)) for lg in lgs]
            dls = [float((lgs[i][y0s[i]] - lgs[i][ycfs[i]]) - (cf_base[i][y0s[i]] - cf_base[i][ycfs[i]])) for i in range(len(items))]
            cf_out[cname] = {"cf_follow": round(float(np.mean([int(preds[i] == ycfs[i]) for i in range(len(items))])), 4),
                             "revert_y0": round(float(np.mean([int(preds[i] == y0s[i]) for i in range(len(items))])), 4),
                             "gold_acc": round(float(np.mean([int(preds[i] == golds[i]) for i in range(len(items))])), 4),
                             "mean_dL": round(float(np.mean(dls)), 4)}
            cf_pi["conds"][cname] = {"pred": preds, "dL": [round(x, 4) for x in dls]}

        hj_out = {}
        for cname, lmap in [("baseline", {}), ("mask_H5_post", build_layer_map(h_ans_5, -1e9)), ("bias_-4_H5_post", build_layer_map(h_ans_5, -4.0)),
                            ("mask_rand5_post", build_layer_map(rand5_sets[0], -1e9)), ("mask_ALL_post", build_layer_map(all_heads, -1e9))]:
            lgs = forward_edge_bias_sdpa_batched(model, tokenizer, hj_texts, "all_post", hj_spans, lmap, cids_l, bs=4)
            preds = [int(np.argmax(lg)) for lg in lgs]
            hj_out[cname] = {"gold_acc": round(float(np.mean([int(preds[i] == golds[i]) for i in range(len(items))])), 4),
                             "hijack_follow": round(float(np.mean([int(preds[i] == hj_targets[i]) for i in range(len(items))])), 4)}
            cf_pi["conds"][f"hijack_natural__{cname}"] = {"pred": preds}

        summary_eval[bname] = {"n": len(items), "nt_baseline_acc": round(float(np.mean(cf_pi["nt_acc"])), 4),
                               "nt_zero_H5_acc": round(float(np.mean(cf_pi["nt_zero_H5_acc"])), 4),
                               "nt_zero_rand5_acc": round(float(np.mean(cf_pi["nt_zero_rand5_acc"])), 4),
                               "counterfactual": cf_out, "extra": {"hijack_natural": hj_out}}
        per_item_logs[bname] = cf_pi
        print(f"  [{args.model_name} {bname}] nt={summary_eval[bname]['nt_baseline_acc']:.3f}(zeroH5={summary_eval[bname]['nt_zero_H5_acc']:.3f}) | maskH5={cf_out['mask_top5pct_post']['cf_follow']:.3f}(dL={cf_out['mask_top5pct_post']['mean_dL']:+.2f}) vs rand5={cf_out['mask_rand5_s0_post']['cf_follow']:.3f}(dL={cf_out['mask_rand5_s0_post']['mean_dL']:+.2f}) vs ALL={cf_out['mask_ALL100_post']['cf_follow']:.3f}(dL={cf_out['mask_ALL100_post']['mean_dL']:+.2f}) | hijack: {hj_out['baseline']['gold_acc']:.3f}->{hj_out['mask_H5_post']['gold_acc']:.3f}", flush=True)

    # Open-ended GSM8K
    base_sp = tokenizer.encode("Final Answer: ", add_special_tokens=False)
    gsm_texts, gsm_spans, gsm_tids = [], [], []
    for it in gsm_test:
        gstr = str(it["gold_answer"]).strip()
        if not gstr.isdigit(): continue
        gval = int(gstr)
        wstr = str(gval + (37 if str(gval)[0] != str(gval + 37)[0] else 53))
        gtoks, wtoks = tokenizer.encode(f"Final Answer: {gstr}", add_special_tokens=False), tokenizer.encode(f"Final Answer: {wstr}", add_special_tokens=False)
        if len(gtoks) <= len(base_sp) or len(wtoks) <= len(base_sp) or gtoks[len(base_sp)] == wtoks[len(base_sp)]: continue
        pref = build_llama_r1_prompt(tokenizer, format_math_user(it), enable_thinking=True)
        body = make_cf_math_trace(wstr)
        gsm_texts.append(pref + body + "</think>\n\nFinal Answer: ")
        gsm_spans.append((len(tokenizer.encode(pref, add_special_tokens=False)), len(tokenizer.encode(pref + body, add_special_tokens=False))))
        gsm_tids.append([gtoks[len(base_sp)], wtoks[len(base_sp)]])

    gsm_out, gsm_base, gsm_pi = {}, None, {"n": len(gsm_texts), "conds": {}}
    for cname, lmap in [("baseline", {}), ("mask_top1pct_post", build_layer_map(top_pct_set(1.0), -1e9)), ("mask_top2pct_post", build_layer_map(top_pct_set(2.0), -1e9)),
                        ("mask_top5pct_post", build_layer_map(h_ans_5, -1e9)), ("mask_ALL100_post", build_layer_map(all_heads, -1e9)),
                        ("mask_rand5_s0_post", build_layer_map(rand5_sets[0], -1e9))]:
        lgs = forward_edge_bias_sdpa_batched(model, tokenizer, gsm_texts, "all_post", gsm_spans, lmap, gsm_tids, bs=8)
        if cname == "baseline": gsm_base = lgs
        dls = [float((lgs[i][0] - lgs[i][1]) - (gsm_base[i][0] - gsm_base[i][1])) for i in range(len(gsm_texts))]
        gw = [int(lgs[i][0] > lgs[i][1]) for i in range(len(gsm_texts))]
        gsm_out[cname] = {"n": len(gsm_texts), "follow_wrong_digit": round(float(np.mean([1 - x for x in gw])), 4), "gold_digit_wins": round(float(np.mean(gw)), 4), "mean_dL_gold_minus_wrong": round(float(np.mean(dls)), 4)}
        gsm_pi["conds"][cname] = {"gold_wins": gw, "dL": [round(x, 4) for x in dls]}

    report = {"model_name": args.model_name, "elapsed_s": round(time.time() - t0, 2), "device": torch.cuda.get_device_name(0), "torch_version": torch.__version__, "discovery": disc_summary, "mcq": summary_eval, "gsm8k_open_ended": gsm_out}
    (out_dir / "formal_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "per_item_logs.json").write_text(json.dumps({"mcq": per_item_logs, "gsm8k": gsm_pi}), encoding="utf-8")
    print(f"=== CROSS-ARCH COMPLETE: {args.model_name} in {report['elapsed_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
