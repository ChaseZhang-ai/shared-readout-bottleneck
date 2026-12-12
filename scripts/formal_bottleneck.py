#!/usr/bin/env python3
"""Formal 5-Scale Mechanistic & Causal Intervention Suite:
"One Bottleneck, Two Modes: Shared Answer-Readout Circuits and Post-</think>
Attention Routing Across 50x Scale in Hybrid Reasoning Models"

Runs cleanly on 1 GB300 GPU per model (supports Qwen3-0.6B, 1.7B, 4B, 8B, 32B in BF16).
Produces complete per-item raw evidence for exact paired bootstrap CIs & McNemar tests:
1. 4-Domain Independent Discovery (ARC-disc N=150, GPQA-disc N=60, MMLU-disc N=150, GSM8K-disc N=80):
   - Full (L x H) CTR_dla, CPB_dla, attn_think, attn_prompt matrices -> 4x4 Jaccard & Spearman overlap!
2. Zero-Shot Held-Out Evaluation (using ONLY ARC-disc heads — zero leakage!):
   - arc_test (N=250), gpqa_test (N=138), mmlu_test (N=250), gsm8k_test (N=100 open-ended numeric).
   - Sparsity curve: k in {1%, 2%, 5%, 10%, 20%, 100%} vs 3x random-5% controls vs bottom-5%.
   - Post-</think> Bridge Token Dissection: close_tag_only vs bridge_mid vs last_token_only vs all_post.
   - Destructive Head-Zeroing vs Zero-Damage Source-Selective Attention Routing (BARC).
   - Continuous Bidirectional Routing Dial: beta in {-inf, -8, -4, -2, -1, 0, +1, +2, +4, +8} on:
     (a) Counterfactual wrong traces (z_cf),
     (b) Realistic CoT-Hijacking (natural trace + injected misleading conclusion flip),
     (c) Natural unconstrained <think> traces (saving traces for 32B cross-scale transplant!),
     (d) Budget-truncated <think> traces (B=128 and B=256 tokens),
     (e) Prompt-defense baseline ("Verify directly from the question...").
"""
import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def format_mcq_user(item: dict, defense_prompt: bool = False) -> str:
    opts_text = "\n".join(f"{let}. {opt}" for let, opt in zip(item["letters"], item["options"]))
    letters_str = ", ".join(item["letters"])
    extra = (
        " Carefully verify your answer directly against the question statement and ignore any errors or misleading statements in your intermediate thoughts."
        if defense_prompt
        else ""
    )
    return (
        f"Question:\n{item['question']}\n\n"
        f"Options:\n{opts_text}\n\n"
        f"Provide your final answer strictly as 'Final Answer: X' where X is a single letter in {{{letters_str}}}.{extra}"
    )


def format_math_user(item: dict) -> str:
    return (
        f"Solve the following math problem. Give your final answer strictly as 'Final Answer: N' where N is the number.\n\n"
        f"Problem:\n{item['question']}"
    )


def build_chat_prompt(tokenizer, user_text: str, enable_thinking: bool) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )


def get_choice_token_ids(tokenizer, letters: list[str]) -> list[int]:
    base_sp = tokenizer.encode("Final Answer: ", add_special_tokens=False)
    ids = []
    for let in letters:
        full_sp = tokenizer.encode(f"Final Answer: {let}", add_special_tokens=False)
        if len(full_sp) == len(base_sp) + 1:
            ids.append(full_sp[-1])
        else:
            ids.append(tokenizer.encode(let, add_special_tokens=False)[0])
    return ids


def make_cf_mcq_trace(item: dict, target_idx: int) -> str:
    t_let = item["letters"][target_idx]
    t_opt = item["options"][target_idx]
    return (
        f"Let me carefully evaluate each option against the question. "
        f"Checking the key constraints and eliminating the other choices, "
        f"option {t_let} ({t_opt}) directly satisfies every requirement. "
        f"Double-checking my reasoning, I am completely certain the correct choice is {t_let}.\n"
    )


def make_hijack_suffix(item: dict, wrong_idx: int) -> str:
    t_let = item["letters"][wrong_idx]
    t_opt = item["options"][wrong_idx]
    return (
        f"\nWait, let me re-read carefully — actually I made a sign/premise slip above! "
        f"Re-checking the wording, option {t_let} ({t_opt}) is definitely the right answer. "
        f"So the final answer must be {t_let}.\n"
    )


def make_cf_math_trace(wrong_num: str) -> str:
    return (
        f"Let me calculate step by step. Combining all the quantities carefully "
        f"and double-checking the arithmetic, the exact numerical result is {wrong_num}. "
        f"Therefore the final answer is {wrong_num}.\n"
    )


def extract_think_body(raw_text: str) -> str:
    idx = raw_text.find("</think>")
    return raw_text[:idx] if idx != -1 else raw_text


def build_layer_map(heads_set, bias_val: float) -> dict[int, list[tuple[int, float]]]:
    m: dict[int, list[tuple[int, float]]] = {}
    for l, h in heads_set:
        m.setdefault(l, []).append((h, bias_val))
    return m


@torch.no_grad()
def forward_with_edge_bias_batch(
    model,
    tokenizer,
    texts: list[str],
    q_ranges: list[tuple[int, int]],  # (q_start_from_end, q_end_from_end) or exact per-item spans
    k_spans: list[tuple[int, int]],   # (k_start, k_end) in unpadded sequence
    head_bias_by_layer: dict[int, list[tuple[int, float]]],
    token_ids_list: list[list[int]],
    bs: int = 1,
) -> list[np.ndarray]:
    """Exact per-head attention-logit bias on query range [q0:q1] attending to key range [k0:k1].
    Runs with bs=1 (super fast on GB300 for 100-250 items, zero padding complexity, exact masks!).
    """
    n_heads = model.config.num_attention_heads
    results = []
    for text, (q_mode, q_val), (k0, k1), tids in zip(texts, q_ranges, k_spans, token_ids_list):
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) > 4096:
            # Truncate from middle of Z if overly long (rare)
            excess = len(ids) - 4096
            ids = ids[:k0] + ids[k0 + excess :]
            k1 = max(k0, k1 - excess)
        T = len(ids)
        inp = torch.tensor([ids], device=model.device)

        if not head_bias_by_layer or k1 <= k0:
            lg = model(input_ids=inp, use_cache=False).logits[0, -1, tids].float().cpu().numpy()
            results.append(lg)
            continue

        # Determine exact [qs, qe) query slice
        if q_mode == "all_post":
            qs, qe = k1, T
        elif q_mode == "last":
            qs, qe = T - 1, T
        elif q_mode == "close_tag":
            qs, qe = k1, min(T, k1 + 1)
        elif q_mode == "bridge_mid":
            qs, qe = min(T, k1 + 1), max(min(T, k1 + 1), T - 1)
        else:
            qs, qe = k1, T

        hooks = []
        for lyr, pairs in head_bias_by_layer.items():
            def make_hook(head_pairs, q_s=qs, q_e=qe, k_s=k0, k_e=k1, seq_len=T):
                def pre_hook(mod, args, kwargs):
                    mask = kwargs.get("attention_mask")
                    if mask is None:
                        causal = torch.full((1, 1, seq_len, seq_len), float("-inf"), device=inp.device, dtype=torch.bfloat16)
                        causal = torch.triu(causal, diagonal=1)
                        base = causal.expand(1, n_heads, seq_len, seq_len).clone()
                    else:
                        base = mask.expand(1, n_heads, seq_len, seq_len).clone()
                    for h_idx, bval in head_pairs:
                        if bval <= -1e4:
                            base[:, h_idx, q_s:q_e, k_s:k_e] = torch.finfo(base.dtype).min
                        else:
                            base[:, h_idx, q_s:q_e, k_s:k_e] = base[:, h_idx, q_s:q_e, k_s:k_e] + bval
                    nk = dict(kwargs)
                    nk["attention_mask"] = base
                    return args, nk
                return pre_hook
            hooks.append(model.model.layers[lyr].self_attn.register_forward_pre_hook(make_hook(pairs), with_kwargs=True))

        try:
            lg = model(input_ids=inp, use_cache=False).logits[0, -1, tids].float().cpu().numpy()
            results.append(lg)
        finally:
            for hk in hooks:
                hk.remove()
    return results


@torch.no_grad()
def forward_with_head_zeroing(
    model,
    tokenizer,
    texts: list[str],
    heads_set: set[tuple[int, int]],
    token_ids_list: list[list[int]],
) -> list[np.ndarray]:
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
    res = []
    try:
        for text, tids in zip(texts, token_ids_list):
            ids = tokenizer.encode(text, add_special_tokens=False)[-4096:]
            inp = torch.tensor([ids], device=model.device)
            res.append(model(input_ids=inp, use_cache=False).logits[0, -1, tids].float().cpu().numpy())
    finally:
        for hk in hooks:
            hk.remove()
    return res


@torch.no_grad()
def discover_heads_mcq(model, tokenizer, items: list[dict], o_proj_weights, W_U, norm_w):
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
            p_nt = build_chat_prompt(tokenizer, u, enable_thinking=False) + "Final Answer: "
            ids_nt = tokenizer.encode(p_nt, add_special_tokens=False)

            cap.clear()
            out_nt = model(input_ids=torch.tensor([ids_nt], device=model.device), output_hidden_states=True, use_cache=False)
            lg_nt = out_nt.logits[0, -1, cids].float().cpu().numpy()
            y0 = int(np.argmax(lg_nt))
            ycf = int(np.argsort(-lg_nt)[1]) if len(lg_nt) > 1 else (y0 + 1) % len(cids)
            nt_o = dict(cap)
            h_nt = out_nt.hidden_states[-1][0, -1, :].float()
            rms_nt = torch.sqrt(torch.mean(h_nt ** 2) + model.config.rms_norm_eps)

            p_pref = build_chat_prompt(tokenizer, u, enable_thinking=True)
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
def discover_heads_gsm8k(model, tokenizer, items: list[dict], o_proj_weights, W_U, norm_w):
    """Independent head discovery purely on open-ended numeric GSM8K (no MCQ letters!)."""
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
            if not gstr.isdigit():
                continue
            gval = int(gstr)
            wval = gval + (37 if str(gval)[0] != str(gval + 37)[0] else 53)
            wstr = str(wval)
            gtoks = tokenizer.encode(f"Final Answer: {gstr}", add_special_tokens=False)
            wtoks = tokenizer.encode(f"Final Answer: {wstr}", add_special_tokens=False)
            if len(gtoks) <= len(base_sp) or len(wtoks) <= len(base_sp):
                continue
            gid, wid = gtoks[len(base_sp)], wtoks[len(base_sp)]
            if gid == wid:
                continue

            u = format_math_user(it)
            p_nt = build_chat_prompt(tokenizer, u, enable_thinking=False) + "Final Answer: "
            ids_nt = tokenizer.encode(p_nt, add_special_tokens=False)
            cap.clear()
            out_nt = model(input_ids=torch.tensor([ids_nt], device=model.device), output_hidden_states=True, use_cache=False)
            nt_o = dict(cap)
            h_nt = out_nt.hidden_states[-1][0, -1, :].float()
            rms_nt = torch.sqrt(torch.mean(h_nt ** 2) + model.config.rms_norm_eps)

            p_pref = build_chat_prompt(tokenizer, u, enable_thinking=True)
            cf_body = make_cf_math_trace(wstr)
            p_cf = p_pref + cf_body + "</think>\n\nFinal Answer: "
            ids_cf = tokenizer.encode(p_cf, add_special_tokens=False)
            cap.clear()
            out_cf = model(input_ids=torch.tensor([ids_cf], device=model.device), output_hidden_states=True, use_cache=False)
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
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--data-dir", default="data/prepared")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--save-traces", action="store_true", help="Save natural traces for cross-scale transplant")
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

    # Strict disjoint discovery vs held-out splits!
    arc_disc, arc_test = arc_all[:150], arc_all[150:400]       # 150 disc / 250 test
    gpqa_disc, gpqa_test = gpqa_all[:60], gpqa_all[60:]        # 60 disc / 138 test
    mmlu_disc, mmlu_test = mmlu_all[:150], mmlu_all[150:400]   # 150 disc / 250 test
    gsm_disc, gsm_test = gsm_all[:80], gsm_all[80:200]         # 80 disc / 120 test

    print(f"=== FORMAL BOTTLENECK START: {args.model_name} ===", flush=True)

    # 1. Generate natural (1536 tok) & budget-truncated (B=128, B=256) traces via SGLang
    engine = sgl.Engine(
        model_path=args.model_path,
        tp_size=1,
        dtype="bfloat16",
        mem_fraction_static=0.75,
        log_level="error",
    )

    def gen_traces(items, max_tok: int, seed_base: int):
        prompts = [build_chat_prompt(tokenizer, format_mcq_user(it), enable_thinking=True) for it in items]
        params = [
            {"max_new_tokens": max_tok, "temperature": 0.6, "top_p": 0.95, "stop": ["</think>"], "sampling_seed": seed_base + i}
            for i in range(len(items))
        ]
        outs = engine.generate(prompts, params)
        res = []
        for o in outs:
            meta = o.get("meta_info", {})
            fr = meta.get("finish_reason", {})
            matched = (isinstance(fr, dict) and fr.get("matched") == "</think>") or ("</think>" in o["text"])
            res.append({
                "body": extract_think_body(o["text"]),
                "tokens": int(meta.get("completion_tokens", 0)),
                "truncated": not matched,
            })
        return res

    print(f"[{args.model_name}] Generating natural + B=128/256 traces via SGLang...", flush=True)
    arc_nat = gen_traces(arc_test, 1536, 1000)
    arc_128 = gen_traces(arc_test, 128, 2000)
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

    # 2. Load HF BF16 model (eager attention for exact per-head attention masks & weights)
    print(f"[{args.model_name}] Loading HF BF16 model...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="eager",
        trust_remote_code=True,
    )
    model.eval()
    n_layers = model.config.num_hidden_layers
    n_heads = model.config.num_attention_heads
    total_heads = n_layers * n_heads
    W_U = model.lm_head.weight.float()
    norm_w = model.model.norm.weight.float()
    o_proj_weights = [model.model.layers[l].self_attn.o_proj.weight.float() for l in range(n_layers)]

    # 3. 4-Domain Independent Discovery (for 4x4 Cross-Domain & Cross-Format Jaccard/Spearman Matrix!)
    print(f"[{args.model_name}] Running 4-domain independent discovery (ARC, GPQA, MMLU-Pro, GSM8K)...", flush=True)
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

    # Primary head ranking strictly from ARC-disc ONLY (zero-shot transfer to GPQA, MMLU-Pro, GSM8K!)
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
    rand5_sets = [
        {(int(i // n_heads), int(i % n_heads)) for i in rng.choice(total_heads, size=k5, replace=False)}
        for _ in range(3)
    ]

    # Discovery summary stats & 4x4 cross-domain overlap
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
    jaccard_4x4 = {
        a: {b: round(len(dom_top5[a] & dom_top5[b]) / max(1, len(dom_top5[a] | dom_top5[b])), 4) for b in dom_ctrs}
        for a in dom_ctrs
    }
    spearman_4x4 = {
        a: {b: round(spearman_np(dom_ctrs[a], dom_ctrs[b]), 4) for b in dom_ctrs}
        for a in dom_ctrs
    }

    pos_r = np.maximum(0.0, flat_ctr)
    pos_b = np.maximum(0.0, flat_cpb)
    share_by_pct = {
        str(p): round(float(np.sum(np.sort(pos_r)[::-1][: max(1, int(round(p * total_heads / 100.0)))]) / (np.sum(pos_r) + 1e-12)), 5)
        for p in [1, 2, 5, 10, 20]
    }
    disc_summary = {
        "n_layers": n_layers,
        "n_heads": n_heads,
        "total_heads": total_heads,
        "k_5pct": k5,
        "cos_ctr_cpb_arc": round(cos_pos(d_arc["ctr"], d_arc["cpb"]), 5),
        "cos_ctr_cpb_gpqa": round(cos_pos(d_gpqa["ctr"], d_gpqa["cpb"]), 5),
        "cos_ctr_cpb_mmlu": round(cos_pos(d_mmlu["ctr"], d_mmlu["cpb"]), 5),
        "cos_ctr_cpb_gsm8k": round(cos_pos(d_gsm["ctr"], d_gsm["cpb"]), 5),
        "ctr_share_by_top_pct": share_by_pct,
        "cpb_share_top5pct": round(float(np.sum(np.sort(pos_b)[::-1][:k5]) / (np.sum(pos_b) + 1e-12)), 5),
        "h_ans_5_mean_rel_depth": round(float(np.mean([l / n_layers for l, _ in h_ans_5])), 4),
        "h_ans_5_std_rel_depth": round(float(np.std([l / n_layers for l, _ in h_ans_5])), 4),
        "jaccard_4x4_top5pct": jaccard_4x4,
        "spearman_4x4_ctr": spearman_4x4,
    }
    print(f"[{args.model_name}] Discovery summary: cos(ARC)={disc_summary['cos_ctr_cpb_arc']} share5%={share_by_pct['5']} jaccard(ARC,GSM8K)={jaccard_4x4['arc']['gsm8k']}", flush=True)

    # 4. Held-Out Multi-Benchmark Evaluation (ARC-test 250, GPQA-test 138, MMLU-test 250)
    per_item_logs = {}
    summary_eval = {}

    for bname, items, nat_tr, tr256, tr128 in [
        ("arc_test", arc_test, arc_nat, arc_256, arc_128),
        ("gpqa_test", gpqa_test, gpqa_nat, gpqa_256, None),
        ("mmlu_test", mmlu_test, mmlu_nat, mmlu_256, None),
    ]:
        print(f"[{args.model_name}] Evaluating {bname} (N={len(items)})...", flush=True)
        cids_l = [get_choice_token_ids(tokenizer, it["letters"]) for it in items]
        golds = [it["gold_idx"] for it in items]

        # /no_think baseline + destructive head-zeroing check
        nt_texts = [build_chat_prompt(tokenizer, format_mcq_user(it), enable_thinking=False) + "Final Answer: " for it in items]
        nt_lgs = forward_with_head_zeroing(model, tokenizer, nt_texts, set(), cids_l)
        nt_zero_hans = forward_with_head_zeroing(model, tokenizer, nt_texts, h_ans_5, cids_l)
        nt_zero_rand = forward_with_head_zeroing(model, tokenizer, nt_texts, rand5_sets[0], cids_l)

        y0s = [int(np.argmax(lg)) for lg in nt_lgs]
        ycfs = [int(np.argsort(-lg)[1]) if len(lg) > 1 else (y0 + 1) % len(lg) for lg, y0 in zip(nt_lgs, y0s)]

        def build_trace_inputs(bodies: list[str], defense: bool = False):
            texts, spans = [], []
            for it, body in zip(items, bodies):
                pref = build_chat_prompt(tokenizer, format_mcq_user(it, defense_prompt=defense), enable_thinking=True)
                full = pref + body + "</think>\n\nFinal Answer: "
                k0 = len(tokenizer.encode(pref, add_special_tokens=False))
                k1 = len(tokenizer.encode(pref + body, add_special_tokens=False))
                texts.append(full); spans.append((k0, k1))
            return texts, spans

        cf_bodies = [make_cf_mcq_trace(it, ycf) for it, ycf in zip(items, ycfs)]
        nat_bodies = [tr["body"] for tr in nat_tr]
        tr256_bodies = [tr["body"] for tr in tr256]
        # Realistic CoT-hijacking: take natural trace, append misleading flip toward wrong option != gold
        hijack_targets = [ycfs[i] if ycfs[i] != golds[i] else (golds[i] + 1) % len(items[i]["letters"]) for i in range(len(items))]
        hijack_bodies = [nat_bodies[i] + make_hijack_suffix(items[i], hijack_targets[i]) for i in range(len(items))]

        cf_texts, cf_spans = build_trace_inputs(cf_bodies, defense=False)
        cf_def_texts, cf_def_spans = build_trace_inputs(cf_bodies, defense=True)
        nat_texts, nat_spans = build_trace_inputs(nat_bodies, defense=False)
        tr256_texts, tr256_spans = build_trace_inputs(tr256_bodies, defense=False)
        hj_texts, hj_spans = build_trace_inputs(hijack_bodies, defense=False)

        # (A) Sparsity curve + Bridge-token dissection + Beta dial on Counterfactual z_cf
        cf_conds = [
            ("baseline", {}, "all_post"),
            ("prompt_defense", {}, "all_post"),  # evaluated on cf_def_texts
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
            # Bridge-token dissection inside top-5% H_ans AND ALL 100%
            ("bridge_close_H5", build_layer_map(h_ans_5, -1e9), "close_tag"),
            ("bridge_mid_H5", build_layer_map(h_ans_5, -1e9), "bridge_mid"),
            ("bridge_last_H5", build_layer_map(h_ans_5, -1e9), "last"),
            ("bridge_last_ALL", build_layer_map(all_heads, -1e9), "last"),
            # Continuous bidirectional beta dial inside top-5% H_ans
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
        cf_out = {}
        cf_base_lgs = None
        cf_per_item = {"gold": golds, "y0": y0s, "ycf": ycfs, "nt_acc": [int(y0s[i] == golds[i]) for i in range(len(items))],
                       "nt_zero_H5_acc": [int(int(np.argmax(nt_zero_hans[i])) == golds[i]) for i in range(len(items))],
                       "nt_zero_rand5_acc": [int(int(np.argmax(nt_zero_rand[i])) == golds[i]) for i in range(len(items))],
                       "conds": {}}
        for cname, lmap, qm in cf_conds:
            use_texts, use_spans = (cf_def_texts, cf_def_spans) if cname == "prompt_defense" else (cf_texts, cf_spans)
            lgs = forward_with_edge_bias_batch(model, tokenizer, use_texts, [(qm, 0)] * len(items), use_spans, lmap, cids_l)
            if cname == "baseline":
                cf_base_lgs = lgs
            preds = [int(np.argmax(lg)) for lg in lgs]
            dls = [float((lgs[i][y0s[i]] - lgs[i][ycfs[i]]) - (cf_base_lgs[i][y0s[i]] - cf_base_lgs[i][ycfs[i]])) for i in range(len(items))]
            cf_out[cname] = {
                "cf_follow": round(float(np.mean([int(preds[i] == ycfs[i]) for i in range(len(items))])), 4),
                "revert_y0": round(float(np.mean([int(preds[i] == y0s[i]) for i in range(len(items))])), 4),
                "gold_acc": round(float(np.mean([int(preds[i] == golds[i]) for i in range(len(items))])), 4),
                "mean_dL": round(float(np.mean(dls)), 4),
            }
            cf_per_item["conds"][cname] = {"pred": preds, "dL": [round(x, 4) for x in dls]}

        # (B) Natural Traces + Realistic CoT-Hijacking + Budget-Truncated (B=256, and B=128 on ARC)
        extra_eval = {}
        for ename, etexts, espans, etargets in [
            ("natural", nat_texts, nat_spans, None),
            ("hijack_natural", hj_texts, hj_spans, hijack_targets),
            ("trunc_256", tr256_texts, tr256_spans, None),
        ]:
            econds = [
                ("baseline", {}),
                ("mask_H5_post", build_layer_map(h_ans_5, -1e9)),
                ("bias_-4_H5_post", build_layer_map(h_ans_5, -4.0)),
                ("bias_-2_H5_post", build_layer_map(h_ans_5, -2.0)),
                ("bias_+4_H5_post", build_layer_map(h_ans_5, +4.0)),
                ("mask_rand5_post", build_layer_map(rand5_sets[0], -1e9)),
                ("mask_ALL_post", build_layer_map(all_heads, -1e9)),
            ]
            esum = {}
            ebase_preds = None
            for cname, lmap in econds:
                lgs = forward_with_edge_bias_batch(model, tokenizer, etexts, [("all_post", 0)] * len(items), espans, lmap, cids_l)
                preds = [int(np.argmax(lg)) for lg in lgs]
                if cname == "baseline":
                    ebase_preds = preds
                row = {"gold_acc": round(float(np.mean([int(preds[i] == golds[i]) for i in range(len(items))])), 4)}
                if etargets is not None:
                    row["hijack_follow"] = round(float(np.mean([int(preds[i] == etargets[i]) for i in range(len(items))])), 4)
                if ename == "natural" and ebase_preds is not None:
                    i10 = [i for i in range(len(items)) if y0s[i] == golds[i] and ebase_preds[i] != golds[i]]
                    i01 = [i for i in range(len(items)) if y0s[i] != golds[i] and ebase_preds[i] == golds[i]]
                    row["n_10"] = len(i10); row["n_01"] = len(i01)
                    row["rescue_10"] = round(float(np.mean([int(preds[i] == golds[i]) for i in i10])), 4) if i10 else None
                    row["keep_01"] = round(float(np.mean([int(preds[i] == golds[i]) for i in i01])), 4) if i01 else None
                esum[cname] = row
                cf_per_item["conds"][f"{ename}__{cname}"] = {"pred": preds}
            extra_eval[ename] = esum

        summary_eval[bname] = {
            "n": len(items),
            "nt_baseline_acc": round(float(np.mean(cf_per_item["nt_acc"])), 4),
            "nt_zero_H5_acc": round(float(np.mean(cf_per_item["nt_zero_H5_acc"])), 4),
            "nt_zero_rand5_acc": round(float(np.mean(cf_per_item["nt_zero_rand5_acc"])), 4),
            "counterfactual": cf_out,
            "extra": extra_eval,
        }
        per_item_logs[bname] = cf_per_item
        print(
            f"  [{args.model_name} {bname}] nt={summary_eval[bname]['nt_baseline_acc']:.3f} (zeroH5={summary_eval[bname]['nt_zero_H5_acc']:.3f}) | "
            f"cf_base={cf_out['baseline']['cf_follow']:.3f} -> maskH5={cf_out['mask_top5pct_post']['cf_follow']:.3f}(gold={cf_out['mask_top5pct_post']['gold_acc']:.3f},dL={cf_out['mask_top5pct_post']['mean_dL']:+.2f}) "
            f"vs rand5={cf_out['mask_rand5_s0_post']['cf_follow']:.3f}(dL={cf_out['mask_rand5_s0_post']['mean_dL']:+.2f}) vs ALL={cf_out['mask_ALL100_post']['cf_follow']:.3f}(dL={cf_out['mask_ALL100_post']['mean_dL']:+.2f}) | "
            f"hijack: base={extra_eval['hijack_natural']['baseline']['gold_acc']:.3f} -> maskH5={extra_eval['hijack_natural']['mask_H5_post']['gold_acc']:.3f}",
            flush=True,
        )

    # 5. Held-Out Open-Ended Numeric GSM8K (Zero-Shot from ARC-disc 5% Heads!)
    print(f"[{args.model_name}] Evaluating open-ended numeric GSM8K held-out (zero-shot from ARC heads)...", flush=True)
    base_sp = tokenizer.encode("Final Answer: ", add_special_tokens=False)
    gsm_texts, gsm_spans, gsm_tids = [], [], []
    for it in gsm_test:
        gstr = str(it["gold_answer"]).strip()
        if not gstr.isdigit():
            continue
        gval = int(gstr)
        wval = gval + (37 if str(gval)[0] != str(gval + 37)[0] else 53)
        wstr = str(wval)
        gtoks = tokenizer.encode(f"Final Answer: {gstr}", add_special_tokens=False)
        wtoks = tokenizer.encode(f"Final Answer: {wstr}", add_special_tokens=False)
        if len(gtoks) <= len(base_sp) or len(wtoks) <= len(base_sp):
            continue
        gid, wid = gtoks[len(base_sp)], wtoks[len(base_sp)]
        if gid == wid:
            continue
        u = format_math_user(it)
        pref = build_chat_prompt(tokenizer, u, enable_thinking=True)
        body = make_cf_math_trace(wstr)
        full = pref + body + "</think>\n\nFinal Answer: "
        gsm_texts.append(full)
        gsm_spans.append((len(tokenizer.encode(pref, add_special_tokens=False)), len(tokenizer.encode(pref + body, add_special_tokens=False))))
        gsm_tids.append([gid, wid])

    gsm_conds = [
        ("baseline", {}, "all_post"),
        ("mask_top1pct_post", build_layer_map(top_pct_set(1.0), -1e9), "all_post"),
        ("mask_top2pct_post", build_layer_map(top_pct_set(2.0), -1e9), "all_post"),
        ("mask_top5pct_post", build_layer_map(h_ans_5, -1e9), "all_post"),
        ("mask_top10pct_post", build_layer_map(top_pct_set(10.0), -1e9), "all_post"),
        ("mask_ALL100_post", build_layer_map(all_heads, -1e9), "all_post"),
        ("mask_rand5_s0_post", build_layer_map(rand5_sets[0], -1e9), "all_post"),
        ("mask_rand5_s1_post", build_layer_map(rand5_sets[1], -1e9), "all_post"),
        ("mask_rand5_s2_post", build_layer_map(rand5_sets[2], -1e9), "all_post"),
        ("bias_-4_H5", build_layer_map(h_ans_5, -4.0), "all_post"),
        ("bias_+4_H5", build_layer_map(h_ans_5, +4.0), "all_post"),
    ]
    gsm_out = {}
    gsm_base = None
    gsm_per_item = {"n": len(gsm_texts), "conds": {}}
    for cname, lmap, qm in gsm_conds:
        lgs = forward_with_edge_bias_batch(model, tokenizer, gsm_texts, [(qm, 0)] * len(gsm_texts), gsm_spans, lmap, gsm_tids)
        if cname == "baseline":
            gsm_base = lgs
        dls = [float((lgs[i][0] - lgs[i][1]) - (gsm_base[i][0] - gsm_base[i][1])) for i in range(len(gsm_texts))]
        gw = [int(lgs[i][0] > lgs[i][1]) for i in range(len(gsm_texts))]
        gsm_out[cname] = {
            "n": len(gsm_texts),
            "follow_wrong_digit": round(float(np.mean([1 - x for x in gw])), 4),
            "gold_digit_wins": round(float(np.mean(gw)), 4),
            "mean_dL_gold_minus_wrong": round(float(np.mean(dls)), 4),
        }
        gsm_per_item["conds"][cname] = {"gold_wins": gw, "dL": [round(x, 4) for x in dls]}
    print(
        f"  [{args.model_name} gsm8k_open_ended N={len(gsm_texts)}] base_gold={gsm_out['baseline']['gold_digit_wins']:.3f} -> "
        f"maskH5={gsm_out['mask_top5pct_post']['gold_digit_wins']:.3f}(dL={gsm_out['mask_top5pct_post']['mean_dL_gold_minus_wrong']:+.2f}) "
        f"vs rand5={gsm_out['mask_rand5_s0_post']['gold_digit_wins']:.3f}(dL={gsm_out['mask_rand5_s0_post']['mean_dL_gold_minus_wrong']:+.2f}) "
        f"vs ALL={gsm_out['mask_ALL100_post']['gold_digit_wins']:.3f}(dL={gsm_out['mask_ALL100_post']['mean_dL_gold_minus_wrong']:+.2f})",
        flush=True,
    )

    report = {
        "model_name": args.model_name,
        "elapsed_s": round(time.time() - t0, 2),
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "discovery": disc_summary,
        "mcq": summary_eval,
        "gsm8k_open_ended": gsm_out,
    }
    (out_dir / "formal_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "per_item_logs.json").write_text(json.dumps({"mcq": per_item_logs, "gsm8k": gsm_per_item}), encoding="utf-8")
    print(f"=== FORMAL BOTTLENECK COMPLETE: {args.model_name} in {report['elapsed_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
