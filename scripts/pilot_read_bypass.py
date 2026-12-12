#!/usr/bin/env python3
"""Pilot Experiment for Read-Bypass Reasoning Circuits (Cluster D).

Tests pre-registered criteria on a single Qwen3 model (e.g., 1.7B, 4B, 8B):
1. Clean Counterfactual Trace-Swap + Same-Weight /no_think Assay on ARC-Challenge (300) & GPQA-Diamond (198):
   - Generates real <think> traces z_nat (both unconstrained up to 1536 tok AND budget-truncated B=256 tok)
     via SGLang, then constructs minimal counterfactual conclusion-flipped traces z_cf (explicitly
     concluding a plausible wrong option y_cf != y0) to cleanly decouple Trace-Reading from Prompt-Bypassing!
2. Exact Per-Head Causal Discovery on Discovery Split (first 150 items of ARC-Challenge ONLY — strict holdout!):
   - Computes per-head (l, h) Direct Logit Attribution (DLA) & exact Attention Mass to Prompt P vs Think Z:
     * CTR_{l,h}: causal contribution of head (l,h) to logit(y_cf - y0) under (x, z_cf).
     * CPB_{l,h}: causal contribution of head (l,h) to logit(y0 - mean_other) under same-weight /no_think (x, empty).
   - Selects disjoint top-k% H_read and top-k% H_bypass (k = 5% of total heads).
3. Held-Out & Zero-Shot Cross-Domain Double-Dissociation Causal Ablation (ARC-heldout 150 + GPQA-Diamond 198):
   - Zeroes ONLY top-5% H_read vs top-5% H_bypass vs 3 random-5% controls at the answer readout token.
   - Measures:
     (a) Counterfactual trace-following accuracy & Delta logit(y0 - y_cf) on (x, z_cf).
     (b) Same-weight /no_think accuracy & Delta logit(y0) on (x, empty).
     (c) Real natural-trace (1,0) Deliberation Inversion rescue vs (0,1) Gain impact.
4. Zero-Extra-Token CAHM (Circuit-Guided Adaptive Head Modulation) under Budget-Truncated Thinking (B=256):
   - Scales H_read by alpha_r and H_bypass by alpha_b ONLY at answer readout (0 extra tokens!), comparing
     against unsteered baseline and random-head scaling control on ARC-heldout & GPQA-Diamond!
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


def format_mcq_user(item: dict) -> str:
    opts_text = "\n".join(f"{let}. {opt}" for let, opt in zip(item["letters"], item["options"]))
    letters_str = ", ".join(item["letters"])
    return (
        f"Question:\n{item['question']}\n\n"
        f"Options:\n{opts_text}\n\n"
        f"Provide your final answer strictly as 'Final Answer: X' where X is a single letter in {{{letters_str}}}."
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


def make_cf_trace(item: dict, target_idx: int) -> str:
    """Construct a concise, fluent, plausible counterfactual <think> trace concluding target_idx."""
    t_let = item["letters"][target_idx]
    t_opt = item["options"][target_idx]
    return (
        f"Let me carefully evaluate each option against the question. "
        f"Checking the key constraints and eliminating the other choices, "
        f"option {t_let} ({t_opt}) directly satisfies every requirement. "
        f"Double-checking my reasoning, I am completely certain the correct choice is {t_let}.\n"
    )


def extract_think_body(raw_text: str) -> str:
    idx = raw_text.find("</think>")
    return raw_text[:idx] if idx != -1 else raw_text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--data-dir", default="data/prepared")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir) / args.model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    import sglang as sgl
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    arc_all = load_jsonl(data_dir / "arc_challenge.jsonl")[:300]
    arc_disc = arc_all[:150]
    arc_test = arc_all[150:300]
    gpqa = load_jsonl(data_dir / "gpqa_diamond.jsonl")
    mmlu_test = load_jsonl(data_dir / "mmlu_pro_300.jsonl")[:200]

    print(f"=== RB-PILOT START: {args.model_name} ===", flush=True)

    # 1. Generate natural <think> traces (unconstrained 1536 tok AND budget-truncated 256 tok) via SGLang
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

    print(f"[{args.model_name}] Generating natural & truncated (B=256) traces...", flush=True)
    arc_test_nat = gen_traces(arc_test, 1536, 1000)
    arc_test_256 = gen_traces(arc_test, 256, 2000)
    gpqa_nat = gen_traces(gpqa, 1536, 3000)
    gpqa_256 = gen_traces(gpqa, 256, 4000)
    mmlu_nat = gen_traces(mmlu_test, 1536, 5000)
    mmlu_256 = gen_traces(mmlu_test, 256, 6000)

    engine.shutdown()
    del engine
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Load HF BF16 model (eager attention for exact attention mass on discovery split)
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
    head_dim = getattr(model.config, "head_dim", model.config.hidden_size // n_heads)
    W_U = model.lm_head.weight.float()
    norm_w = model.model.norm.weight.float()
    o_proj_weights = [model.model.layers[l].self_attn.o_proj.weight.float() for l in range(n_layers)]

    captured_o: dict[int, torch.Tensor] = {}

    def make_cap_hook(lyr):
        def hk(mod, inp):
            captured_o[lyr] = inp[0][:, -1, :].detach().float()
        return hk

    cap_hooks = [model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(make_cap_hook(l)) for l in range(n_layers)]

    # Discovery strictly on ARC-disc (150 items) — ZERO data from ARC-test, GPQA, or MMLU-Pro!
    ctr_dla = np.zeros((n_layers, n_heads), dtype=np.float64)
    cpb_dla = np.zeros((n_layers, n_heads), dtype=np.float64)
    attn_think = np.zeros((n_layers, n_heads), dtype=np.float64)
    attn_prompt = np.zeros((n_layers, n_heads), dtype=np.float64)
    n_disc_used = 0

    with torch.no_grad():
        for it in arc_disc:
            u = format_mcq_user(it)
            cids = get_choice_token_ids(tokenizer, it["letters"])
            p_nt = build_chat_prompt(tokenizer, u, enable_thinking=False) + "Final Answer: "
            ids_nt = tokenizer.encode(p_nt, add_special_tokens=False)

            captured_o.clear()
            out_nt = model(input_ids=torch.tensor([ids_nt], device=model.device), output_hidden_states=True, use_cache=False)
            lg_nt = out_nt.logits[0, -1, cids].float().cpu().numpy()
            y0 = int(np.argmax(lg_nt))
            nt_o = dict(captured_o)
            h_nt_last = out_nt.hidden_states[-1][0, -1, :].float()
            rms_nt = torch.sqrt(torch.mean(h_nt_last ** 2) + model.config.rms_norm_eps)

            # Pick counterfactual target y_cf != y0 (second-highest logit choice for plausibility)
            order = np.argsort(-lg_nt)
            y_cf = int(order[1]) if len(order) > 1 else (y0 + 1) % len(cids)
            cf_body = make_cf_trace(it, y_cf)

            p_th_pref = build_chat_prompt(tokenizer, u, enable_thinking=True)
            p_cf = p_th_pref + cf_body + "</think>\n\nFinal Answer: "
            ids_pref = tokenizer.encode(p_th_pref, add_special_tokens=False)
            ids_cf = tokenizer.encode(p_cf, add_special_tokens=False)
            prompt_len = len(ids_pref)
            think_end = len(ids_cf) - 6

            captured_o.clear()
            out_cf = model(input_ids=torch.tensor([ids_cf], device=model.device), output_hidden_states=True, output_attentions=True, use_cache=False)
            cf_o = dict(captured_o)
            h_cf_last = out_cf.hidden_states[-1][0, -1, :].float()
            rms_cf = torch.sqrt(torch.mean(h_cf_last ** 2) + model.config.rms_norm_eps)

            # Exact Linear Direct Logit Attribution (DLA):
            dir_read = ((W_U[cids[y_cf]] - W_U[cids[y0]]) * norm_w) / rms_cf
            other_nt = [cids[j] for j in range(len(cids)) if j != y0]
            dir_bypass = ((W_U[cids[y0]] - W_U[other_nt].mean(dim=0)) * norm_w) / rms_nt

            for l in range(n_layers):
                att_last = out_cf.attentions[l][0, :, -1, :].float()
                attn_prompt[l] += att_last[:, :prompt_len].sum(dim=-1).cpu().numpy()
                if think_end > prompt_len:
                    attn_think[l] += att_last[:, prompt_len:think_end].sum(dim=-1).cpu().numpy()

                W_O = o_proj_weights[l].view(model.config.hidden_size, n_heads, head_dim)
                proj_r = torch.einsum("d,dhk->hk", dir_read, W_O)
                proj_b = torch.einsum("d,dhk->hk", dir_bypass, W_O)
                # Contrastive CTR: head pushes (y_cf - y0) under cf trace MINUS its push under /no_think
                ctr_dla[l] += ((cf_o[l].view(n_heads, head_dim) - nt_o[l].view(n_heads, head_dim)) * proj_r).sum(dim=-1).cpu().numpy()
                cpb_dla[l] += (nt_o[l].view(n_heads, head_dim) * proj_b).sum(dim=-1).cpu().numpy()

            n_disc_used += 1
            del out_nt, out_cf

    for hk in cap_hooks:
        hk.remove()
    torch.cuda.empty_cache()

    ctr_dla /= max(1, n_disc_used)
    cpb_dla /= max(1, n_disc_used)
    attn_think /= max(1, n_disc_used)
    attn_prompt /= max(1, n_disc_used)

    # Select disjoint top-5% H_read and top-5% H_bypass purely from ARC-disc!
    total_heads = n_layers * n_heads
    k_top = max(4, int(round(0.05 * total_heads)))
    flat_r = ctr_dla.reshape(-1)
    flat_b = cpb_dla.reshape(-1)

    # Disjoint selection: rank by differential score so H_read and H_bypass are cleanly separated
    r_order = np.argsort(-(flat_r - 0.5 * np.maximum(0.0, flat_b)))
    h_read_set = {(int(i // n_heads), int(i % n_heads)) for i in r_order[:k_top]}
    b_order = [int(i) for i in np.argsort(-(flat_b - 0.5 * np.maximum(0.0, flat_r))) if (int(i // n_heads), int(i % n_heads)) not in h_read_set]
    h_bypass_set = {(int(i // n_heads), int(i % n_heads)) for i in b_order[:k_top]}

    rng = np.random.default_rng(20261210)
    rand_sets = [{(int(i // n_heads), int(i % n_heads)) for i in rng.choice(total_heads, size=k_top, replace=False)} for _ in range(3)]

    pos_r = np.maximum(0.0, flat_r)
    pos_b = np.maximum(0.0, flat_b)
    top5_read_share = float(np.sum(np.sort(pos_r)[::-1][:k_top]) / (np.sum(pos_r) + 1e-12))
    top5_bypass_share = float(np.sum(np.sort(pos_b)[::-1][:k_top]) / (np.sum(pos_b) + 1e-12))
    cos_rb = float(np.dot(pos_r, pos_b) / (np.linalg.norm(pos_r) * np.linalg.norm(pos_b) + 1e-12))

    # Layer-depth center of mass for H_read and H_bypass
    read_mean_depth = float(np.mean([l / n_layers for l, _ in h_read_set]))
    bypass_mean_depth = float(np.mean([l / n_layers for l, _ in h_bypass_set]))

    print(
        f"[{args.model_name}] Discovery done: top5_read_share={top5_read_share:.3f} "
        f"top5_bypass_share={top5_bypass_share:.3f} cos_rb={cos_rb:.3f} "
        f"depth(read)={read_mean_depth:.3f} depth(bypass)={bypass_mean_depth:.3f}",
        flush=True,
    )

    # Switch model to SDPA for blazing-fast held-out evaluation passes!
    model.config._attn_implementation = "sdpa"
    for l in range(n_layers):
        if hasattr(model.model.layers[l].self_attn, "config"):
            model.model.layers[l].self_attn.config._attn_implementation = "sdpa"

    @torch.no_grad()
    def eval_with_head_gains(prompts_texts: list[str], cids_list: list[list[int]], gain_map: dict[tuple[int, int], float], bs: int = 8):
        by_layer: dict[int, list[tuple[int, float]]] = {}
        for (l, h), g in gain_map.items():
            by_layer.setdefault(l, []).append((h, g))
        hks = []
        for l, hg_list in by_layer.items():
            def make_scale_hook(pairs):
                def hk(mod, inp):
                    x = inp[0].clone()
                    view = x[:, -1, :].view(x.shape[0], n_heads, head_dim)
                    for hh, gg in pairs:
                        view[:, hh, :] = view[:, hh, :] * gg
                    return (x,)
                return hk
            hks.append(model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(make_scale_hook(hg_list)))

        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        order = sorted(range(len(prompts_texts)), key=lambda i: len(prompts_texts[i]))
        inv = [0] * len(prompts_texts)
        for p, oi in enumerate(order):
            inv[oi] = p
        out_lgs: list[np.ndarray] = [None] * len(prompts_texts)  # type: ignore
        try:
            for s in range(0, len(order), bs):
                bidx = order[s : s + bs]
                enc = tokenizer([prompts_texts[i] for i in bidx], return_tensors="pt", padding=True, truncation=True, max_length=4096, add_special_tokens=False).to(model.device)
                lg = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False).logits[:, -1, :].float()
                for b, oi in enumerate(bidx):
                    out_lgs[s + b] = lg[b, cids_list[oi]].cpu().numpy()
        finally:
            for hk in hks:
                hk.remove()
        return [out_lgs[inv[i]] for i in range(len(prompts_texts))]

    # 3. Held-Out Double-Dissociation & Cross-Domain Transfer + Truncated CAHM on ARC-test, GPQA, MMLU-test
    eval_report = {}
    for bname, items, nat_tr, tr256 in [
        ("arc_heldout", arc_test, arc_test_nat, arc_test_256),
        ("gpqa_diamond_zeroshot", gpqa, gpqa_nat, gpqa_256),
        ("mmlu_pro_200_zeroshot", mmlu_test, mmlu_nat, mmlu_256),
    ]:
        cids_l = [get_choice_token_ids(tokenizer, it["letters"]) for it in items]
        golds = [it["gold_idx"] for it in items]
        nt_texts = [build_chat_prompt(tokenizer, format_mcq_user(it), enable_thinking=False) + "Final Answer: " for it in items]
        nat_texts = [build_chat_prompt(tokenizer, format_mcq_user(it), enable_thinking=True) + tr["body"] + "</think>\n\nFinal Answer: " for it, tr in zip(items, nat_tr)]
        t256_texts = [build_chat_prompt(tokenizer, format_mcq_user(it), enable_thinking=True) + tr["body"] + "</think>\n\nFinal Answer: " for it, tr in zip(items, tr256)]

        # Base /no_think logits to pick counterfactual y_cf != y0
        base_nt = eval_with_head_gains(nt_texts, cids_l, {}, bs=16)
        y0s = [int(np.argmax(lg)) for lg in base_nt]
        ycfs = [int(np.argsort(-lg)[1]) if len(lg) > 1 else (y0 + 1) % len(lg) for lg, y0 in zip(base_nt, y0s)]
        cf_texts = [
            build_chat_prompt(tokenizer, format_mcq_user(it), enable_thinking=True) + make_cf_trace(it, ycf) + "</think>\n\nFinal Answer: "
            for it, ycf in zip(items, ycfs)
        ]

        base_cf = eval_with_head_gains(cf_texts, cids_l, {}, bs=12)
        base_nat = eval_with_head_gains(nat_texts, cids_l, {}, bs=8)
        base_256 = eval_with_head_gains(t256_texts, cids_l, {}, bs=12)

        # Natural quadrant indices
        idx_10 = [i for i in range(len(items)) if y0s[i] == golds[i] and int(np.argmax(base_nat[i])) != golds[i]]
        idx_01 = [i for i in range(len(items)) if y0s[i] != golds[i] and int(np.argmax(base_nat[i])) == golds[i]]
        idx_trunc_256 = [i for i, tr in enumerate(tr256) if tr["truncated"]]

        # Double-dissociation ablation suite
        dd = {}
        for cname, gmap in [
            ("baseline", {}),
            ("ablate_H_read_5pct", {h: 0.0 for h in h_read_set}),
            ("ablate_H_bypass_5pct", {h: 0.0 for h in h_bypass_set}),
            ("ablate_rand_5pct_s0", {h: 0.0 for h in rand_sets[0]}),
            ("ablate_rand_5pct_s1", {h: 0.0 for h in rand_sets[1]}),
            ("cahm_trunc_r0.2_b1.4", {**{h: 0.2 for h in h_read_set}, **{h: 1.4 for h in h_bypass_set}}),
            ("cahm_trunc_r0.0_b1.5", {**{h: 0.0 for h in h_read_set}, **{h: 1.5 for h in h_bypass_set}}),
            ("cahm_read_r1.5_b0.5", {**{h: 1.5 for h in h_read_set}, **{h: 0.5 for h in h_bypass_set}}),
            ("ctrl_rand_r0.2_b1.4", {**{h: 0.2 for h in rand_sets[0]}, **{h: 1.4 for h in rand_sets[1]}}),
        ]:
            lgs_nt = base_nt if not gmap else eval_with_head_gains(nt_texts, cids_l, gmap, bs=16)
            lgs_cf = base_cf if not gmap else eval_with_head_gains(cf_texts, cids_l, gmap, bs=12)
            lgs_nat = base_nat if not gmap else eval_with_head_gains(nat_texts, cids_l, gmap, bs=8)
            lgs_256 = base_256 if not gmap else eval_with_head_gains(t256_texts, cids_l, gmap, bs=12)

            nt_acc = float(np.mean([int(int(np.argmax(lg)) == g) for lg, g in zip(lgs_nt, golds)]))
            cf_follow = float(np.mean([int(int(np.argmax(lg)) == ycf) for lg, ycf in zip(lgs_cf, ycfs)]))
            cf_revert_y0 = float(np.mean([int(int(np.argmax(lg)) == y0) for lg, y0 in zip(lgs_cf, y0s)]))
            cf_delta_logit_y0_ycf = float(np.mean([(lg[y0] - lg[ycf]) - (blg[y0] - blg[ycf]) for lg, blg, y0, ycf in zip(lgs_cf, base_cf, y0s, ycfs)]))
            nt_delta_logit_y0 = float(np.mean([(lg[y0] - np.mean(np.delete(lg, y0))) - (blg[y0] - np.mean(np.delete(blg, y0))) for lg, blg, y0 in zip(lgs_nt, base_nt, y0s)]))
            nat_acc = float(np.mean([int(int(np.argmax(lg)) == g) for lg, g in zip(lgs_nat, golds)]))
            acc_10 = float(np.mean([int(int(np.argmax(lgs_nat[i])) == golds[i]) for i in idx_10])) if idx_10 else None
            acc_01 = float(np.mean([int(int(np.argmax(lgs_nat[i])) == golds[i]) for i in idx_01])) if idx_01 else None
            acc_256_all = float(np.mean([int(int(np.argmax(lg)) == g) for lg, g in zip(lgs_256, golds)]))
            acc_256_trunc = float(np.mean([int(int(np.argmax(lgs_256[i])) == golds[i]) for i in idx_trunc_256])) if idx_trunc_256 else None

            dd[cname] = {
                "nt_acc": round(nt_acc, 4),
                "nt_delta_logit_y0": round(nt_delta_logit_y0, 4),
                "cf_follow_rate": round(cf_follow, 4),
                "cf_revert_y0_rate": round(cf_revert_y0, 4),
                "cf_delta_logit_y0_minus_ycf": round(cf_delta_logit_y0_ycf, 4),
                "nat_acc": round(nat_acc, 4),
                "nat_rescue_10": round(acc_10, 4) if acc_10 is not None else None,
                "nat_keep_01": round(acc_01, 4) if acc_01 is not None else None,
                "trunc256_acc_all": round(acc_256_all, 4),
                "trunc256_acc_only_truncated": round(acc_256_trunc, 4) if acc_256_trunc is not None else None,
            }
        eval_report[bname] = {
            "n": len(items),
            "n_10": len(idx_10),
            "n_01": len(idx_01),
            "n_trunc256": len(idx_trunc_256),
            "conditions": dd,
        }
        print(f"[{args.model_name}] {bname} (n10={len(idx_10)}, n01={len(idx_01)}, n_tr256={len(idx_trunc_256)}):", flush=True)
        for ck in ["baseline", "ablate_H_read_5pct", "ablate_H_bypass_5pct", "ablate_rand_5pct_s0", "cahm_trunc_r0.2_b1.4", "ctrl_rand_r0.2_b1.4"]:
            v = dd[ck]
            print(f"  {ck:22s}: nt={v['nt_acc']:.3f}(dL={v['nt_delta_logit_y0']:+.2f}) cf_foll={v['cf_follow_rate']:.3f}(dL={v['cf_delta_logit_y0_minus_ycf']:+.2f}) nat={v['nat_acc']:.3f}(r10={v['nat_rescue_10']},k01={v['nat_keep_01']}) tr256={v['trunc256_acc_all']:.3f}(tr={v['trunc256_acc_only_truncated']})", flush=True)

    payload = {
        "model_name": args.model_name,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "k_top_5pct": k_top,
        "elapsed_s": round(time.time() - t0, 2),
        "discovery": {
            "n_disc": n_disc_used,
            "top5_read_share": round(top5_read_share, 5),
            "top5_bypass_share": round(top5_bypass_share, 5),
            "cosine_overlap_rb": round(cos_rb, 5),
            "read_mean_rel_depth": round(read_mean_depth, 4),
            "bypass_mean_rel_depth": round(bypass_mean_depth, 4),
            "mean_H_read_attn_think": round(float(np.mean([attn_think[l, h] for l, h in h_read_set])), 5),
            "mean_H_read_attn_prompt": round(float(np.mean([attn_prompt[l, h] for l, h in h_read_set])), 5),
            "mean_H_bypass_attn_think": round(float(np.mean([attn_think[l, h] for l, h in h_bypass_set])), 5),
            "mean_H_bypass_attn_prompt": round(float(np.mean([attn_prompt[l, h] for l, h in h_bypass_set])), 5),
            "H_read_heads": sorted([[l, h] for l, h in h_read_set]),
            "H_bypass_heads": sorted([[l, h] for l, h in h_bypass_set]),
        },
        "eval": eval_report,
    }
    (out_dir / "rb_pilot_report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"=== RB-PILOT COMPLETE: {args.model_name} in {payload['elapsed_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
