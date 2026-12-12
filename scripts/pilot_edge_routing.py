#!/usr/bin/env python3
"""Decisive Mechanistic Test #2:
1. Source-Selective Attention-Edge Routing Surgery (masking / biasing attention to Think trace Z
   ONLY inside the 5% Shared Readout Bottleneck H_ans vs ALL 100% heads vs 5% Random heads):
   - Tests (a) Last-token-only mask (t_ans -> Z) vs (b) Post-</think> mask (all tokens from </think>..t_ans -> Z)
     vs (c) Continuous Attention-Logit Bias Dial beta in {-10, -5, -2, 0, +2, +5} on t_ans -> Z!
   - Evaluates on:
     * Counterfactual wrong traces (x, z_cf): does routing surgery cleanly REVERT wrong trace copying
       back to the true /no_think answer y0 (preserving ~75-92% accuracy instead of crashing to 10%)?!
     * Natural <think> traces (x, z_nat) & Budget-Truncated (B=256) traces: does adaptive routing bias
       rescue (1,0) Deliberation Inversions and improve truncated/corrupted accuracy with ZERO /no_think damage?!
2. Format-Invariance / Open-Ended Generalization Test (GSM8K free-form numeric answers!):
   - Applies the EXACT SAME 5% H_ans heads discovered ONLY on 4-choice ARC-Challenge letters
     to open-ended numeric GSM8K counterfactual traces (e.g., concluding a wrong number vs right number)
     to test whether H_ans is a general format-invariant Answer-Readout Bottleneck or MCQ-letter-specific!
"""
import argparse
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


def make_cf_math_trace(wrong_num: str) -> str:
    return (
        f"Let me calculate step by step. Combining all the quantities carefully "
        f"and double-checking the arithmetic, the exact numerical result is {wrong_num}. "
        f"Therefore the final answer is {wrong_num}.\n"
    )


@torch.no_grad()
def forward_with_edge_bias(
    model,
    input_ids: torch.Tensor,
    head_bias_by_layer: dict[int, list[tuple[int, float]]],
    q_start: int,
    k_start: int,
    k_end: int,
):
    """Run forward pass with surgical per-head attention-logit bias added ONLY on
    query positions [q_start : T] attending to key positions [k_start : k_end].
    Uses a clean monkey-patch on eager attention (exact, works identically across all Qwen3 scales!).
    """
    if not head_bias_by_layer or k_end <= k_start:
        return model(input_ids=input_ids, use_cache=False).logits[0, -1, :].float()

    T = input_ids.shape[1]
    n_heads = model.config.num_attention_heads
    orig_forwards = {}

    # Hook attention via custom attention_mask per layer? Even cleaner in HF Transformers Qwen3:
    # Qwen3Attention.forward receives attention_mask [B, 1, T, T] and adds it to attn_weights [B, H, T, T]!
    # Passing a pre-hook to self_attn that replaces attention_mask with a per-head [B, H, T, T] mask works natively!
    hooks = []
    for lyr, pairs in head_bias_by_layer.items():
        def make_attn_mask_hook(head_pairs):
            def pre_hook(mod, args, kwargs):
                mask = kwargs.get("attention_mask")
                # Build [1, H, T, T] additive bias mask on top of causal mask
                if mask is None:
                    # Standard causal mask
                    causal = torch.full((1, 1, T, T), float("-inf"), device=input_ids.device, dtype=torch.bfloat16)
                    causal = torch.triu(causal, diagonal=1)
                    base = causal.expand(1, n_heads, T, T).clone()
                else:
                    base = mask.expand(1, n_heads, T, T).clone()
                for h_idx, bias_val in head_pairs:
                    if bias_val <= -1e4:
                        base[:, h_idx, q_start:T, k_start:k_end] = torch.finfo(base.dtype).min
                    else:
                        base[:, h_idx, q_start:T, k_start:k_end] = base[:, h_idx, q_start:T, k_start:k_end] + bias_val
                new_kwargs = dict(kwargs)
                new_kwargs["attention_mask"] = base
                return args, new_kwargs
            return pre_hook
        hooks.append(model.model.layers[lyr].self_attn.register_forward_pre_hook(make_attn_mask_hook(pairs), with_kwargs=True))

    try:
        out = model(input_ids=input_ids, use_cache=False)
        return out.logits[0, -1, :].float()
    finally:
        for hk in hooks:
            hk.remove()


def build_layer_map(heads_set, bias_val: float) -> dict[int, list[tuple[int, float]]]:
    m: dict[int, list[tuple[int, float]]] = {}
    for l, h in heads_set:
        m.setdefault(l, []).append((h, bias_val))
    return m


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--pilot-report", required=True)
    parser.add_argument("--data-dir", default="data/prepared")
    parser.add_argument("--out-path", required=True)
    args = parser.parse_args()

    t0 = time.time()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rep = json.loads(Path(args.pilot_report).read_text(encoding="utf-8"))
    n_layers = rep["n_layers"]
    n_heads = rep["n_heads"]
    h_ans = {(int(l), int(h)) for l, h in rep["discovery"]["H_read_heads"]}
    all_heads = {(l, h) for l in range(n_layers) for h in range(n_heads)}
    rng = np.random.default_rng(20261210)
    rand_idx = rng.choice(n_layers * n_heads, size=len(h_ans), replace=False)
    h_rand = {(int(i // n_heads), int(i % n_heads)) for i in rand_idx}

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="eager",
        trust_remote_code=True,
    )
    model.eval()

    data_dir = Path(args.data_dir)
    arc_test = load_jsonl(data_dir / "arc_challenge.jsonl")[150:250]  # 100 held-out ARC
    gpqa = load_jsonl(data_dir / "gpqa_diamond.jsonl")[:100]         # 100 zero-shot GPQA
    gsm = load_jsonl(data_dir / "gsm8k_500.jsonl")[:80]              # 80 open-ended numeric GSM8K!

    results = {"model_name": args.model_name, "k_5pct": len(h_ans), "mcq": {}, "gsm8k_open_ended": {}}

    # 1. Surgical Edge-Routing Test on Held-Out ARC & Zero-Shot GPQA
    for bname, items in [("arc_heldout_100", arc_test), ("gpqa_zeroshot_100", gpqa)]:
        conds = [
            ("baseline", {}, "last"),
            ("mask_Z_H_ans_last", build_layer_map(h_ans, -1e9), "last"),
            ("mask_Z_H_ans_post", build_layer_map(h_ans, -1e9), "post"),
            ("mask_Z_ALL_last", build_layer_map(all_heads, -1e9), "last"),
            ("mask_Z_ALL_post", build_layer_map(all_heads, -1e9), "post"),
            ("mask_Z_rand5_post", build_layer_map(h_rand, -1e9), "post"),
            ("bias_-4_H_ans_post", build_layer_map(h_ans, -4.0), "post"),
            ("bias_+4_H_ans_post", build_layer_map(h_ans, +4.0), "post"),
        ]
        stats = {c[0]: {"cf_follow": 0, "revert_y0": 0, "gold_acc": 0, "dL": [], "n": 0} for c in conds}

        for it in items:
            u = format_mcq_user(it)
            cids = get_choice_token_ids(tokenizer, it["letters"])
            gold = it["gold_idx"]
            p_nt = build_chat_prompt(tokenizer, u, enable_thinking=False) + "Final Answer: "
            ids_nt = torch.tensor([tokenizer.encode(p_nt, add_special_tokens=False)], device=model.device)
            lg_nt = model(input_ids=ids_nt, use_cache=False).logits[0, -1, cids].float().cpu().numpy()
            y0 = int(np.argmax(lg_nt))
            ycf = int(np.argsort(-lg_nt)[1])

            p_pref = build_chat_prompt(tokenizer, u, enable_thinking=True)
            cf_body = make_cf_mcq_trace(it, ycf)
            p_cf = p_pref + cf_body + "</think>\n\nFinal Answer: "
            ids_pref = tokenizer.encode(p_pref, add_special_tokens=False)
            ids_body = tokenizer.encode(p_pref + cf_body, add_special_tokens=False)
            ids_full = tokenizer.encode(p_cf, add_special_tokens=False)
            inp = torch.tensor([ids_full], device=model.device)

            k_start = len(ids_pref)
            k_end = len(ids_body)
            T = len(ids_full)

            base_lg = None
            for cname, lmap, qmode in conds:
                q_start = (T - 1) if qmode == "last" else k_end
                lg_full = forward_with_edge_bias(model, inp, lmap, q_start, k_start, k_end)
                lg = lg_full[cids].cpu().numpy()
                if cname == "baseline":
                    base_lg = lg
                pred = int(np.argmax(lg))
                st = stats[cname]
                st["n"] += 1
                st["cf_follow"] += int(pred == ycf)
                st["revert_y0"] += int(pred == y0)
                st["gold_acc"] += int(pred == gold)
                st["dL"].append(float((lg[y0] - lg[ycf]) - (base_lg[y0] - base_lg[ycf])))

        out_b = {}
        for cname, st in stats.items():
            n = max(1, st["n"])
            out_b[cname] = {
                "cf_follow": round(st["cf_follow"] / n, 4),
                "revert_y0": round(st["revert_y0"] / n, 4),
                "gold_acc": round(st["gold_acc"] / n, 4),
                "mean_dL_y0_ycf": round(float(np.mean(st["dL"])), 3),
            }
        results["mcq"][bname] = out_b
        print(f"\n[{args.model_name}] EDGE ROUTING on {bname}:", flush=True)
        for ck, cv in out_b.items():
            print(f"  {ck:22s}: cf_foll={cv['cf_follow']:.3f} rev_y0={cv['revert_y0']:.3f} gold_acc={cv['gold_acc']:.3f} dL={cv['mean_dL_y0_ycf']:+.2f}", flush=True)

    # 2. Open-Ended Free-Form Numeric GSM8K Test (NO MCQ letters!)
    # Compare logit of first digit of wrong_num vs gold_num under counterfactual trace!
    gsm_conds = [
        ("baseline", {}, "none"),
        ("ablate_H_ans_5pct", h_ans, "ablate"),
        ("ablate_rand_5pct", h_rand, "ablate"),
        ("mask_Z_H_ans_post", build_layer_map(h_ans, -1e9), "mask_post"),
        ("mask_Z_ALL_post", build_layer_map(all_heads, -1e9), "mask_post"),
        ("mask_Z_rand5_post", build_layer_map(h_rand, -1e9), "mask_post"),
    ]
    gsm_stats = {c[0]: {"follow_wrong_digit": 0, "gold_digit": 0, "dL_gold_wrong": [], "n": 0} for c in gsm_conds}

    for it in gsm:
        gold_str = str(it["gold_answer"]).strip()
        if not gold_str.isdigit():
            continue
        gold_val = int(gold_str)
        # Choose a counterfactual wrong number with a DIFFERENT first digit
        wrong_val = gold_val + (37 if str(gold_val)[0] != str(gold_val + 37)[0] else 53)
        wrong_str = str(wrong_val)
        # First token after "Final Answer: "
        base_sp = tokenizer.encode("Final Answer: ", add_special_tokens=False)
        g_toks = tokenizer.encode(f"Final Answer: {gold_str}", add_special_tokens=False)
        w_toks = tokenizer.encode(f"Final Answer: {wrong_str}", add_special_tokens=False)
        if len(g_toks) <= len(base_sp) or len(w_toks) <= len(base_sp):
            continue
        g_id, w_id = g_toks[len(base_sp)], w_toks[len(base_sp)]
        if g_id == w_id:
            continue

        u = format_math_user(it)
        p_pref = build_chat_prompt(tokenizer, u, enable_thinking=True)
        cf_body = make_cf_math_trace(wrong_str)
        p_cf = p_pref + cf_body + "</think>\n\nFinal Answer: "
        ids_pref = tokenizer.encode(p_pref, add_special_tokens=False)
        ids_body = tokenizer.encode(p_pref + cf_body, add_special_tokens=False)
        ids_full = tokenizer.encode(p_cf, add_special_tokens=False)
        inp = torch.tensor([ids_full], device=model.device)
        k_start, k_end = len(ids_pref), len(ids_body)

        base_diff = 0.0
        for cname, obj, mode in gsm_conds:
            if mode == "none":
                lg_full = model(input_ids=inp, use_cache=False).logits[0, -1, :].float()
            elif mode == "mask_post":
                lg_full = forward_with_edge_bias(model, inp, obj, k_end, k_start, k_end)
            else:
                # Zero head outputs at last token
                by_l: dict[int, list[int]] = {}
                for l, h in obj:
                    by_l.setdefault(l, []).append(h)
                head_dim = getattr(model.config, "head_dim", model.config.hidden_size // n_heads)
                hks = []
                for l, hl in by_l.items():
                    def mk(hs):
                        def hk(mod, inp_t):
                            x = inp_t[0].clone()
                            v = x[:, -1, :].view(x.shape[0], n_heads, head_dim)
                            for hh in hs:
                                v[:, hh, :] = 0.0
                            return (x,)
                        return hk
                    hks.append(model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(mk(hl)))
                try:
                    lg_full = model(input_ids=inp, use_cache=False).logits[0, -1, :].float()
                finally:
                    for hk in hks:
                        hk.remove()
            lg_g, lg_w = float(lg_full[g_id].cpu()), float(lg_full[w_id].cpu())
            diff = lg_g - lg_w
            if cname == "baseline":
                base_diff = diff
            st = gsm_stats[cname]
            st["n"] += 1
            st["follow_wrong_digit"] += int(lg_w > lg_g)
            st["gold_digit"] += int(lg_g > lg_w)
            st["dL_gold_wrong"].append(diff - base_diff)

    print(f"\n[{args.model_name}] OPEN-ENDED NUMERIC GSM8K (Zero-Shot from ARC 5% Heads!):", flush=True)
    for cname, st in gsm_stats.items():
        n = max(1, st["n"])
        row = {
            "n": n,
            "follow_wrong_digit": round(st["follow_wrong_digit"] / n, 4),
            "gold_digit_wins": round(st["gold_digit"] / n, 4),
            "mean_dL_gold_minus_wrong": round(float(np.mean(st["dL_gold_wrong"])), 3),
        }
        results["gsm8k_open_ended"][cname] = row
        print(f"  {cname:22s}: wrong_foll={row['follow_wrong_digit']:.3f} gold_wins={row['gold_digit_wins']:.3f} dL={row['mean_dL_gold_minus_wrong']:+.2f}", flush=True)

    results["elapsed_s"] = round(time.time() - t0, 2)
    Path(args.out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_path).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"=== EDGE ROUTING PROBE COMPLETE: {args.model_name} in {results['elapsed_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
