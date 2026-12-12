# Experimental protocol

[Overview](../README.md) · [Manuscript, sections 3–5 and appendix](../paper/shared-readout-bottleneck-v02.pdf) · [Analysis code](../scripts/build_paper_assets.py)

## 1. Choose a workflow

For a CPU-only audit, run [the verification procedure](../README.md#reproduction) from the repository root on Linux with Bash, GNU coreutils, diffutils and Poppler. It verifies SHA-256 hashes, recomputes statistics, compares table source and renders both sets of PDFs at 1,000 pixels on the long side. Fonts and rendering libraries can affect pixel equality. The analysis environment used for this check was Python 3.14.4, NumPy 2.5.3 and Matplotlib 3.11.2.

For a new experiment, use a separate GPU environment. The manuscript reports NVIDIA GB300, BF16, PyTorch 2.14.1+cu130, Transformers 5.3.0 and SGLang 0.5.10. Allow for GPU memory for the full model and attention buffers. The reported 3.54 GPU-hours covers formal runs and transplants. These are historical measurements. A complete environment lock and exact weight revisions were unavailable. Record model revisions and package versions for new runs. Review any remote model code before loading weights with `trust_remote_code=True`.

## 2. Prepare benchmarks

Run from the repository root. The data scripts use relative paths in place of the original container mount. The downloader uses the archived Hugging Face sources. Check access and usage terms for each dataset. If an upstream file changes, retrieve a matching snapshot before proceeding.

```bash
python3 -m pip install pyarrow
python3 scripts/download_datasets.py
(cd data/raw && sha256sum -c ../../docs/benchmarks.sha256) && python3 scripts/prepare_datasets.py
```

| Source | Prepared JSONL basename | Discovery slice | Test slice |
|---|---|---|---|
| [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc) | arc_challenge | [0, 150) | [150, 400) |
| [GPQA-Diamond](https://huggingface.co/datasets/Wanfq/gpqa) | gpqa_diamond | [0, 60) | [60, 198) |
| [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) | mmlu_pro_1000 | [0, 150) | [150, 400) |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) | gsm8k_500 | [0, 80) | [80, 200) |

Indices apply to prepared rows, with the upper bound excluded. The preparation script also processes [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500), outside the four formal evaluations. Preserve row order for paired comparisons. GSM8K retains examples with distinct gold and distractor first tokens, leaving 95 Qwen3 and 113 Llama test items. Discovery counts after filtering were not saved.

## 3. Discover and intervene

1. Compute per-layer, per-head direct logit attribution for reading a counterfactual trace (CTR) and answering directly from a prompt (CPB). Compare signed and positive-part maps. Select the top 5% by ARC discovery CTR within each model. Use other discovery sets to measure overlap only.
2. Freeze that set. Zero head outputs at direct readout to test necessity. Separately block attention from post-trace queries to trace keys. Compare with random subsets and all heads. Split queries into delimiter, prefix and final positions to locate the effect.
3. Vary the attention bias. Evaluate synthetic false traces, generated traces with a misleading final correction, and budget-limited reasoning where available. Natural traces use temperature 0.6, top-p 0.95, a 1,536-token cap and a closing-tag stop. Task seed bases are 1000, 4000 and 6000 for ARC, GPQA and MMLU-Pro, plus the item index. Qwen3 short runs use 256 tokens and bases 3000, 5000 and 7000. The distilled model has a reduced evaluation menu.
4. Reuse the 32B teacher traces in the same item order for four smaller students. Compare gold accuracy and teacher agreement separately.

Run the following in Bash with the packages above, NumPy and Accelerate available. Use a fresh output directory for each replication. Model identifiers may be replaced with local snapshots. The 32B runner uses batched scaled dot-product attention.

```bash
set -euo pipefail
for size in 0.6B 1.7B 4B 8B; do
  m=Qwen3-$size
  python3 scripts/formal_bottleneck.py --model-path "Qwen/$m" --model-name "$m" --out-dir runs/formal
done
python3 scripts/formal_bottleneck_32b.py --model-path Qwen/Qwen3-32B \
  --model-name Qwen3-32B --out-dir runs/formal --save-traces --bs 4
python3 scripts/formal_llama_r1.py --model-id deepseek-ai/DeepSeek-R1-Distill-Llama-8B --out-dir runs/formal
for size in 0.6B 1.7B 4B 8B; do
  m=Qwen3-$size
  python3 scripts/formal_transplant.py --student-path "Qwen/$m" --student-name "$m" \
    --student-formal-dir "runs/formal/$m" --teacher-traces runs/formal/Qwen3-32B/saved_traces.json \
    --out-path "runs/transplant/32B_to_$size.json"
done
python3 scripts/build_paper_assets.py --datasets-dir runs --out-stats runs/paper_stats.json \
  --fig-dir runs/figures --emit-tables runs/tables
```

## 4. Inspect outcomes

Each model directory contains `discovery_matrices.npz` (head maps), `formal_report.json` (condition means and hardware) and `per_item_logs.json` (ordered outcomes). The 32B directory also contains generated teacher traces, which can repeat benchmark text. Keep those files private pending review before redistribution. The transplant JSON files hold student predictions by condition. Pilot reports are exploratory.

The analysis computes paired bootstrap intervals with 2,000 draws and seed 42, and exact two-sided McNemar tests for paired binary outcomes. Inspect the [statistics](../results/paper_stats.json) alongside table captions for the comparison baseline and random controls. Interpret individual p-values in light of the number of comparisons. Rebuilding saved outcomes does not test model generation or independently reproduce model behavior.

## 5. Compile the manuscript

With a LaTeX distribution containing the packages in the manuscript preamble, run from the repository root.

```bash
cd paper
name=shared-readout-bottleneck-v02
pdflatex -halt-on-error "$name.tex"
bibtex "$name"
pdflatex -halt-on-error "$name.tex"
pdflatex -halt-on-error "$name.tex"
```

Compile in a copy to preserve the archived PDF and its checksum. The repository preserves the anonymous byline and supplies no additional license for third-party material.
