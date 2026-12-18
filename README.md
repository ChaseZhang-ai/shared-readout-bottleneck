# One Bottleneck, Two Modes

[**Read the paper ↗**](paper/shared-readout-bottleneck-v02.pdf) · [Experimental protocol](docs/protocol.md) · [Numerical results](results/paper_stats.json) · [LaTeX source](paper/shared-readout-bottleneck-v02.tex)

**The heads that read a reasoning trace also matter when the model answers directly.** On Qwen3-32B, silencing the top 5% selected from reasoning traces dropped direct-answer accuracy from **95.2% to 8.4%**. Silencing the same number of random heads left accuracy at **94.0%**.

<picture>
  <source media="(max-width: 740px)" srcset="docs/highlights/overview-mobile.svg">
  <img width="100%" src="docs/highlights/overview.svg" alt="Qwen3-32B direct answers on 250 held-out ARC-Challenge questions. Clean 95.2%, random ablation 94.0%, targeted ablation 8.4%.">
</picture>

**Contents** · [Shared heads](#shared-heads) · [Scale](#scale) · [Trace routing](#trace-routing) · [Steering](#steering) · [Transfer and limits](#transfer-and-limits) · [Reproduction](#reproduction) · [Files](#files) · [Citation](#citation)

## Shared heads

The researchers selected heads on **150 discovery prompts** by measuring how much they attributed the answer to the trace. They then froze that selection and tested a different mode on **250 held-out questions**. The intervention zeroed the selected heads’ output only at the answer position.

[![Across five Qwen3 sizes and a distilled Llama model, accuracy falls more after targeted ablation than after random ablation.](docs/highlights/comparison.svg)](paper/tables/tab1_multiplex.tex)

[Table 1](paper/tables/tab1_multiplex.tex) · The six models span 0.6B to 32B parameters. Even on the smallest Qwen3 model, the targeted intervention leaves 27.2% accuracy compared with 48.8% for random heads.

![Two input paths converge on late attention heads that influence the next answer token. Schematic, not to scale.](figures/readout.svg)

[![Figure 1. Head-map alignment, direct-answer ablations and attribution by layer.](figures/fig1.png)](paper/figures/fig1_bottleneck_multiplexing.pdf)

## Scale

How much of the full intervention can those heads explain? Block access to the trace after `</think>` and divide the change in the gold–wrong logit margin by the change from blocking all heads. This **capture** ratio measures a shift in model scores. It can exceed 100% when other heads oppose the selected heads.

| Qwen3 | 0.6B | 1.7B | 4B | 8B | 32B |
|:---|---:|---:|---:|---:|---:|
| ARC-Challenge | 35.3% | 43.5% | 68.8% | 64.9% | 99.7% |
| GPQA-Diamond | 36.3% | 45.5% | 60.0% | 73.6% | 86.2% |
| MMLU-Pro | 51.4% | 46.5% | 59.9% | 64.5% | 96.9% |
| GSM8K | 33.0% | 63.6% | 90.2% | 61.8% | 88.5% |

Capture rises from 0.6B to 32B on all four tasks. Only GPQA rises at every step. [Table 2 includes the distilled model and controls.](paper/tables/tab2_scaling.tex)

[![Figure 2. Capture by model size and fraction of heads masked.](figures/fig2.png)](paper/figures/fig2_scaling_and_sparsity.pdf)

## Trace routing

Masking trace access at the closing tag alone accounts for less than 0.6% of the selected heads’ shift across the 18 multiple-choice settings. Most of the effect appears later, at the answer prefix and final readout. The two interventions overlap, so their effects need not add to 100%.

[![Figure 3. Position-specific masking on ARC and discovery head overlap across tasks.](figures/fig3.png)](paper/figures/fig3_bridge_relay_and_cross_domain.pdf)

## Steering

Bottleneck Attention Routing Control (BARC) adds a bias to attention scores from post-trace positions to the trace in the selected heads. Negative values reduce reliance on the trace. Positive values increase it. With no trace, there are no targeted edges.

On ARC, the authors appended a misleading correction to each model’s generated reasoning. Masking trace access in the selected heads raised Qwen3-8B accuracy from **16.0% to 80.4%**. This measures recovery under the constructed attack. The clean direct-answer reference was 91.2%.

[![Figure 4. Bias sweep and recovery after a misleading correction.](figures/fig4.png)](paper/figures/fig4_barc_dial_and_hijacking.pdf)

## Transfer and limits

With Qwen3-32B traces supplied to Qwen3-0.6B, a bias of +2 raised MMLU-Pro accuracy from 65.6% to 68.8% (paired McNemar *p* = 0.039, one comparison among several). Stronger steering can hurt when traces end early. GSM8K measures first-token preference only. The study does not establish full-solution accuracy or generalization to arbitrary prompt formats.

[![Figure 5. Teacher trace transfer on MMLU-Pro and truncated traces on ARC.](figures/fig5.png)](paper/figures/fig5_transplant_and_boundary.pdf)

## Reproduction

Run from the repository root with Python 3.14 and Poppler installed. The CPU check regenerates the statistics, nine tables and five figures from saved results, then compares them with the paper assets.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash scripts/verify.sh
```

For model inference, see the [GPU protocol, data sources and split definitions](docs/protocol.md). The two workflows write to separate directories.

## Files

| Directory | Contents |
|---|---|
| [paper](paper) | Anonymous v02 PDF, LaTeX, bibliography, vector figures and tables |
| [scripts](scripts) | Benchmark preparation, pilot and formal experiments, statistical analysis |
| [results/formal](results/formal) | Six model reports, head matrices, item-level outcomes and 32B traces |
| [results/transplant](results/transplant) | Four student runs with paired predictions |
| [results/pilot](results/pilot) | Exploratory runs excluded from the v02 rebuild |
| [figures](figures) | Explanatory diagram and previews. Click each plot above for its vector PDF. |

## Citation

The manuscript lists anonymous authors. Use this version-specific reference until author and publication details are available.

```bibtex
@misc{sharedreadoutv02,
  author = {{Anonymous}},
  title = {One Bottleneck, Two Modes: Shared Answer-Readout Circuits and
           Post-</think> Attention Routing Across 50$\times$ Scale in Reasoning Models},
  year = {2026},
  note = {Manuscript, version 02},
  url = {https://github.com/ChaseZhang-ai/shared-readout-bottleneck}
}
```

[Back to top ↑](#one-bottleneck-two-modes)
