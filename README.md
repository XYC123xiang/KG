# GraphRAG Multi-Agent Knowledge-Guided Dementia Diagnosis

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
![Python 3.14](https://img.shields.io/badge/Python-3.14-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.13-orange)

Reconstructing the **Relational GCN knowledge encoder** in a PrimeKG-guided multimodal
dementia diagnosis pipeline with a **GraphRAG-style multi-agent** (community detection →
LLM diagnostic-chain summarization → semantic encoding → retrieval → gated fusion).

## Overview

The baseline uses a Relational GCN to produce 128-dim structural embeddings of a PrimeKG
dementia subgraph, injected as a *shallow* constraint into a multimodal classifier
(MRI + EHR + cognitive scales). We replace it with a **GraphRAG-style multi-agent** and
show the knowledge graph's value under **cross-cohort generalization**.

### The five agents

| Agent | Role |
|---|---|
| ① Community agent | `greedy_modularity` community detection on each cohort's PrimeKG subgraph |
| ② Summary agent | local LLM (Qwen2.5-1.5B-Instruct) writes one English diagnostic chain per community (long-term memory) |
| ③ Encoding agent | PubMedBERT encodes each diagnostic chain into a 768-d semantic vector |
| ④ Retrieval agent | patient seed entities → hit communities → diagnostic-chain vectors + local entity vectors |
| ⑤ Fusion agent | KG Transformer + per-sample flexible gate injects knowledge into the classifier |

Example diagnostic chain produced by the summary agent:

> "Type 2 diabetes mellitus leads to Alzheimer's disease through the involvement of
> multiple proteins including APP, APOE, PSEN1 and PSEN2."

## Results

### Within-cohort (64/16/20 split)

Plan B (Graph-LLM text encoding + gating + causal constraint) improves macro-AUC over the
R-GCN baseline on all four cohorts, but not significantly — the cognitive scales
(MMSE/CDR/MoCA) are already a near-proxy for the label.

### Cross-cohort (leave-one-cohort-out) — main result

Three Alzheimer's cohorts (ADNI / AIBL / NACC, all NC/MCI/AD), 5 seeds, macro-AUC:

| Test cohort | R-GCN baseline | Plan B (text) | **GraphRAG agent** | Δ (agent − baseline) |
|---|---|---|---|---|
| ADNI | 0.757 | 0.814 | **0.818** | **+6.1 pp** |
| AIBL | 0.416 | 0.401 | 0.400 | −1.6 pp |
| NACC | 0.621 | 0.726 | **0.752** | **+13.0 pp** |

Bootstrap paired test (10k resamples) gives fully positive 95% CIs on ADNI
[+0.034, +0.090] and NACC [+0.090, +0.171], with all 5 seeds agreeing in direction.
AIBL is a data artifact (sparse clinical tables → every method near chance).

**Mechanism**: cognitive scales drift across cohorts; diagnostic chains are encoded in a
cohort-agnostic semantic space, so the knowledge graph acts as a shared semantic anchor
that compensates for the scale drift.

## Repository layout

```
.
├── src/
│   ├── text_encode.py            # PubMedBERT entity text encoding (cached)
│   ├── run_planb.py              # baseline / planb / ablation training + eval
│   ├── graphrag_build.py         # community detection + LLM diagnostic chains + encoding
│   ├── run_graphrag.py           # leave-one-cohort-out training & comparison
│   ├── stats_compare.py          # within-cohort paired bootstrap + Holm
│   ├── stats_loo.py              # cross-cohort bootstrap paired test
│   ├── download_plm.py           # download PubMedBERT (hf-mirror)
│   └── download_qwen15.py        # download Qwen2.5-1.5B (hf-mirror)
├── configs/graphrag.yaml
├── results/                      # summary CSVs (leave-one-cohort-out, stats)
├── requirements.txt
└── README.md
```

## Data

Real public data from Zenodo record **24052401** (33.37 GiB, 8 NIfTI archives) plus the
**PrimeKG** knowledge graph (https://github.com/mims-harvard/PrimeKG):

- ADNI (837), AIBL (516), NACC (3708), PPMI (409) — 5470 visits
- 3 modalities: MRI (64-d radiomics), EHR (14-d), cognitive scales (39-d)
- PrimeKG dementia subgraph per cohort (vocabulary 2497–6547, edges 13k–43k)

Raw imaging/clinical data is **not** committed (size + access). The pipeline reads from a
local `KG4/` directory.

## Setup

```bash
python src/download_plm.py      # PubMedBERT via hf-mirror
python src/download_qwen15.py   # Qwen2.5-1.5B via hf-mirror
pip install -r requirements.txt
```

## Reproduce

```bash
# entity text encoding (PubMedBERT)
python src/text_encode.py

# within-cohort main experiment
python src/run_planb.py --config planb --cohorts ADNI,AIBL,NACC,PPMI --seeds 42,43,44,45,46
python src/stats_compare.py --A planb --B baseline

# GraphRAG multi-agent construction
python src/graphrag_build.py

# cross-cohort leave-one-cohort-out
python src/run_graphrag.py --config graphrag --seeds 42,43,44,45,46
python src/stats_loo.py
```

Data paths are hard-coded to a Windows local layout (`D:\作业\KG4`, `D:\作业\KG大作业`);
adjust `KG_ROOT`, `MRI_CACHE`, `CACHE` in the scripts for your environment.

## Environment

- NVIDIA GeForce RTX 4060 Laptop GPU (8 GB), CUDA 12.6
- Python 3.14, PyTorch 2.13.0+cu126, transformers 5.14
- LLM for diagnostic chains: Qwen2.5-1.5B-Instruct (fp16, ~1.6 s / chain)
- Text encoder: PubMedBERT (110M, frozen)

## License

MIT. PrimeKG and Zenodo datasets are governed by their own licenses.