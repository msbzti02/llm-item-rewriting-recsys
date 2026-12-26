# LLM Item Rewriting for Content-Based Recommendation

[![Report](https://img.shields.io/badge/Report-CMP5104_Project_Report.pdf-0A66C2.svg)](CMP5104_Project_Report.pdf)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB.svg)](CMP5104_Source_Code/requirements.txt)
[![Source Manifest](https://img.shields.io/badge/Manifest-cmp5104--clean--source--v1-1F883D.svg)](CMP5104_Source_Code/FILE_MANIFEST.json)

**Author:** Mourad Sleem · **Course:** CMP5104 — Recommender Systems, Bahçeşehir University  
**Full Report:** [CMP5104_Project_Report.pdf](CMP5104_Project_Report.pdf) · **Code:** [`CMP5104_Source_Code/`](CMP5104_Source_Code/)

---

## Goal

Measure how **source-constrained (`Faithful`)** and **unconstrained (`Unconstrained`)** `Qwen3-4B-Instruct-2507` item metadata rewrites change top-10 ranking relative to matched **Raw** metadata (`Rich` vs. `Sparse`) when the catalog, chronological splits, `all-MiniLM-L6-v2` encoder, and exact cosine ranker are held fixed across **Amazon Video Games**, **MovieLens-20M**, and **Food.com**.

---

## Key Achievements

- **Significant MovieLens Gains at Full Reduced Coverage (`100%`):** On the reduced training-core validation endpoint, all four Bonferroni-adjusted (`99.5833%` CI) `Faithful − Raw` contrasts were positive: **+31.06%** Recall@10 (`+0.004953`) and **+65.91%** NDCG@10 (`+0.017079`, `+424` net hits) on Rich metadata; **+22.69%** Recall@10 (`+0.003613`) and **+59.15%** NDCG@10 (`+0.015223`, `+343` net hits) on Sparse metadata.
- **Original Held-Out Null Result Confirmed:** In the sealed chronological test (`1%` Amazon; `0.5%` MovieLens & Food.com), all 12 adjusted `Faithful − Raw` intervals included zero.
- **Causal Pathway Attribution ($2 \times 2$ Crossovers):** On MovieLens, the original `0.5% -> 1%` decline was **100% driven by user profiles** (`-0.000182` Recall@10, `-0.000128` NDCG@10; zero candidate metric change), whereas the reduced `Raw -> 100%` NDCG@10 gain combined **candidate (`+0.008153`)**, **profile (`+0.002765`)**, and **positive interaction (`+0.006161`)** effects.
- **Non-Linear History Exposure & Grounding Audit (`SQ-A01`):** Rewriting `10%` of reduced MovieLens items (`176` items) already touched `98.4%` (`4,176 / 4,245`) of user histories. Source-grounded audits showed material errors persist in both policies (`11/120` Faithful vs. `9–24/119–120` Unconstrained).
- **Manifest-Verified Pipeline:** 26-file reproducible Python package ([`FILE_MANIFEST.json`](CMP5104_Source_Code/FILE_MANIFEST.json)) with SHA-256 input permits, transactional SQLite attempt/embedding caches, and offline unit tests.

---

## Workplan

| Phase | Focus | Key Output |
| --- | --- | --- |
| **1. Data & Packets** | Chronological splits, warm filters ($\ge 5$ raters/positives), `Rich`/`Sparse` packets | Frozen graphs & SHA-256 ordered catalogs |
| **2. Assignment & Rewriting** | Popularity $\times$ body-status stratified masks (`0.5%`–`100%`) + `Qwen3-4B` greedy JSON generation | `24,712`-case reduced ledger (`24,623` valid rewrites, `89` fallbacks) |
| **3. Sealed Original Study** | Full-catalog validation (`0%`, `0.5%`, `1%`) & single-claim held-out test | 12 primary Bonferroni-adjusted contrasts (`20,000` bootstrap draws) |
| **4. Reduced-Core Extension** | Iterated core pruning ($\ge 25$ / $\ge 2,000$ / $\ge 40$ raters) & `0%`–`100%` ladder | Prespecified `100%` validation endpoint evaluation |
| **5. Diagnosis & Audit** | Profile–candidate $2 \times 2$ crossovers, `112`-plot probe, & `SQ-A01` review | Pathway decomposition & packet-relative error rates |

---

## Workflow

```mermaid
flowchart LR
    A["Frozen Graph &<br/>Rich/Sparse Packets"] --> B["Stratified Nested<br/>Assignment"]
    B --> C["Qwen3-4B Rewrites<br/>(Faithful / Unconstrained<br/>+ Raw Fallback)"]
    C --> D["Pinned MiniLM<br/>FP32 Mean-Pool<br/>(384-d Unit Vectors)"]
    D --> E["User Profiles &<br/>Candidate Scoring<br/>(Exact Cosine Top-10)"]
    E --> F["Bootstrap CIs &<br/>Exposure"]
    D -.-> G["2x2 Profile-Candidate<br/>Crossover"]
    C -.-> H["SQ-A01 Source<br/>Audit"]
```

CLI entry point [`CMP5104_Source_Code/main.py`](CMP5104_Source_Code/main.py) runs the workflow end-to-end:  
`prepare` / `import-graph` → `reduce` → `plan` → `generate` / `import-deliveries` → `encode` → `evaluate` → `coverage` / `crossover` → `audit-seal` / `audit-cards` / `audit-summary`.

---

## Key Results

### 1. Primary Contrasts: `Faithful − Matched Raw` (units of $10^{-3}$, `99.5833%` Bonferroni CIs)

| Study | Dataset | Metadata | Recall@10 $\Delta$ (`CI`) | NDCG@10 $\Delta$ (`CI`) | Significant? |
| --- | --- | --- | --- | --- | --- |
| **Original Held-Out** (`1%`) | Amazon | Rich / Sparse | `0.000` / `-0.133` `[-1.679, 0.928]` | `0.000` / `-0.028` `[-0.526, 0.344]` | No |
| **Original Held-Out** (`0.5%`) | MovieLens-20M | Rich / Sparse | `-0.027` / `-0.038` | `+0.031` / `-0.011` | No |
| **Original Held-Out** (`0.5%`) | Food.com | Rich / Sparse | `0.000` / `0.000` | `0.000` / `0.000` | No |
| **Reduced Validation** (`100%`) | Amazon | Rich / Sparse | `+2.839` / `+6.594` | `+1.884` / `+3.178` | No |
| **Reduced Validation** (`100%`) | **MovieLens-20M** | **Rich** | **`+4.953`** `[1.310, 8.699]` *(+31.06%)* | **`+17.079`** `[13.328, 20.974]` *(+65.91%)* | **Yes** |
| **Reduced Validation** (`100%`) | **MovieLens-20M** | **Sparse** | **`+3.613`** `[0.150, 7.180]` *(+22.69%)* | **`+15.223`** `[11.540, 18.965]` *(+59.15%)* | **Yes** |
| **Reduced Validation** (`100%`) | Food.com | Rich / Sparse | `+3.367` / `+0.439` | `+2.044` / `+1.182` | No |

### 2. MovieLens-20M `Faithful` Pathway Crossover (`NDCG@10`, units of $10^{-3}$)

| Transition | Metadata | Profile Only (`10−00`) | Candidate Only (`01−00`) | Interaction | Joint (`11−00`) | Driver |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **Original (`0.5% -> 1%`)** | Rich | `-0.128` | `0.000` | `0.000` | `-0.128` | Profile only |
| **Reduced (`Raw -> 100%`)** | Rich | `+2.765` | **`+8.153`** | `+6.161` | **`+17.079`** | Candidate + Interaction + Profile |
| **Reduced (`Raw -> 100%`)** | Sparse | `+2.890` | **`+8.134`** | `+4.199` | **`+15.223`** | Candidate + Interaction + Profile |

### 3. `SQ-A01` Material Errors (AI-Assisted Audit, `0` Human Annotations)

- **Original (`0.5%` / `1%`):** Faithful `11/120` & `11/120` vs. Unconstrained `9/119` & `24/119`
- **Reduced Pooled:** Faithful `11/120` vs. Unconstrained `15/120`
- **Targeted MovieLens Plots (`Rich`):** Faithful `3/20` vs. Unconstrained `9/20` (`0/20` Sparse)

---

## Repository Structure & Quickstart

```text
final_project/
├── README.md
├── .gitignore
├── CMP5104_Project_Report.pdf        # Full academic report
└── CMP5104_Source_Code/              # Manifest-verified Python 3.12 package
    ├── main.py                       # CLI entry point
    ├── FILE_MANIFEST.json            # SHA-256 checksums for all 26 source files
    ├── configs/                      # study.json & rewriting.json
    ├── experiments/workflow.py       # Shared Workflow runner
    ├── src/                          # Data, packets, rewriting, MiniLM, ranking, stats, crossover, audit
    └── tests/                        # Offline synthetic unit tests
```

Run the offline verification suite (CPython 3.12, no external data or models required):

```powershell
cd CMP5104_Source_Code
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
```

> Full real-data replay requires authorized datasets, private permits (`cmp5104-input-permit-v1`), and local pinned snapshots of `Qwen/Qwen3-4B-Instruct-2507` and `sentence-transformers/all-MiniLM-L6-v2` (see [`CMP5104_Source_Code/README.md`](CMP5104_Source_Code/README.md)).
