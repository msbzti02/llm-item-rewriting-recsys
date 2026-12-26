# LLM item rewriting for content-based recommendation

Clean CMP5104 implementation accompanying the academic report. One pipeline evaluates both studies on frozen graphs. The original study keeps the full warm catalogs and uses validation for the 0.5% and 1% comparisons, plus one separately authorized sealed test at the chosen tier per dataset. The reduced study is post-test exploratory validation and evaluates the nested 10%, 25%, 50%, 100% ladder against 0% Raw. The targeted MovieLens plot analysis is a separate validation comparison on the full catalog.

## Start here

Use CPython 3.12. From the extracted root, run these commands in your own virtual environment.

```text
python -m pip install -r requirements.txt
python -m pip check
python -B -m unittest discover -s tests -v
python -B main.py --help
```

The tests use fabricated interactions, packets, a fake provider and synthetic float32 vectors. They need no accounts, private data or model downloads.

| Location | Purpose |
| --- | --- |
| `src/data.py`, `src/source_packets.py` | Chronological preparation, frozen graph import, training-only reduction, nested assignment, and Rich/Sparse packet intake |
| `src/rewriting.py`, `src/rewrite_contract.py`, `src/semantic.py` | Prompts and model binding, evidence-linked response checks, SQLite attempt ledger, reuse/fallback, and SQ-A01 review |
| `src/encoding.py`, `src/profiles.py`, `src/ranking.py`, `src/metrics.py` | Pinned local MiniLM and cache, profile centroids, exact masked cosine ranking, Recall@10 and NDCG@10 |
| `src/statistics.py`, `src/crossover.py` | Shared paired bootstrap, tier differences, exposure, hit changes and both profile–candidate designs |
| `src/study.py`, `experiments/workflow.py`, `main.py` | Shared six-arm workflow and command line |
| `configs/` | Frozen coverage, data cutoffs, thresholds and exact rewriting prompts and runtime |

## Authorized workflow

Use `python -B main.py <command> --help` for arguments. Every data-bearing command takes `--study {full,reduced,plot}`, `--dataset {amazon,movielens20m,foodcom}`, `--permit`, its independently trusted `--permit-sha256`, and a new `--output` path. Use a private working directory for all inputs and outputs. The package contains no approval or private artifact.

1. **Prepare the original graph.** `import-graph` consumes the authorized frozen catalog CSV and training, history, seen-mask and validation target NPZ files from the Data Source Lock. For fresh reproducibility work on authorized dataset releases, `prepare` accepts the native ratings and metadata files. The original data are Amazon `Video_Games.csv` and `meta_Video_Games.jsonl`, MovieLens `ratings.csv` and `movies.csv`, and Food.com `RAW_interactions.csv` and `RAW_recipes.csv`. Use `reduce` to project the original graph to the frozen training-core definition per dataset. The original future windows never update histories or masks. Food.com zeros remain seen and do not qualify as valid-rater support.
2. **Bind the sources and cases.** `plan` takes `--graph`, `--packets` and `--tier`. Pass `--parent-graph` to project original packets onto a reduced catalog. It accepts the final released Phase 2.7 or Phase 2.8.1 source manifest, or a portable `cmp5104-released-packets-v1` manifest as defined by `src/source_packets.py`. Use the exact reviewed packets and provenance from the private archive. This implementation does not acquire plot text, re-match movie identities or remake the historical release decisions. The plot analysis accepts only the reviewed 30 full/82 prefix groups on `--study plot --tier plot`.
3. **Settle rewrites.** Raw plans skip generation. Where authorized, `import-deliveries` revalidates compatible already-settled legacy JSONL source/output pair records against the planned cases and the pinned MiniLM tokenizer. It can import a partial archive for reuse. `generate` accepts a sealed plan, a private scoped execution grant, verified model manifests and a private SQLite ledger. `--reuse` accepts converted, hash-bound terminal deliveries. A new tier can continue compatible rows in the same ledger. Archive reuse requires exact case binding and a complete four-variant item set. Unresolved dispatched attempts halt instead of silently redispatching. The approved zero-attempt prompt overflows can be represented only with explicitly authorized case IDs and reproduced preflight failures. Other resolved technical failures use exact same-level Raw.
4. **Encode and evaluate.** `encode` takes the source manifest, plan, pinned local MiniLM manifest, private SQLite cache and, for nonzero plans, complete terminal deliveries. It writes six matrices and metadata binding the training graph, catalog and assignment. Unselected items retain same-level Raw. The records distinguish valid generated outputs, changed visible text and bitwise vector changes. `evaluate` scores each arm and reports paired metrics, hit gains and losses, and exposure. The original validation results remain exploratory. The reduced 100% endpoint has its own adjusted primary family within exploratory validation.
5. **Compare tiers and profile/candidate effects.** `coverage` accepts one `--bundle TIER=PATH` per configured tier. For full coverage use `raw`, `0p5`, `1p0`. For reduced coverage use `raw`, `10pct`, `25pct`, `50pct`, `100pct`. `crossover` requires the three original states or `raw` and `100pct` for the reduced study. Both use the full candidate and user graph for that study, exact train-seen exclusion, fixed profile/history indices and validation-only targets. Bootstrap draws and Bonferroni family size match the approved protocol.
6. **Audit independently of ranking outcomes.** Use `audit-seal` with a research-approved source-first item sample and optional exact anchor spans. Seal before reviewing outputs. `audit-cards` exports private review cards without rank or target data. `audit-summary` consumes separately produced AI-assisted judgments and checks their source and output hashes, retention, evidence references and criticality. Review findings are reported separately from technical delivery. Use the original sample and judgments for historical reporting. No automatic reviewer or human annotation is supplied.

The held-out `evaluate --split test` path accepts only the frozen original test tier for the selected dataset. It requires the matching earlier validation graph, a separately authorized clean-format frozen test graph, the exact preselected vector bundle and a private claim directory in the permit. It claims the dataset before target access and rejects a repeated claim. A failure after claiming remains consumed. The reduced and plot studies have no test path. The original extended package is the reference for reproducing the historical one-run sealed execution and private archives.

## Input authorization and model assets

The input permit schema is `cmp5104-input-permit-v1` with `approved: true`, `private: true` and a `grants` array of records with `operation`, `dataset`, `study`, `path` and `sha256`. Paths may be absolute or relative to the permit. An approved sealed test also has `sealed_test_claims` pointing to a designated existing private directory. Approval must be obtained and verified outside this code. Loading a receipt as an artifact does not establish source rights.

| Operations | Exact bound inputs |
| --- | --- |
| `prepare_input`, `read_training_inputs`, `read_validation_targets` | Permitted native data, archived graph components or independent validation targets |
| `read_validation_graph`, `read_test_graph`, `evaluate_sealed_test`, `read_vectors` | Graph bundles and the preselected vector bundle where appropriate |
| `read_source_text`, `encode_text` | Source manifest and each released member for reads, and the manifest for encoding authorization |
| `read_generation_plan`, `read_deliveries`, `reuse_generated` | Plan, terminal artifact or independently verified generation archive |
| `load_minilm`, `load_qwen`, `generate_descriptions` | Local snapshot manifests and the separate case-scoped execution receipt |
| `read_audit_sample`, `read_review_judgments` | Prospective item/anchor sample, its sealed copy and externally produced judgments |

Model directories are local, complete snapshots verified against a manifest containing `repository`, `revision` and a `files` mapping from relative name to `sha256` and optional `bytes`. MiniLM uses `sentence-transformers/all-MiniLM-L6-v2` at `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, Torch 2.9.1+cpu, Transformers 4.57.3 and tokenizers 0.22.1. The encoding path uses 254 content tokens and two special tokens, FP32 attention-masked mean pooling and L2 normalization. Qwen uses the settings and dependency pins in `configs/rewriting.json`. The separate generation receipt binds `scope: private-research-qwen`, `status: AUTHORIZED`, `settings_sha256` computed with `src.rewrite_contract.digest(canonical(SETTINGS))`, `case_plan_sha256`, `max_attempts` and `prompt_overflow_case_ids`. The consolidated provider runs one pinned replica per process. The historical dual-T4 orchestration, mounted checkpoints and retry adjudication belong to the extended archive.

Upstream materials retain their original terms and attribution, including Amazon Reviews 2023 (Hou et al.), MovieLens-20M (GroupLens), CMU Movie Summary Corpus (Bamman et al.), and Food.com (Majumder et al.). Real replay requires those authorized frozen graph/source inputs, verified historical generation outputs or approved runtime access, and the pinned model assets. The public synthetic verification measures implementation contracts and numerical parity on fabricated fixtures. Real-data replay and hardware-dependent model output parity were not executed for this refactoring.
