# PerturbSkill

**PerturbSkill: A Dependency-Aware Multi-Agent Framework for Evidence-Grounded Perturbation Database Auditing**

PerturbSkill is a training-free, dependency-aware multi-agent framework for auditing, comparing, and tracing **observed** differential-expression (`DE`) and regulation-direction (`Dir`) annotations in public single-cell Perturb-seq tables ([Genentech/PerturbQA](https://github.com/genentech/PerturbQA), K562 and RPE1 cell lines, 391,400 rows). It enforces verbatim CSV source-line provenance and makes **no** unseen-perturbation predictions or causal claims.

## Core Design

1. **Conditional-Dependency Auditing**: Layer-1 `DE` positivity determines required Layer-2 `Dir` queries (`DE=1 <-> Dir`), and Stage-1 pairwise co-DE relations in a source cell line determine the triggered gene set $G_{\mathrm{trig}}$ audited in Stage-2 target-cell queries, explicitly separating `NOT_DE` (recorded negative) from `NOT_MEASURED` / `NOT_IN_DATASET` (absent from released tables).
2. **Composable Domain Skills & Coverage-Aware Evidence Ledger**: Three modular Skills (`two_layer_audit`, `pairwise_co_response`, `cross_cell_transfer`) specify retrieval and classification scope, while a shared task-local ledger keyed by `(cell_line, perturbation_target, response_gene)` tracks completed lookups, explicit absence states, and verbatim CSV line IDs across roles—eliminating duplicate queries and reducing handoff tokens by **17.2%** relative to transcript handoff (up to **-23.5%** on cross-cell tasks).
3. **Deterministic Consistency Verifier**: Without accessing gold answers or the database, a rule-based verifier checks consistency between the draft JSON, Coordinator plan, and ledger, issuing field-level diagnostics for at most one targeted repair to the Comparative Agent.

## Repository Structure

```text
.
├── v2/
│   ├── perturbskill_v2/        # Core framework (Python stdlib only):
│   │                           #   orchestration, memory (ledger), verifier, prompts,
│   │                           #   data primitives, client, budget, evaluator, runner
│   └── skills/                 # Composable domain Skills:
│                               #   two_layer_audit.md, pairwise_co_response.md,
│                               #   cross_cell_transfer.md
├── v2_ext/
│   └── runner_ext.py           # Ablation & variable-condition evaluation runner
├── work/
│   └── audit_perturbqa_csv.py  # PerturbQA CSV-to-SQLite read-only database builder
└── examples/
    ├── t3_03_example.json      # Self-contained cross-cell test example (V2-TEST-T3-03)
    └── run_example.py          # Offline end-to-end verification script (zero API calls)
```

## Quick Start

### 1. Environment
- **Python `>= 3.11`**, **zero third-party runtime dependencies** (Python standard library only).

### 2. Run the Self-Contained Test Example (No Downloads or API Keys Required)
`examples/t3_03_example.json` packages the cross-cell case study (`V2-TEST-T3-03`: *ELP5* vs. *TUBB2A*, `K562 -> RPE1`) with its 35 exact PerturbQA rows and verified reference output:

```bash
python examples/run_example.py
```

This verifies Skill loading, Coordinator plan validation, two-layer conditional `DE -> Dir` retrieval, Stage-1 co-DE trigger derivation ($G_{\mathrm{trig}}$), Coverage-Aware Evidence Ledger deduplication, Deterministic Verifier pass/fail diagnostics, and strict scoring.

### 3. Rebuild the Full Local PerturbQA SQLite Database (Optional)
Third-party PerturbQA CSVs (CC BY 4.0) and the binary SQLite file are excluded from Git. To build the full read-only database locally:
1. Download `k562-de.csv`, `k562-dir.csv`, `rpe1-de.csv`, and `rpe1-dir.csv` from [Genentech/PerturbQA](https://github.com/genentech/PerturbQA) into `work/perturbqa_source/PerturbQA-main/perturbqa/datasets/`.
2. Build and audit the local read-only SQLite store:
   ```bash
   python work/audit_perturbqa_csv.py
   ```
3. Optionally verify the example against the full database:
   ```bash
   python examples/run_example.py --use-full-db
   ```

### 4. Run LLM Evaluations (Optional)
API credentials are read strictly from environment variables (`ZHIPU_API_KEY`) and are never hardcoded:

```bash
export ZHIPU_API_KEY="your_api_key"

# Main benchmark runner
PYTHONPATH=v2 python -m perturbskill_v2.runner --help

# Ablation & variable-condition runner
python v2_ext/runner_ext.py --help
```

## Main Results Summary

Across 18 multi-tier test tasks, two backbones (`GLM-5.3` and `GLM-5.3-Flash`), and nine configurations (324 main runs):

| Configuration | GLM-5.3 Strict (First Draft) | GLM-5.3 Tokens | GLM-5.3-Flash Strict (First Draft) | Flash Tokens | Redundant Facts |
|---|---:|---:|---:|---:|---:|
| Direct LLM (no tools) | 0/18 (0/18) | 1.8k | 0/18 (0/18) | 2.5k | 0 |
| Standard ReAct | 13/18 (13/18) | 13.1k | 13/18 (13/18) | 9.9k | 1 |
| ReAct + Skills | 18/18 (18/18) | 18.0k | 14/18 (14/18) | 18.0k | 0 |
| w/o Contract | 18/18 (18/18) | 30.5k | 15/18 (15/18) | 28.8k | 53 |
| w/o Verifier | 16/18 (16/18) | 27.0k | 16/18 (16/18) | 26.3k | 0 |
| w/o Ledger | 18/18 (16/18) | 31.3k | 17/18 (16/18) | 33.0k | 4 |
| w/o Skill | 18/18 (18/18) | 21.5k | 18/18 (13/18) | 21.6k | 0 |
| Single-Agent PerturbSkill | 18/18 (17/18) | 26.0k | 16/18 (11/18) | 30.8k | 0 |
| **PerturbSkill (Ours)** | **18/18 (18/18)** | **27.0k** | **18/18 (17/18)** | **26.3k** | **0** |

## Data & Licensing

PerturbQA datasets are released by Genentech under **CC BY 4.0** (Wu et al., ICLR 2025).
