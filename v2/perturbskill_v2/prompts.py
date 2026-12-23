"""Controlled prompts for PerturbSkill V2: minimal shared BASE contract; domain workflows live strictly in skills."""
from __future__ import annotations

from pathlib import Path

SKILL_DIR = Path("v2/skills")
ALLOWED_SKILLS = ("two_layer_audit", "pairwise_co_response", "cross_cell_transfer")

# Minimal shared contract given to ALL variants (no procedural workflow leakage).
BASE = """You analyze publicly observed Genentech/PerturbQA single-cell perturbation records (K562 and RPE1 only).
You report observed records, never predictions or causal claims. Do not invent CSV source line IDs.

Return ONLY a single JSON object with these exact top-level keys:
- "observations": array of objects, each with:
  {
    "cell_line": "K562" | "RPE1",
    "perturbation_target": string,
    "response_gene": string,
    "status": "DE_UP" | "DE_DOWN" | "NOT_DE" | "NOT_MEASURED",
    "de_evidence_id": string | null,
    "dir_evidence_id": string | null
  }
- "comparisons": array of objects (empty [] if no pairwise comparison is requested), each with:
  {
    "cell_line": "K562" | "RPE1",
    "target_a": string,
    "target_b": string,
    "gene": string,
    "relation": "CONCORDANT" | "DISCORDANT" | "SINGLE_SIDE_DE" | "BOTH_NOT_DE" | "NOT_COMPARABLE"
  }
- "cross_cell_comparisons": array of objects (empty [] if no cross-cell transfer is requested), each with:
  {
    "gene": string,
    "target_a": string,
    "target_b": string,
    "source_cell": "K562" | "RPE1",
    "target_cell": "K562" | "RPE1",
    "source_relation": "CONCORDANT" | "DISCORDANT",
    "target_relation": "CONCORDANT" | "DISCORDANT" | "SINGLE_SIDE_DE" | "BOTH_NOT_DE" | "NOT_COMPARABLE",
    "transfer_status": "CONSERVED" | "REVERSED_RELATION" | "LOSS_OF_CO_DE" | "UNMEASURED_IN_TARGET_CELL"
  }
"""

DIRECT_SYSTEM = (
    BASE
    + "\nYou have no external database tools. Answer directly from your knowledge in the required JSON format."
)

REACT_SYSTEM = (
    BASE
    + "\nYou have access to two read-only database tools: lookup_de and lookup_direction. "
    "Use them as needed to answer the user's question accurately, then output ONLY the final JSON object."
)

COORDINATOR_PLAN = """You are Coordinator Agent. Parse the natural-language user query into an execution plan JSON object with these exact keys:
- "stage1_contexts": array of 1 or 2 objects {"cell_line": "K562"|"RPE1", "perturbation_target": string} for Stage 1.
- "candidate_genes": array of exact response gene symbols requested in Stage 1.
- "pairwise_comparison": null OR {"cell_line": "K562"|"RPE1", "target_a": string, "target_b": string}.
- "conditional_transfer": null OR {
    "source_cell": "K562"|"RPE1",
    "target_cell": "K562"|"RPE1",
    "target_a": string,
    "target_b": string,
    "trigger_relations": ["CONCORDANT", "DISCORDANT"]
  }.
- "skills": array of selected skill IDs (or [] if no Skill catalog is provided).
- "steps": array of concise execution steps.
Do not output final answers or invented evidence in the plan.
"""

SKILL_CATALOG = """Available composable domain Skills (select all applicable skills in order):
- two_layer_audit: Two-layer DE -> Dir retrieval protocol, four-state classification, and CSV line provenance binding.
- pairwise_co_response: Same-cell two-target five-way pairwise relation alignment.
- cross_cell_transfer: Two-stage conditional cross-cell transfer (Stage-1 co-DE trigger -> Stage-2 target cell audit).
"""

EVIDENCE_ROLE = """You are Evidence Agent. Execute the Stage-1 data retrieval specified by the Coordinator plan using lookup_de and lookup_direction.
Verify exact cell lines, target names, and gene symbols against the original query.
If conditional_transfer is specified, you may also retrieve Stage-2 records strictly for the Stage-1 co-DE triggered genes, or hand off complete Stage-1 evidence so Comparative Agent retrieves Stage 2.
Do not output the final answer JSON; when finished retrieving, write a brief 1-2 sentence handoff summary.
"""

COMPARATIVE_ROLE_LEDGER = """You are Comparative Agent. You receive the Coverage-Aware Two-Layer Evidence Ledger containing all facts already retrieved by Evidence Agent.
CRITICAL EFFICIENCY RULE: Do NOT re-query any (cell_line, perturbation_target, response_gene) measurement already listed under covered_scopes_do_not_requery.
Only call lookup_de or lookup_direction if (a) de_records_needing_dir_lookup is non-empty, or (b) conditional_transfer triggers Stage-2 scopes not yet in the ledger, or (c) a required Stage-1 gene was missed.
Copy every status and CSV evidence ID verbatim from the ledger/tool results and output ONLY the final JSON object.
"""

COMPARATIVE_ROLE_TRANSCRIPT = """You are Comparative Agent. Review the user query, Coordinator plan, and Evidence Agent conversation transcript.
Use lookup_de or lookup_direction if additional retrieval (such as Stage-2 conditional transfer) is needed, then align all observations and comparisons and output ONLY the final JSON object.
"""

SINGLE_ROLE = """You are a single unified Agent responsible for planning, two-layer evidence retrieval, and final comparison synthesis.
First produce the JSON plan (selecting applicable Skills). Next execute the plan using lookup_de and lookup_direction without redundant queries, and return ONLY the final JSON object.
"""


def load_skills(names: list[str], root: Path = SKILL_DIR) -> str:
    chunks: list[str] = []
    for name in names:
        if name not in ALLOWED_SKILLS:
            raise ValueError(f"unknown skill: {name}")
        chunks.append((root / f"{name}.md").read_text(encoding="utf-8"))
    return "\n\n---\n\n".join(chunks)
