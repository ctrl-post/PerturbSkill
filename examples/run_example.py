"""Self-contained offline demo & unit check for PerturbSkill (zero API calls).

Runs the paper Figure 4 cross-cell case study (V2-TEST-T3-03: ELP5 vs. TUBB2A,
K562 -> RPE1) through the real PerturbSkill modules:
  1. Composable domain Skills (two_layer_audit, pairwise_co_response, cross_cell_transfer)
  2. Coordinator plan validation
  3. Two-layer conditional DB lookup (Layer-1 DE -> conditional Layer-2 Dir)
  4. Coverage-Aware Evidence Ledger & Stage-1 co-DE trigger G_trig -> Stage-2 RPE1
  5. Deterministic Consistency Verifier (valid pass + 3 injected-error detections)
  6. Strict end-to-end scoring against the verified reference output

Usage:
    python examples/run_example.py
    python examples/run_example.py --use-full-db
"""
from __future__ import annotations

import argparse
import copy
import json
import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "v2"))

from perturbskill_v2.data import DEFAULT_DB, lookup_de, lookup_direction
from perturbskill_v2.evaluator import score_answer
from perturbskill_v2.memory import TwoLayerEvidenceLedger
from perturbskill_v2.prompts import ALLOWED_SKILLS, load_skills
from perturbskill_v2.verifier import validate_plan, verify

EXAMPLE_PATH = Path(__file__).resolve().parent / "t3_03_example.json"


def build_temp_sqlite(rows: list[dict], target_path: Path) -> Path:
    con = sqlite3.connect(target_path)
    try:
        con.execute(
            """
            CREATE TABLE records (
                cell TEXT NOT NULL,
                measurement TEXT NOT NULL,
                pert TEXT NOT NULL,
                gene TEXT NOT NULL,
                label INTEGER NOT NULL,
                source TEXT NOT NULL,
                PRIMARY KEY (cell, measurement, pert, gene)
            ) WITHOUT ROWID
            """
        )
        con.executemany(
            "INSERT INTO records (cell, measurement, pert, gene, label, source) "
            "VALUES (:cell, :measurement, :pert, :gene, :label, :source)",
            rows,
        )
        con.commit()
    finally:
        con.close()
    return target_path


def audit_context(
    db_path: Path,
    ledger: TwoLayerEvidenceLedger,
    cell: str,
    target: str,
    genes: list[str],
) -> None:
    de_facts = lookup_de(db_path, cell, target, genes)
    ledger.record_de(de_facts)
    # Two-layer dependency: only DE=1 records trigger Layer-2 Dir queries.
    de_pos = [f["response_gene"] for f in de_facts if f["de_status"] == "DE"]
    if de_pos:
        dir_facts = lookup_direction(db_path, cell, target, de_pos)
        ledger.record_dir(dir_facts)


def run_demo(use_full_db: bool = False) -> None:
    ex = json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))
    plan = ex["plan"]
    gold = ex["gold"]

    print(f"=== PerturbSkill Example: {ex['task_id']} ({ex['task_type']}) ===")
    print(ex["description"])

    # 1. Load composable domain Skills
    skill_text = load_skills(list(ALLOWED_SKILLS))
    assert "lookup_de" in skill_text and "CONCORDANT" in skill_text and "CONSERVED" in skill_text
    print(f"[1/5] Loaded {len(ALLOWED_SKILLS)} Skills: {', '.join(ALLOWED_SKILLS)}")

    # 2. Validate Coordinator plan
    plan_errors = validate_plan(plan, use_skill=True)
    assert plan_errors == [], f"Unexpected plan errors: {plan_errors}"
    print("[2/5] Coordinator plan validated (0 errors)")

    with tempfile.TemporaryDirectory() as tmpdir:
        if use_full_db:
            db_path = ROOT / DEFAULT_DB
            if not db_path.exists():
                raise FileNotFoundError(
                    f"Full SQLite DB not found at {db_path}. "
                    "Build it with `python work/audit_perturbqa_csv.py` or omit --use-full-db."
                )
        else:
            db_path = build_temp_sqlite(ex["mini_db_rows"], Path(tmpdir) / "mini_perturbqa.sqlite")

        ledger = TwoLayerEvidenceLedger()
        genes = plan["candidate_genes"]
        ta = plan["pairwise_comparison"]["target_a"]
        tb = plan["pairwise_comparison"]["target_b"]

        # 3. Stage 1 (K562) two-layer conditional lookup
        audit_context(db_path, ledger, "K562", ta, genes)
        audit_context(db_path, ledger, "K562", tb, genes)

        # Compute Stage-1 co-DE trigger set G_trig strictly from ledger entries
        by_scope = {
            (e["cell_line"], e["perturbation_target"], e["response_gene"]): e["resolved_status"]
            for e in ledger.merged_entries()
        }
        g_trig = sorted(
            g
            for g in genes
            if by_scope[("K562", ta, g)] in ("DE_UP", "DE_DOWN")
            and by_scope[("K562", tb, g)] in ("DE_UP", "DE_DOWN")
        )
        assert g_trig == gold["triggered_genes"], f"Expected {gold['triggered_genes']}, got {g_trig}"

        # 4. Stage 2 (RPE1) conditional lookup strictly for G_trig
        audit_context(db_path, ledger, "RPE1", ta, g_trig)
        audit_context(db_path, ledger, "RPE1", tb, g_trig)

        report = ledger.coverage_report()
        assert report["de_records_needing_dir_lookup"] == []
        assert report["stats"]["redundant_de_facts"] == 0
        assert report["stats"]["redundant_dir_facts"] == 0
        print(
            f"[3/5] Two-stage audit complete: G_trig={g_trig} "
            f"(redundant_de=0, redundant_dir=0, missing_dir=0)"
        )

        # 5. Deterministic Verifier check on clean output + 3 synthetic error checks
        candidate_output = {
            "observations": gold["observations"],
            "comparisons": gold["comparisons"],
            "cross_cell_comparisons": gold["cross_cell_comparisons"],
        }
        ver_errors = verify(plan, candidate_output, ledger.merged_entries())
        assert ver_errors == [], f"Unexpected verifier errors: {ver_errors}"

        scores = score_answer(gold, candidate_output)
        assert scores["strict_success"] is True and scores["cc_trigger_exact"] is True
        print(
            f"[4/5] Verifier passed (0 errors); strict_success={scores['strict_success']}, "
            f"cc_trigger_exact={scores['cc_trigger_exact']}"
        )

        # Synthetic Error A: fabricated CSV evidence line ID
        bad_id = copy.deepcopy(candidate_output)
        for obs in bad_id["observations"]:
            if obs["de_evidence_id"]:
                obs["de_evidence_id"] = "perturbqa/datasets/k562-de.csv:line:999999"
                break
        errs_a = verify(plan, bad_id, ledger.merged_entries())
        assert any(e["category"] == "de_evidence_mismatch" for e in errs_a)

        # Synthetic Error B: non-triggered gene leaked into Stage-2 RPE1
        non_trig = [g for g in genes if g not in g_trig][0]
        bad_extra = copy.deepcopy(candidate_output)
        bad_extra["observations"].append(
            {
                "cell_line": "RPE1",
                "perturbation_target": ta,
                "response_gene": non_trig,
                "status": "NOT_MEASURED",
                "de_evidence_id": None,
                "dir_evidence_id": None,
            }
        )
        errs_b = verify(plan, bad_extra, ledger.merged_entries())
        assert any(e["category"] == "extra_non_triggered_observation" for e in errs_b)

        # Synthetic Error C: omitted triggered cross-cell comparison
        bad_drop = copy.deepcopy(candidate_output)
        bad_drop["cross_cell_comparisons"].pop()
        errs_c = verify(plan, bad_drop, ledger.merged_entries())
        assert any(e["category"] == "missing_cross_cell" for e in errs_c)

        print(
            "[5/5] Verifier error-detection checks passed "
            "(caught de_evidence_mismatch, extra_non_triggered_observation, missing_cross_cell)."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run self-contained PerturbSkill example (V2-TEST-T3-03).")
    parser.add_argument(
        "--use-full-db",
        action="store_true",
        help="Query the full local PerturbQA SQLite database instead of the bundled 35-row example subset.",
    )
    args = parser.parse_args()
    run_demo(use_full_db=args.use_full_db)
