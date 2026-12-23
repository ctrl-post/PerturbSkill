"""Zero-leak deterministic two-layer & conditional-dependency verifier (never reads gold or DB)."""
from __future__ import annotations

from typing import Any

from .data import cell_name, symbol
from .memory import scope_key
from .prompts import ALLOWED_SKILLS

VALID_STATUSES = ("DE_UP", "DE_DOWN", "NOT_DE", "NOT_MEASURED")
VALID_RELATIONS = ("CONCORDANT", "DISCORDANT", "SINGLE_SIDE_DE", "BOTH_NOT_DE", "NOT_COMPARABLE")
VALID_TRANSFERS = ("CONSERVED", "REVERSED_RELATION", "LOSS_OF_CO_DE", "UNMEASURED_IN_TARGET_CELL")


def pair_relation_from_status(sa: str, sb: str) -> str:
    if sa == "NOT_MEASURED" or sb == "NOT_MEASURED":
        return "NOT_COMPARABLE"
    if sa in ("DE_UP", "DE_DOWN") and sb in ("DE_UP", "DE_DOWN"):
        return "CONCORDANT" if sa == sb else "DISCORDANT"
    if sa == "NOT_DE" and sb == "NOT_DE":
        return "BOTH_NOT_DE"
    return "SINGLE_SIDE_DE"


def transfer_from_relations(src_rel: str, tgt_rel: str) -> str:
    if tgt_rel == "NOT_COMPARABLE":
        return "UNMEASURED_IN_TARGET_CELL"
    if tgt_rel in ("SINGLE_SIDE_DE", "BOTH_NOT_DE"):
        return "LOSS_OF_CO_DE"
    return "CONSERVED" if tgt_rel == src_rel else "REVERSED_RELATION"


def validate_plan(plan: Any, *, use_skill: bool) -> list[str]:
    errors: list[str] = []
    if not isinstance(plan, dict):
        return ["plan must be a JSON object"]
    try:
        contexts = plan["stage1_contexts"]
        genes = plan["candidate_genes"]
        if not isinstance(contexts, list) or len(contexts) not in (1, 2):
            raise ValueError("stage1_contexts must contain 1 or 2 scopes")
        ctx_keys = [(cell_name(c["cell_line"]), symbol(c["perturbation_target"])) for c in contexts]
        if len(ctx_keys) != len(set(ctx_keys)):
            errors.append("duplicate stage1 context")
        if not isinstance(genes, list) or not 1 <= len(genes) <= 32:
            raise ValueError("candidate_genes must contain 1..32 symbols")
        if len({symbol(g) for g in genes}) != len(genes):
            errors.append("duplicate candidate_genes")
        pc = plan.get("pairwise_comparison")
        if pc is not None:
            if not isinstance(pc, dict):
                errors.append("pairwise_comparison must be null or object")
            else:
                cell_name(pc["cell_line"]); symbol(pc["target_a"]); symbol(pc["target_b"])
        ct = plan.get("conditional_transfer")
        if ct is not None:
            if not isinstance(ct, dict):
                errors.append("conditional_transfer must be null or object")
            else:
                cell_name(ct["source_cell"]); cell_name(ct["target_cell"])
                symbol(ct["target_a"]); symbol(ct["target_b"])
        if use_skill:
            skills = plan.get("skills")
            if not isinstance(skills, list) or not skills or any(s not in ALLOWED_SKILLS for s in skills):
                errors.append("skills must be a non-empty list of valid skill IDs")
        if not isinstance(plan.get("steps"), list) or not plan["steps"]:
            errors.append("missing execution steps")
    except (KeyError, TypeError, ValueError) as exc:
        errors.append(f"invalid plan: {exc}")
    return errors


def verify(
    plan: dict[str, Any],
    answer: Any,
    merged_facts: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Deterministically verify answer against plan + actual tool-returned two-layer ledger."""
    errors: list[dict[str, str]] = []

    def fail(category: str, field: str, detail: str = "") -> None:
        item = {"category": category, "field": field}
        if detail:
            item["detail"] = detail
        errors.append(item)

    if not isinstance(answer, dict):
        return [{"category": "schema", "field": "$", "detail": "answer must be JSON object"}]
    observations = answer.get("observations")
    comparisons = answer.get("comparisons")
    cross_comps = answer.get("cross_cell_comparisons")
    if not isinstance(observations, list) or not isinstance(comparisons, list) or not isinstance(cross_comps, list):
        return [{"category": "schema", "field": "top_level", "detail": "observations, comparisons, cross_cell_comparisons must be arrays"}]

    ledger = {scope_key(f): f for f in merged_facts}

    # 1. Determine expected Stage-1 scopes from plan
    stage1_contexts = [(cell_name(c["cell_line"]), symbol(c["perturbation_target"])) for c in plan["stage1_contexts"]]
    candidate_genes = [symbol(g) for g in plan["candidate_genes"]]
    expected_obs: set[tuple[str, str, str]] = {
        (cell, target, gene) for cell, target in stage1_contexts for gene in candidate_genes
    }

    # 2. If conditional_transfer is planned, derive triggered genes strictly from ledger Stage-1 facts
    ct = plan.get("conditional_transfer")
    triggered_genes: list[str] = []
    stage1_rel_by_gene: dict[str, str] = {}
    if isinstance(ct, dict):
        src_cell = cell_name(ct["source_cell"])
        tgt_cell = cell_name(ct["target_cell"])
        ta = symbol(ct["target_a"])
        tb = symbol(ct["target_b"])
        trigger_rels = set(ct.get("trigger_relations") or ["CONCORDANT", "DISCORDANT"])
        for g in candidate_genes:
            fa = ledger.get((src_cell, ta, g))
            fb = ledger.get((src_cell, tb, g))
            sa = fa["resolved_status"] if fa else None
            sb = fb["resolved_status"] if fb else None
            if sa is None or sb is None:
                # Stage 1 incomplete in ledger; will also be caught below
                continue
            rel = pair_relation_from_status(sa, sb)
            stage1_rel_by_gene[g] = rel
            if rel in trigger_rels:
                triggered_genes.append(g)
                expected_obs.add((tgt_cell, ta, g))
                expected_obs.add((tgt_cell, tb, g))

    # 3. Verify every observation in answer
    seen_obs: set[tuple[str, str, str]] = set()
    for idx, obs in enumerate(observations):
        field = f"observations[{idx}]"
        if not isinstance(obs, dict):
            fail("schema", field)
            continue
        try:
            key = (cell_name(obs["cell_line"]), symbol(obs["perturbation_target"]), symbol(obs["response_gene"]))
        except (KeyError, TypeError, ValueError):
            fail("schema", field, "invalid cell_line/perturbation_target/response_gene")
            continue
        if key in seen_obs:
            fail("duplicate_scope", field, str(key))
        seen_obs.add(key)
        if key not in expected_obs:
            cat = "extra_non_triggered_observation" if isinstance(ct, dict) and key[0] == cell_name(ct["target_cell"]) else "unexpected_scope"
            fail(cat, field, str(key))
            continue

        fact = ledger.get(key)
        if fact is None or not fact["de_checked"]:
            fail("de_not_queried", field, f"lookup_de not called for {key}")
            continue
        if fact["de_status"] == "DE" and not fact["dir_checked"]:
            fail("dir_not_queried", field, f"DE=1 requires lookup_direction for {key}")
            continue
        expected_status = fact["resolved_status"]
        if obs.get("status") != expected_status:
            fail("status_conflict", field + ".status", f"expected {expected_status} from ledger")
        if "de_evidence_id" not in obs or obs["de_evidence_id"] != fact["de_evidence_id"]:
            fail("de_evidence_mismatch", field + ".de_evidence_id", f"expected exact ledger DE evidence ID for {key}")
        expected_dir_ev = fact["dir_evidence_id"] if fact["de_status"] == "DE" else None
        if "dir_evidence_id" not in obs or obs["dir_evidence_id"] != expected_dir_ev:
            fail("dir_evidence_mismatch", field + ".dir_evidence_id", f"expected exact ledger Dir evidence ID for {key}")

    for missing_key in sorted(expected_obs - seen_obs):
        fact = ledger.get(missing_key)
        if fact is None or not fact["de_checked"]:
            fail("missing_observation_unqueried", str(missing_key), "call lookup_de (and lookup_direction if DE) then include in observations")
        elif fact["de_status"] == "DE" and not fact["dir_checked"]:
            fail("missing_observation_dir_unqueried", str(missing_key), "call lookup_direction then include in observations")
        else:
            fail("missing_observation", str(missing_key), "present in ledger but omitted from observations")

    # 4. Verify pairwise comparisons
    pc = plan.get("pairwise_comparison")
    if pc is None and isinstance(ct, dict):
        pc = {"cell_line": ct["source_cell"], "target_a": ct["target_a"], "target_b": ct["target_b"]}

    if pc is None:
        if comparisons:
            fail("unexpected_comparisons", "comparisons", "no pairwise comparison planned; must be []")
    else:
        pc_cell = cell_name(pc["cell_line"])
        ta, tb = symbol(pc["target_a"]), symbol(pc["target_b"])
        seen_comp_genes: set[str] = set()
        for idx, comp in enumerate(comparisons):
            field = f"comparisons[{idx}]"
            if not isinstance(comp, dict) or not isinstance(comp.get("gene"), str):
                fail("schema", field)
                continue
            gene = comp["gene"]
            if gene in seen_comp_genes or gene not in candidate_genes:
                fail("comparison_scope", field, f"duplicate or unexpected gene {gene}")
                continue
            seen_comp_genes.add(gene)
            try:
                c_cell = cell_name(comp.get("cell_line"))
            except ValueError:
                c_cell = ""
            if c_cell != pc_cell or comp.get("target_a") != ta or comp.get("target_b") != tb:
                fail("comparison_scope", field, f"must match ({pc_cell}, {ta}, {tb})")
            fa = ledger.get((pc_cell, ta, gene))
            fb = ledger.get((pc_cell, tb, gene))
            sa = fa["resolved_status"] if fa else None
            sb = fb["resolved_status"] if fb else None
            if sa is None or sb is None:
                fail("comparison_unqueried", field, f"missing resolved two-layer ledger facts for {gene}")
                continue
            exp_rel = pair_relation_from_status(sa, sb)
            if comp.get("relation") != exp_rel:
                fail("comparison_conflict", field + ".relation", f"expected {exp_rel} from ledger statuses ({sa}, {sb})")
        for g in sorted(set(candidate_genes) - seen_comp_genes):
            fail("missing_comparison", g)

    # 5. Verify conditional cross-cell comparisons
    if ct is None:
        if cross_comps:
            fail("unexpected_cross_cell", "cross_cell_comparisons", "must be []")
    else:
        src_cell = cell_name(ct["source_cell"])
        tgt_cell = cell_name(ct["target_cell"])
        ta, tb = symbol(ct["target_a"]), symbol(ct["target_b"])
        trig_set = set(triggered_genes)
        seen_cc: set[str] = set()
        for idx, cc in enumerate(cross_comps):
            field = f"cross_cell_comparisons[{idx}]"
            if not isinstance(cc, dict) or not isinstance(cc.get("gene"), str):
                fail("schema", field)
                continue
            gene = cc["gene"]
            if gene in seen_cc:
                fail("duplicate_cross_cell", field, gene)
                continue
            seen_cc.add(gene)
            if gene not in trig_set:
                fail("extra_non_triggered_cross_cell", field, f"{gene} was not co-DE in {src_cell}")
                continue
            fa = ledger.get((tgt_cell, ta, gene))
            fb = ledger.get((tgt_cell, tb, gene))
            sa = fa["resolved_status"] if fa else None
            sb = fb["resolved_status"] if fb else None
            if sa is None or sb is None:
                fail("cross_cell_unqueried", field, f"missing resolved {tgt_cell} ledger facts for {gene}")
                continue
            exp_src_rel = stage1_rel_by_gene[gene]
            exp_tgt_rel = pair_relation_from_status(sa, sb)
            exp_transfer = transfer_from_relations(exp_src_rel, exp_tgt_rel)
            if cc.get("source_cell") != src_cell or cc.get("target_cell") != tgt_cell:
                fail("cross_cell_scope", field)
            if cc.get("target_a") != ta or cc.get("target_b") != tb:
                fail("cross_cell_scope", field)
            if cc.get("source_relation") != exp_src_rel:
                fail("cross_cell_conflict", field + ".source_relation", f"expected {exp_src_rel}")
            if cc.get("target_relation") != exp_tgt_rel:
                fail("cross_cell_conflict", field + ".target_relation", f"expected {exp_tgt_rel}")
            if cc.get("transfer_status") != exp_transfer:
                fail("cross_cell_conflict", field + ".transfer_status", f"expected {exp_transfer}")
        for g in sorted(trig_set - seen_cc):
            fail("missing_cross_cell", g, f"triggered co-DE gene {g} missing from cross_cell_comparisons")

    return errors
