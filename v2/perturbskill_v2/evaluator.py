"""Independent external deterministic evaluator for PerturbSkill V2 (reads gold only here)."""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from .common import read_json, write_json
from .orchestration import VARIANTS

TASK_DIR = Path("outputs/perturbskill_v2_tasks")


def _norm_cell(val: Any) -> str:
    return val.upper() if isinstance(val, str) else ""


def score_answer(gold: dict[str, Any], answer: Any) -> dict[str, Any]:
    """Deterministically score one model answer against gold across all V2 dimensions."""
    gold_obs = {
        (o["cell_line"], o["perturbation_target"], o["response_gene"]): o
        for o in gold["observations"]
    }
    gold_comps = {
        (c["cell_line"], c["target_a"], c["target_b"], c["gene"]): c["relation"]
        for c in gold.get("comparisons", [])
    }
    gold_cc = {
        (cc["source_cell"], cc["target_cell"], cc["target_a"], cc["target_b"], cc["gene"]): cc
        for cc in gold.get("cross_cell_comparisons", [])
    }

    total_obs = len(gold_obs)
    total_not_de_or_unm = sum(1 for o in gold_obs.values() if o["status"] in ("NOT_DE", "NOT_MEASURED"))
    total_comps = len(gold_comps)
    total_cc = len(gold_cc)

    base = {
        "valid_json": False,
        "strict_success": False,
        "obs_status_correct": 0,
        "obs_status_total": total_obs,
        "obs_evidence_correct": 0,
        "obs_evidence_total": total_obs,
        "not_de_vs_unm_correct": 0,
        "not_de_vs_unm_total": total_not_de_or_unm,
        "obs_extra_count": 0,
        "obs_missing_count": total_obs,
        "comp_correct": 0,
        "comp_total": total_comps,
        "comp_extra_count": 0,
        "cc_trigger_exact": (total_cc == 0),
        "cc_correct": 0,
        "cc_total": total_cc,
        "cc_extra_count": 0,
        "failure_reasons": [],
    }
    if not isinstance(answer, dict):
        base["failure_reasons"].append("invalid_or_missing_json")
        return base
    obs_list = answer.get("observations")
    comp_list = answer.get("comparisons")
    cc_list = answer.get("cross_cell_comparisons")
    if not isinstance(obs_list, list) or not isinstance(comp_list, list) or not isinstance(cc_list, list):
        base["failure_reasons"].append("missing_top_level_arrays")
        return base
    base["valid_json"] = True

    reasons: set[str] = set()

    # 1. Observations
    pred_obs: dict[tuple[str, str, str], dict[str, Any]] = {}
    dup_obs = False
    for o in obs_list:
        if not isinstance(o, dict):
            reasons.add("obs_schema_error")
            continue
        key = (_norm_cell(o.get("cell_line")), o.get("perturbation_target"), o.get("response_gene"))
        if key in pred_obs:
            dup_obs = True
            reasons.add("obs_duplicate")
        pred_obs[key] = o

    extra_obs = set(pred_obs.keys()) - set(gold_obs.keys())
    missing_obs = set(gold_obs.keys()) - set(pred_obs.keys())
    base["obs_extra_count"] = len(extra_obs)
    base["obs_missing_count"] = len(missing_obs)
    if extra_obs:
        reasons.add("obs_extra_scope")
    if missing_obs:
        reasons.add("obs_missing_scope")

    status_ok = 0
    ev_ok = 0
    ndu_ok = 0
    for key, g_o in gold_obs.items():
        p_o = pred_obs.get(key)
        if p_o is None:
            continue
        s_match = p_o.get("status") == g_o["status"]
        e_match = (
            s_match
            and p_o.get("de_evidence_id") == g_o["de_evidence_id"]
            and p_o.get("dir_evidence_id") == g_o["dir_evidence_id"]
        )
        if s_match:
            status_ok += 1
        else:
            if g_o["status"] in ("NOT_DE", "NOT_MEASURED"):
                reasons.add("not_de_vs_unmeasured_error")
            else:
                reasons.add("obs_status_mismatch")
        if e_match:
            ev_ok += 1
        elif s_match:
            reasons.add("obs_evidence_id_mismatch")
        if g_o["status"] in ("NOT_DE", "NOT_MEASURED") and s_match:
            ndu_ok += 1

    base["obs_status_correct"] = status_ok
    base["obs_evidence_correct"] = ev_ok
    base["not_de_vs_unm_correct"] = ndu_ok

    # 2. Pairwise comparisons
    pred_comps: dict[tuple[str, str, str, str], Any] = {}
    dup_comp = False
    for c in comp_list:
        if not isinstance(c, dict):
            reasons.add("comp_schema_error")
            continue
        key = (_norm_cell(c.get("cell_line")), c.get("target_a"), c.get("target_b"), c.get("gene"))
        if key in pred_comps:
            dup_comp = True
            reasons.add("comp_duplicate")
        pred_comps[key] = c.get("relation")

    extra_comps = set(pred_comps.keys()) - set(gold_comps.keys())
    base["comp_extra_count"] = len(extra_comps)
    if extra_comps:
        reasons.add("comp_extra")
    if set(gold_comps.keys()) - set(pred_comps.keys()):
        reasons.add("comp_missing")
    comp_ok = 0
    for key, g_rel in gold_comps.items():
        if pred_comps.get(key) == g_rel:
            comp_ok += 1
        elif key in pred_comps:
            reasons.add("comp_relation_mismatch")
    base["comp_correct"] = comp_ok

    # 3. Cross-cell conditional comparisons
    pred_cc: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    dup_cc = False
    for cc in cc_list:
        if not isinstance(cc, dict):
            reasons.add("cc_schema_error")
            continue
        key = (
            _norm_cell(cc.get("source_cell")),
            _norm_cell(cc.get("target_cell")),
            cc.get("target_a"),
            cc.get("target_b"),
            cc.get("gene"),
        )
        if key in pred_cc:
            dup_cc = True
            reasons.add("cc_duplicate")
        pred_cc[key] = cc

    extra_cc = set(pred_cc.keys()) - set(gold_cc.keys())
    base["cc_extra_count"] = len(extra_cc)
    if extra_cc:
        reasons.add("cc_extra_non_triggered")
    if set(gold_cc.keys()) - set(pred_cc.keys()):
        reasons.add("cc_missing_triggered")

    if total_cc > 0:
        pred_trig_genes = {k[4] for k in pred_cc.keys()}
        gold_trig_genes = {k[4] for k in gold_cc.keys()}
        # Also verify RPE1 observations match exactly triggered genes
        pred_rpe1_genes = {k[2] for k in pred_obs.keys() if k[0] == "RPE1"}
        base["cc_trigger_exact"] = (
            pred_trig_genes == gold_trig_genes
            and pred_rpe1_genes == gold_trig_genes
            and not extra_cc
        )
        if not base["cc_trigger_exact"]:
            reasons.add("cc_trigger_set_mismatch")

    cc_ok = 0
    for key, g_cc in gold_cc.items():
        p_cc = pred_cc.get(key)
        if p_cc is None:
            continue
        if (
            p_cc.get("source_relation") == g_cc["source_relation"]
            and p_cc.get("target_relation") == g_cc["target_relation"]
            and p_cc.get("transfer_status") == g_cc["transfer_status"]
        ):
            cc_ok += 1
        else:
            reasons.add("cc_transfer_mismatch")
    base["cc_correct"] = cc_ok

    strict = (
        not dup_obs
        and not dup_comp
        and not dup_cc
        and len(extra_obs) == 0
        and len(missing_obs) == 0
        and ev_ok == total_obs
        and len(extra_comps) == 0
        and comp_ok == total_comps
        and len(extra_cc) == 0
        and cc_ok == total_cc
        and (total_cc == 0 or base["cc_trigger_exact"])
    )
    base["strict_success"] = strict
    base["failure_reasons"] = sorted(reasons)
    return base


def mcnemar_exact_p(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar test p-value for discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # P(X <= k) under Bin(n, 0.5)
    prob = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * prob)


def bootstrap_ci(values: list[int], n_boot: int = 2000, seed: int = 20261222) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_boot):
        s = sum(values[rng.randrange(n)] for _ in range(n)) / n
        means.append(s)
    means.sort()
    return (means[int(0.025 * n_boot)], means[int(0.975 * n_boot)])


def evaluate_run(run_dir: Path, out_dir: Path) -> dict[str, Any]:
    config = read_json(run_dir / "config.json")
    split = config["split"]
    golds = {g["task_id"]: g for g in read_json(TASK_DIR / f"{split}_gold.json")}
    variants = [v for v in VARIANTS if v in config["variants"]]

    per_task_scores: list[dict[str, Any]] = []
    by_variant: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for job in config["schedule"]:
        pred_path = run_dir / "predictions" / f"{job['stem']}.json"
        if not pred_path.exists():
            continue
        pred = read_json(pred_path)
        tid = job["task_id"]
        gold = golds[tid]
        final_s = score_answer(gold, pred.get("answer"))
        init_s = score_answer(gold, pred.get("initial_answer"))
        entry = {
            "task_id": tid,
            "task_type": gold["task_type"],
            "variant": job["variant"],
            "run_status": pred.get("status"),
            "error": pred.get("error"),
            "final_repair_kind": pred.get("final_repair_kind", "none"),
            "repairs": pred.get("repairs", 0),
            "llm_calls": pred.get("llm_calls", 0),
            "tool_calls": pred.get("tool_calls", 0),
            "prompt_tokens": pred.get("prompt_tokens", 0),
            "completion_tokens": pred.get("completion_tokens", 0),
            "total_tokens": pred.get("total_tokens", 0),
            "elapsed_seconds": pred.get("elapsed_seconds", 0.0),
            "unique_facts": pred.get("unique_de_facts", 0) + pred.get("unique_dir_facts", 0),
            "redundant_facts": pred.get("redundant_total_facts", 0),
            "initial": init_s,
            "final": final_s,
        }
        per_task_scores.append(entry)
        by_variant[job["variant"]].append(entry)

    summary_rows: list[dict[str, Any]] = []
    by_variant_metrics: dict[str, Any] = {}

    for v in variants:
        items = by_variant.get(v, [])
        n = len(items)
        if n == 0:
            continue
        strict_vec = [1 if it["final"]["strict_success"] else 0 for it in items]
        init_vec = [1 if it["initial"]["strict_success"] else 0 for it in items]
        ci_lo, ci_hi = bootstrap_ci(strict_vec)

        def ratio(num_fn, den_fn) -> float:
            d = sum(den_fn(it) for it in items)
            return sum(num_fn(it) for it in items) / d if d else 0.0

        t3_items = [it for it in items if it["task_type"] == "V2-T3"]
        t3_trig_exact = sum(1 for it in t3_items if it["final"]["cc_trigger_exact"])

        # Per task type breakdown
        by_type = {}
        for tt in ("V2-T1", "V2-T2", "V2-T3"):
            sub = [it for it in items if it["task_type"] == tt]
            if sub:
                by_type[tt] = {
                    "strict_success": sum(1 for it in sub if it["final"]["strict_success"]),
                    "total": len(sub),
                    "rate": sum(1 for it in sub if it["final"]["strict_success"]) / len(sub),
                }

        # Repair breakdown
        ev_repairs_triggered = sum(1 for it in items if it["final_repair_kind"] == "evidence_semantic")
        ev_repairs_recovered = sum(
            1 for it in items
            if it["final_repair_kind"] == "evidence_semantic"
            and not it["initial"]["strict_success"]
            and it["final"]["strict_success"]
        )
        fmt_repairs_triggered = sum(1 for it in items if it["final_repair_kind"] == "format_only")
        fmt_repairs_recovered = sum(
            1 for it in items
            if it["final_repair_kind"] == "format_only"
            and not it["initial"]["strict_success"]
            and it["final"]["strict_success"]
        )

        # Failure taxonomy
        fail_counts: dict[str, int] = defaultdict(int)
        for it in items:
            if not it["final"]["strict_success"]:
                for r in it["final"]["failure_reasons"]:
                    fail_counts[r] += 1

        row = {
            "variant": v,
            "tasks": n,
            "initial_strict_success": sum(init_vec),
            "initial_strict_rate": sum(init_vec) / n,
            "strict_success": sum(strict_vec),
            "strict_rate": sum(strict_vec) / n,
            "strict_ci95_low": round(ci_lo, 4),
            "strict_ci95_high": round(ci_hi, 4),
            "obs_status_acc": ratio(lambda x: x["final"]["obs_status_correct"], lambda x: x["final"]["obs_status_total"]),
            "obs_evidence_acc": ratio(lambda x: x["final"]["obs_evidence_correct"], lambda x: x["final"]["obs_evidence_total"]),
            "not_de_vs_unm_acc": ratio(lambda x: x["final"]["not_de_vs_unm_correct"], lambda x: x["final"]["not_de_vs_unm_total"]),
            "comp_acc": ratio(lambda x: x["final"]["comp_correct"], lambda x: x["final"]["comp_total"]),
            "cc_transfer_acc": ratio(lambda x: x["final"]["cc_correct"], lambda x: x["final"]["cc_total"]),
            "t3_trigger_exact": t3_trig_exact,
            "t3_total": len(t3_items),
            "t3_trigger_rate": (t3_trig_exact / len(t3_items)) if t3_items else 0.0,
            "ev_repairs_triggered": ev_repairs_triggered,
            "ev_repairs_recovered": ev_repairs_recovered,
            "fmt_repairs_triggered": fmt_repairs_triggered,
            "fmt_repairs_recovered": fmt_repairs_recovered,
            "total_llm_calls": sum(it["llm_calls"] for it in items),
            "avg_llm_calls": sum(it["llm_calls"] for it in items) / n,
            "total_tool_calls": sum(it["tool_calls"] for it in items),
            "avg_tool_calls": sum(it["tool_calls"] for it in items) / n,
            "unique_facts": sum(it["unique_facts"] for it in items),
            "redundant_facts": sum(it["redundant_facts"] for it in items),
            "total_tokens": sum(it["total_tokens"] for it in items),
            "avg_tokens": sum(it["total_tokens"] for it in items) / n,
            "avg_seconds": sum(it["elapsed_seconds"] for it in items) / n,
            "by_task_type": by_type,
            "failure_taxonomy": dict(sorted(fail_counts.items())),
        }
        summary_rows.append(row)
        by_variant_metrics[v] = row

    # Paired McNemar tests: ours vs each baseline/ablation
    pairwise_tests: dict[str, Any] = {}
    if "ours" in by_variant:
        ours_map = {it["task_id"]: it["final"]["strict_success"] for it in by_variant["ours"]}
        for v in variants:
            if v == "ours" or v not in by_variant:
                continue
            other_map = {it["task_id"]: it["final"]["strict_success"] for it in by_variant[v]}
            common = sorted(set(ours_map) & set(other_map))
            ours_only = sum(1 for t in common if ours_map[t] and not other_map[t])
            other_only = sum(1 for t in common if not ours_map[t] and other_map[t])
            both_pass = sum(1 for t in common if ours_map[t] and other_map[t])
            both_fail = sum(1 for t in common if not ours_map[t] and not other_map[t])
            pairwise_tests[f"ours_vs_{v}"] = {
                "n": len(common),
                "ours_only_win": ours_only,
                "other_only_win": other_only,
                "both_pass": both_pass,
                "both_fail": both_fail,
                "mcnemar_exact_p": round(mcnemar_exact_p(ours_only, other_only), 6),
            }

    metrics = {
        "run_dir": str(run_dir),
        "split": split,
        "model": config["settings"]["model"],
        "variants": by_variant_metrics,
        "pairwise_mcnemar": pairwise_tests,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "metrics.json", metrics)
    write_json(out_dir / "scores.json", per_task_scores)

    # CSV summary
    csv_fields = [
        "variant", "tasks", "initial_strict_success", "initial_strict_rate",
        "strict_success", "strict_rate", "strict_ci95_low", "strict_ci95_high",
        "obs_status_acc", "obs_evidence_acc", "not_de_vs_unm_acc", "comp_acc",
        "cc_transfer_acc", "t3_trigger_rate", "ev_repairs_triggered", "ev_repairs_recovered",
        "fmt_repairs_triggered", "fmt_repairs_recovered", "total_llm_calls",
        "total_tool_calls", "unique_facts", "redundant_facts", "total_tokens",
        "avg_tokens", "avg_seconds",
    ]
    with (out_dir / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for r in summary_rows:
            w.writerow({k: r[k] for k in csv_fields})

    # Markdown report
    lines = [
        f"# PerturbSkill V2 Evaluation Summary ({split}, model={config['settings']['model']})",
        "",
        "| Variant | Pre-Repair | Strict Success | Obs Status | Evidence ID | NOT_DE vs Unm | Pairwise Comp | Cross-Cell | T3 Trigger | Ev Repairs (Rec/Trig) | Redundant Facts | Avg Tokens | Avg Sec |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        lines.append(
            f"| {r['variant']} | {r['initial_strict_success']}/{r['tasks']} ({r['initial_strict_rate']*100:.1f}%) "
            f"| {r['strict_success']}/{r['tasks']} ({r['strict_rate']*100:.1f}%) "
            f"| {r['obs_status_acc']*100:.1f}% | {r['obs_evidence_acc']*100:.1f}% "
            f"| {r['not_de_vs_unm_acc']*100:.1f}% | {r['comp_acc']*100:.1f}% "
            f"| {r['cc_transfer_acc']*100:.1f}% | {r['t3_trigger_exact']}/{r['t3_total']} "
            f"| {r['ev_repairs_recovered']}/{r['ev_repairs_triggered']} "
            f"| {r['redundant_facts']} | {r['avg_tokens']:.0f} | {r['avg_seconds']:.1f}s |"
        )
    if pairwise_tests:
        lines += ["", "## Paired McNemar Tests (Ours vs Others)", ""]
        for name, pt in pairwise_tests.items():
            lines.append(
                f"- `{name}`: ours_only={pt['ours_only_win']}, other_only={pt['other_only_win']}, "
                f"both_pass={pt['both_pass']}, both_fail={pt['both_fail']}, exact p={pt['mcnemar_exact_p']}"
            )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a PerturbSkill V2 run.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    evaluate_run(args.run_dir, args.out_dir)


if __name__ == "__main__":
    main()
