"""P1 extension runner (react_plus_skill, w/o_verifier, w/o_ledger + generalization set) without touching V1/V2 frozen code."""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import random
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path("v2").resolve()))

from perturbskill_v2 import prompts as v2_prompts
from perturbskill_v2.budget import BudgetError, SpendGuard
from perturbskill_v2.client import APIError, Client, Settings, parse_object
from perturbskill_v2.common import append_event, file_hash, read_json, utc_now, write_json
from perturbskill_v2.data import DEFAULT_DB, TOOLS, lookup_de, lookup_direction
from perturbskill_v2.evaluator import score_answer
from perturbskill_v2.memory import TwoLayerEvidenceLedger
from perturbskill_v2.orchestration import assistant_message
from perturbskill_v2.verifier import validate_plan, verify

EXT_VARIANTS = ("react_baseline", "react_plus_skill", "w/o_verifier", "w/o_ledger", "ours")

# Prompt addendum ONLY for variable-trigger awareness in Coordinator (still zero gold/answers)
COORD_PLAN_FLEX = v2_prompts.COORDINATOR_PLAN.replace(
    '"trigger_relations": ["CONCORDANT", "DISCORDANT"]',
    '"trigger_relations": array of exact Stage-1 relations requested by the user to trigger Stage 2 (e.g., ["CONCORDANT"], ["DISCORDANT"], or ["CONCORDANT", "DISCORDANT"])',
)


class ExtTask:
    """Runs P1 extension variants cleanly using the exact same V2 primitives, Skills, Ledger, and Verifier."""

    def __init__(self, variant: str, settings: Settings, db: Path, trace: Path, spend_guard: SpendGuard | None = None, *, flex_triggers: bool = False) -> None:
        if variant not in EXT_VARIANTS:
            raise ValueError(f"unknown ext variant: {variant}")
        self.variant = variant
        self.flex_triggers = flex_triggers
        self.client = Client(settings, trace, spend_guard)
        self.trace = trace
        self.db = db
        self._passive_ledger = TwoLayerEvidenceLedger()
        self.use_ledger_handoff = variant in ("w/o_verifier", "ours")
        self.use_verifier = variant in ("w/o_ledger", "ours")
        self.tool_calls = 0
        self.repairs = 0
        self.plan_repairs = 0
        self.final_repair_kind = "none"
        self.plan: dict[str, Any] | None = None

    def event(self, event: str, **fields: Any) -> None:
        append_event(self.trace, {"event": event, **fields})

    def _handoff_ledger(self) -> str:
        return "Coverage-Aware Two-Layer Evidence Ledger:\n" + json.dumps(
            self._passive_ledger.coverage_report(), ensure_ascii=False
        )

    async def act(self, messages: list[dict[str, Any]], role: str) -> dict[str, Any]:
        while True:
            message = await self.client.complete(messages, role=role, tools=TOOLS, json_mode=False)
            messages.append(assistant_message(message))
            calls = message.get("tool_calls")
            if not calls:
                return message
            for call in calls:
                if self.tool_calls >= self.client.settings.max_tool_calls:
                    raise BudgetError("task tool call budget exhausted")
                if self.client.remaining() <= 0:
                    raise BudgetError("task deadline exhausted")
                self.tool_calls += 1
                try:
                    fn = call["function"]
                    fname = fn["name"]
                    args = parse_object(fn["arguments"])
                    if fname == "lookup_de":
                        facts = lookup_de(self.db, **args)
                        self._passive_ledger.record_de(facts)
                    elif fname == "lookup_direction":
                        facts = lookup_direction(self.db, **args)
                        self._passive_ledger.record_dir(facts)
                    else:
                        raise ValueError(f"disallowed tool: {fname}")
                    res: Any = facts
                    self.event("tool_result", role=role, tool=fname, call_id=call["id"], arguments=args, count=len(facts))
                except (ValueError, TypeError, KeyError) as exc:
                    res = {"error": str(exc)}
                    self.event("tool_error", role=role, error=str(exc))
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(res, ensure_ascii=False)})

    async def repair(self, messages: list[dict[str, Any]], role: str, errors: Any, *, plan_stage: bool = False) -> dict[str, Any]:
        if plan_stage:
            if self.plan_repairs >= 1: raise ValueError("plan repair used")
            self.plan_repairs += 1
        else:
            if self.repairs >= 1: raise ValueError("final repair used")
            self.repairs += 1
        self.event("repair", role=role, stage="plan" if plan_stage else "final", errors=errors)
        prompt = (
            "Repair ONLY the failed fields/scopes listed below. Return ONLY the required JSON object. "
            "If a required DE or Dir measurement was not yet queried, call lookup_de or lookup_direction first, "
            "then output the corrected JSON.\n" + json.dumps(errors, ensure_ascii=False)
        )
        # Note: w/o_ledger does NOT inject the structured ledger during repair either!
        if not plan_stage and self.use_ledger_handoff:
            prompt += "\n\nUpdated " + self._handoff_ledger()
        messages.append({"role": "user", "content": prompt})
        if plan_stage:
            msg = await self.client.complete(messages, role=role, json_mode=True)
            messages.append(assistant_message(msg))
            return msg
        return await self.act(messages, role)

    async def run(self, query: str, task_id: str) -> dict[str, Any]:
        started = time.monotonic()
        result: dict[str, Any] = {
            "task_id": task_id, "variant": self.variant, "query": query,
            "started_at": utc_now(), "status": "failed",
            "initial_answer": None, "answer": None,
            "internal_errors_initial": [], "internal_errors": [],
            "final_repair_kind": "none", "is_test_fixture": False,
        }
        self.event("task_start", task_id=task_id, variant=self.variant)
        try:
            if self.variant == "react_baseline":
                msgs = [{"role": "system", "content": v2_prompts.REACT_SYSTEM}, {"role": "user", "content": query}]
                proposed = await self.act(msgs, "ReAct")
                ans = parse_object(proposed.get("content"))
                result["initial_answer"] = ans
                result["answer"] = ans
                result["status"] = "completed"
            elif self.variant == "react_plus_skill":
                # Give Standard ReAct the exact same 3 domain Skill documents (no ledger, no verifier, single agent)
                all_skills = v2_prompts.load_skills(list(v2_prompts.ALLOWED_SKILLS))
                sys_prompt = v2_prompts.REACT_SYSTEM + "\n\nFollow the applicable domain Skills below:\n\n" + all_skills
                msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": query}]
                proposed = await self.act(msgs, "ReActSkill")
                ans = parse_object(proposed.get("content"))
                result["initial_answer"] = ans
                result["answer"] = ans
                result["status"] = "completed"
            else:
                # Three-role multi-agent (w/o_verifier, w/o_ledger, ours)
                plan_prompt = COORD_PLAN_FLEX if self.flex_triggers else v2_prompts.COORDINATOR_PLAN
                sys_plan = v2_prompts.BASE + "\n" + plan_prompt + "\n" + v2_prompts.SKILL_CATALOG
                planning = [{"role": "system", "content": sys_plan}, {"role": "user", "content": query}]
                msg = await self.client.complete(planning, role="Coordinator", json_mode=True)
                planning.append(assistant_message(msg))
                try:
                    self.plan = parse_object(msg.get("content"))
                    p_errs = validate_plan(self.plan, use_skill=True)
                except ValueError as exc:
                    p_errs = [f"JSON parsing: {exc}"]
                if p_errs:
                    msg = await self.repair(planning, "Coordinator", p_errs, plan_stage=True)
                    self.plan = parse_object(msg.get("content"))
                    p_errs = validate_plan(self.plan, use_skill=True)
                    if p_errs:
                        raise ValueError("invalid plan after repair: " + str(p_errs))
                self.event("plan", role="Coordinator", plan=self.plan)

                skill_text = "\n\n" + v2_prompts.load_skills(self.plan["skills"])
                plan_json = json.dumps(self.plan, ensure_ascii=False)

                ev_msgs = [
                    {"role": "system", "content": v2_prompts.BASE + "\n" + v2_prompts.EVIDENCE_ROLE + skill_text},
                    {"role": "user", "content": query + "\n\nCoordinator plan:\n" + plan_json},
                ]
                ev_msg = await self.act(ev_msgs, "Evidence")

                if self.use_ledger_handoff:
                    handoff = self._handoff_ledger()
                    comp_prompt = v2_prompts.COMPARATIVE_ROLE_LEDGER
                else:
                    handoff = "Evidence Agent conversation transcript:\n" + json.dumps(ev_msgs[1:], ensure_ascii=False)
                    comp_prompt = v2_prompts.COMPARATIVE_ROLE_TRANSCRIPT
                self.event("handoff", kind="ledger" if self.use_ledger_handoff else "transcript")

                final_msgs = [
                    {"role": "system", "content": v2_prompts.BASE + "\n" + comp_prompt + skill_text},
                    {
                        "role": "user",
                        "content": (
                            query + "\n\nCoordinator plan:\n" + plan_json
                            + "\n\n" + handoff + "\n\nEvidence Agent note:\n" + (ev_msg.get("content") or "")
                        ),
                    },
                ]
                proposed = await self.act(final_msgs, "Comparative")
                try:
                    init_ans: dict[str, Any] | None = parse_object(proposed.get("content"))
                    init_errs: list[dict[str, str]] = []
                except ValueError as exc:
                    init_ans = None
                    init_errs = [{"category": "json_parse", "field": "$", "detail": str(exc)}]
                result["initial_answer"] = init_ans

                if init_ans is not None and self.use_verifier:
                    # Verifier checks against passively recorded tool facts (never gold/DB)
                    init_errs = verify(self.plan, init_ans, self._passive_ledger.merged_entries())
                    self.event("verification", stage="initial", errors=init_errs)
                result["internal_errors_initial"] = init_errs

                ans = init_ans
                errs = init_errs
                if errs and self.use_verifier and self.repairs == 0:
                    only_fmt = all(e.get("category") in ("json_parse", "schema") for e in errs)
                    self.final_repair_kind = "format_only" if only_fmt else "evidence_semantic"
                    proposed = await self.repair(final_msgs, "Comparative", errs, plan_stage=False)
                    try:
                        ans = parse_object(proposed.get("content"))
                        errs = verify(self.plan, ans, self._passive_ledger.merged_entries())
                    except ValueError as exc:
                        ans = None
                        errs = [{"category": "json_parse", "field": "$", "detail": str(exc)}]
                    self.event("verification", stage="after_repair", repair_kind=self.final_repair_kind, errors=errs)

                result["answer"] = ans
                result["internal_errors"] = errs
                result["final_repair_kind"] = self.final_repair_kind
                result["status"] = "completed" if (ans is not None and not errs) else "verification_failed"
        except (APIError, BudgetError, ValueError, TypeError, KeyError, sqlite3.Error, OSError) as exc:
            result["error"] = {"type": type(exc).__name__, "message": str(exc)}
            self.event("task_error", error=result["error"])

        stats = self._passive_ledger.coverage_report()["stats"]
        result.update({
            "elapsed_seconds": time.monotonic() - started,
            "llm_calls": self.client.calls,
            "tool_calls": self.tool_calls,
            "repairs": self.repairs,
            "plan_repairs": self.plan_repairs,
            "returned_models": sorted(self.client.returned_models),
            "unique_de_facts": stats["unique_de_facts"],
            "unique_dir_facts": stats["unique_dir_facts"],
            "redundant_de_facts": stats["redundant_de_facts"],
            "redundant_dir_facts": stats["redundant_dir_facts"],
            "redundant_total_facts": stats["redundant_de_facts"] + stats["redundant_dir_facts"],
            **self.client.usage(),
        })
        self.event("task_end", status=result["status"], calls=self.client.calls, tool_calls=self.tool_calls)
        return result


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson binomial confidence interval via beta inversion (bisection)."""
    if n <= 0:
        return (0.0, 0.0)

    def binom_tail_upper(p: float, k_val: int) -> float:
        # P(X <= k_val)
        return sum(math.comb(n, i) * (p ** i) * ((1 - p) ** (n - i)) for i in range(k_val + 1))

    def binom_tail_lower(p: float, k_val: int) -> float:
        # P(X >= k_val)
        return sum(math.comb(n, i) * (p ** i) * ((1 - p) ** (n - i)) for i in range(k_val, n + 1))

    if k == 0:
        lo = 0.0
    else:
        a, b = 0.0, 1.0
        for _ in range(60):
            mid = (a + b) / 2.0
            if binom_tail_lower(mid, k) < alpha / 2.0:
                a = mid
            else:
                b = mid
        lo = (a + b) / 2.0

    if k == n:
        hi = 1.0
    else:
        a, b = 0.0, 1.0
        for _ in range(60):
            mid = (a + b) / 2.0
            if binom_tail_upper(mid, k) > alpha / 2.0:
                a = mid
            else:
                b = mid
        hi = (a + b) / 2.0
    return (round(lo, 4), round(hi, 4))


def score_ext_answer(gold: dict[str, Any], answer: Any) -> dict[str, Any]:
    """Score using V2 score_answer, fixing cc_trigger_exact target_cell dynamically for RPE1->K562."""
    sc = score_answer(gold, answer)
    gold_cc = gold.get("cross_cell_comparisons", [])
    if gold_cc and isinstance(answer, dict) and isinstance(answer.get("observations"), list) and isinstance(answer.get("cross_cell_comparisons"), list):
        tgt_cell = gold_cc[0]["target_cell"].upper()
        if tgt_cell != "RPE1":
            gold_trig = {c["gene"] for c in gold_cc}
            pred_trig = {c.get("gene") for c in answer["cross_cell_comparisons"] if isinstance(c, dict)}
            pred_tgt_obs = {
                o.get("response_gene") for o in answer["observations"]
                if isinstance(o, dict) and isinstance(o.get("cell_line"), str) and o["cell_line"].upper() == tgt_cell
            }
            sc["cc_trigger_exact"] = (pred_trig == gold_trig and pred_tgt_obs == gold_trig and sc["cc_extra_count"] == 0)
            if sc["cc_trigger_exact"] and "cc_trigger_set_mismatch" in sc["failure_reasons"]:
                sc["failure_reasons"] = [r for r in sc["failure_reasons"] if r != "cc_trigger_set_mismatch"]
            sc["strict_success"] = (
                sc["valid_json"]
                and sc["obs_extra_count"] == 0
                and sc["obs_missing_count"] == 0
                and sc["obs_evidence_correct"] == sc["obs_evidence_total"]
                and sc["comp_extra_count"] == 0
                and sc["comp_correct"] == sc["comp_total"]
                and sc["cc_extra_count"] == 0
                and sc["cc_correct"] == sc["cc_total"]
                and sc["cc_trigger_exact"]
                and not sc["failure_reasons"]
            )
    return sc


def evaluate_ext(run_dir: Path, gold_path: Path, out_dir: Path) -> dict[str, Any]:
    cfg = read_json(run_dir / "config.json")
    golds = {g["task_id"]: g for g in read_json(gold_path)}
    by_var = defaultdict(list)
    scores = []
    for job in cfg["schedule"]:
        pp = run_dir / "predictions" / f"{job['stem']}.json"
        if not pp.exists(): continue
        pred = read_json(pp)
        gold = golds[job["task_id"]]
        entry = {
            "task_id": job["task_id"], "task_type": gold["task_type"], "variant": job["variant"],
            "run_status": pred.get("status"), "error": pred.get("error"),
            "final_repair_kind": pred.get("final_repair_kind", "none"),
            "llm_calls": pred.get("llm_calls", 0), "tool_calls": pred.get("tool_calls", 0),
            "total_tokens": pred.get("total_tokens", 0), "elapsed_seconds": pred.get("elapsed_seconds", 0.0),
            "redundant_facts": pred.get("redundant_total_facts", 0),
            "initial": score_ext_answer(gold, pred.get("initial_answer")),
            "final": score_ext_answer(gold, pred.get("answer")),
        }
        scores.append(entry)
        by_var[job["variant"]].append(entry)

    summary = {}
    lines = [
        f"# P1 Extension Evaluation ({cfg['dataset_name']}, model={cfg['settings']['model']})",
        "",
        "| Variant | Pre-Repair | Strict Success (95% CP CI) | Obs St. | CSV ID | Pair. | Cross | Sem. Rep. | Redund. | Avg Tok. | Avg Sec |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for v in cfg["variants"]:
        its = by_var.get(v, [])
        n = len(its)
        if not n: continue
        ss = sum(1 for x in its if x["final"]["strict_success"])
        pre = sum(1 for x in its if x["initial"]["strict_success"])
        lo, hi = clopper_pearson_ci(ss, n)
        def rat(f1, f2):
            d = sum(f2(x) for x in its)
            return sum(f1(x) for x in its) / d if d else 0.0
        ev_trig = sum(1 for x in its if x["final_repair_kind"] == "evidence_semantic")
        ev_rec = sum(1 for x in its if x["final_repair_kind"] == "evidence_semantic" and not x["initial"]["strict_success"] and x["final"]["strict_success"])
        row = {
            "variant": v, "tasks": n,
            "initial_strict_success": pre, "initial_strict_rate": pre / n,
            "strict_success": ss, "strict_rate": ss / n,
            "cp_ci95_low": lo, "cp_ci95_high": hi,
            "obs_status_acc": rat(lambda x: x["final"]["obs_status_correct"], lambda x: x["final"]["obs_status_total"]),
            "obs_evidence_acc": rat(lambda x: x["final"]["obs_evidence_correct"], lambda x: x["final"]["obs_evidence_total"]),
            "comp_acc": rat(lambda x: x["final"]["comp_correct"], lambda x: x["final"]["comp_total"]),
            "cc_transfer_acc": rat(lambda x: x["final"]["cc_correct"], lambda x: x["final"]["cc_total"]),
            "ev_repairs_triggered": ev_trig, "ev_repairs_recovered": ev_rec,
            "redundant_facts": sum(x["redundant_facts"] for x in its),
            "total_tokens": sum(x["total_tokens"] for x in its),
            "avg_tokens": sum(x["total_tokens"] for x in its) / n,
            "avg_seconds": sum(x["elapsed_seconds"] for x in its) / n,
            "by_task_type": {
                tt: {
                    "strict_success": sum(1 for x in its if x["task_type"] == tt and x["final"]["strict_success"]),
                    "total": sum(1 for x in its if x["task_type"] == tt),
                }
                for tt in sorted({x["task_type"] for x in its})
            },
        }
        summary[v] = row
        lines.append(
            f"| {v} | {pre}/{n} ({pre/n*100:.1f}%) | {ss}/{n} ({ss/n*100:.1f}%) [{lo*100:.1f}, {hi*100:.1f}] "
            f"| {row['obs_status_acc']*100:.1f}% | {row['obs_evidence_acc']*100:.1f}% "
            f"| {row['comp_acc']*100:.1f}% | {row['cc_transfer_acc']*100:.1f}% "
            f"| {ev_rec}/{ev_trig} | {row['redundant_facts']} | {row['avg_tokens']:.0f} | {row['avg_seconds']:.1f}s |"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {"run_dir": str(run_dir), "model": cfg["settings"]["model"], "dataset": cfg["dataset_name"], "variants": summary}
    write_json(out_dir / "metrics.json", res)
    write_json(out_dir / "scores.json", scores)
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return res


async def run_ext(args: argparse.Namespace) -> None:
    run_dir: Path = args.run_dir
    questions_list = read_json(args.questions)
    variants = [v.strip() for v in args.variants.split(",")]
    settings = Settings(
        model=args.model, max_tokens=6144, max_calls=12, max_tool_calls=16,
        task_timeout=300.0, request_timeout=90.0, network_retries=4,
    )
    rng = random.Random(20261223)
    schedule = []
    for q in questions_list:
        order = variants.copy()
        rng.shuffle(order)
        for v in order:
            schedule.append({"variant": v, "task_id": q["task_id"], "stem": v.replace("/", "_") + "__" + q["task_id"]})

    rates = (1.0, 4.0) if "flash" in args.model.lower() else (8.0, 28.0)
    if args.resume and (run_dir / "config.json").exists():
        manifest = read_json(run_dir / "config.json")
    else:
        manifest = {
            "created_at": utc_now(), "dataset_name": args.dataset_name,
            "questions_path": str(args.questions), "questions_sha256": file_hash(args.questions),
            "settings": settings.public(), "variants": variants, "schedule": schedule,
            "flex_triggers": args.flex_triggers,
            "cost_guard": {"ledger": str(args.spend_ledger), "limit_cny": args.budget_cny,
                           "input_cny_per_million": rates[0], "output_cny_per_million": rates[1]},
        }
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "traces").mkdir()
        (run_dir / "predictions").mkdir()
        write_json(run_dir / "config.json", manifest, exclusive=True)

    spend = SpendGuard(Path(manifest["cost_guard"]["ledger"]), manifest["cost_guard"]["limit_cny"],
                       (manifest["cost_guard"]["input_cny_per_million"], manifest["cost_guard"]["output_cny_per_million"]))
    qmap = {q["task_id"]: q["query"] for q in questions_list}
    total = len(manifest["schedule"])
    for idx, job in enumerate(manifest["schedule"], 1):
        pp = run_dir / "predictions" / f"{job['stem']}.json"
        tp = run_dir / "traces" / f"{job['stem']}.jsonl"
        if pp.exists():
            continue
        task = ExtTask(job["variant"], settings, DEFAULT_DB, tp, spend, flex_triggers=manifest["flex_triggers"])
        res = await task.run(qmap[job["task_id"]], job["task_id"])
        write_json(pp, res, exclusive=True)
        logging.info(
            "[%d/%d] %s | %s -> %s (calls=%d, tools=%d, rep=%s, red=%d, tok=%d, %.1fs, guard=%.2f CNY)",
            idx, total, job["variant"], job["task_id"], res["status"], res["llm_calls"], res["tool_calls"],
            res.get("final_repair_kind"), res.get("redundant_total_facts", 0), res["total_tokens"],
            res["elapsed_seconds"], spend.used(),
        )
        await asyncio.sleep(0.5)
    logging.info("Ext run finished: %s (guard=%.2f CNY)", run_dir, spend.used())


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("run")
    pr.add_argument("--dataset-name", required=True)
    pr.add_argument("--questions", type=Path, required=True)
    pr.add_argument("--model", required=True)
    pr.add_argument("--variants", required=True)
    pr.add_argument("--run-dir", type=Path, required=True)
    pr.add_argument("--spend-ledger", type=Path, required=True)
    pr.add_argument("--budget-cny", type=float, default=60.0)
    pr.add_argument("--flex-triggers", action="store_true")
    pr.add_argument("--resume", action="store_true")

    pe = sub.add_parser("eval")
    pe.add_argument("--run-dir", type=Path, required=True)
    pe.add_argument("--gold", type=Path, required=True)
    pe.add_argument("--out-dir", type=Path, required=True)

    args = p.parse_args()
    if args.cmd == "run":
        asyncio.run(run_ext(args))
    else:
        evaluate_ext(args.run_dir, args.gold, args.out_dir)


if __name__ == "__main__":
    main()
