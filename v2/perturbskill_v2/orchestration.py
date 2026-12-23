"""Six controlled variants (Direct LLM, Standard ReAct, 3 ablations, PerturbSkill V2) with uniform budgets."""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from . import prompts
from .budget import BudgetError, SpendGuard
from .client import APIError, Client, Settings, parse_object
from .common import append_event, utc_now
from .data import TOOLS, lookup_de, lookup_direction
from .memory import TwoLayerEvidenceLedger
from .verifier import validate_plan, verify

VARIANTS = (
    "direct_llm",
    "react_baseline",
    "w/o_skill",
    "w/o_evidence_contract",
    "single_agent",
    "ours",
)


def assistant_message(message: dict[str, Any]) -> dict[str, Any]:
    return {
        k: message[k]
        for k in ("role", "content", "tool_calls", "reasoning_content")
        if k in message
    }


class Task:
    """Isolated task state machine; identical primitives, budgets, and zero gold/file/shell access."""

    def __init__(
        self,
        variant: str,
        settings: Settings,
        db: Path,
        trace: Path,
        spend_guard: SpendGuard | None = None,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant: {variant}")
        self.variant = variant
        self.tools_enabled = variant != "direct_llm"
        self.is_react = variant == "react_baseline"
        self.skill_enabled = variant in ("w/o_evidence_contract", "single_agent", "ours")
        self.contract_enabled = variant in ("w/o_skill", "single_agent", "ours")
        self.multi_agent = variant in ("w/o_skill", "w/o_evidence_contract", "ours")
        self.client = Client(settings, trace, spend_guard)
        self.trace = trace
        self.db = db
        # Internal passive metrics ledger (exposed to model ONLY when contract_enabled=True)
        self._metrics_ledger = TwoLayerEvidenceLedger()
        self.memory = self._metrics_ledger if self.contract_enabled else None
        self.tool_calls = 0
        self.repairs = 0
        self.plan_repairs = 0
        self.final_repair_kind = "none"  # none | format_only | evidence_semantic
        self.plan: dict[str, Any] | None = None

    def event(self, event: str, **fields: Any) -> None:
        append_event(self.trace, {"event": event, **fields})

    def _handoff_ledger(self) -> str:
        if self.memory is None:
            raise ValueError("ledger handoff disabled by ablation")
        return "Coverage-Aware Two-Layer Evidence Ledger:\n" + json.dumps(
            self.memory.coverage_report(), ensure_ascii=False
        )

    async def act(
        self,
        messages: list[dict[str, Any]],
        role: str,
        *,
        final: bool,
    ) -> dict[str, Any]:
        """Run model tool-calling loop under uniform tool/call/deadline limits."""
        while True:
            # Never combine tools with response_format=json_object, as some models
            # (e.g., glm-5.3-flash) suppress tool_calls when json_object is forced.
            use_tools = TOOLS if self.tools_enabled else None
            message = await self.client.complete(
                messages,
                role=role,
                tools=use_tools,
                json_mode=(final and not use_tools),
            )
            messages.append(assistant_message(message))
            calls = message.get("tool_calls")
            if not calls:
                return message
            if not isinstance(calls, list):
                raise ValueError("invalid tool_calls array")
            for call in calls:
                if self.tool_calls >= self.client.settings.max_tool_calls:
                    raise BudgetError("task tool call budget exhausted")
                if self.client.remaining() <= 0:
                    raise BudgetError("task deadline exhausted before tool execution")
                self.tool_calls += 1
                try:
                    fn = call["function"]
                    fname = fn["name"]
                    args = parse_object(fn["arguments"])
                    if fname == "lookup_de":
                        facts = lookup_de(self.db, **args)
                        self._metrics_ledger.record_de(facts)
                    elif fname == "lookup_direction":
                        facts = lookup_direction(self.db, **args)
                        self._metrics_ledger.record_dir(facts)
                    else:
                        raise ValueError(f"disallowed tool: {fname}")
                    result: Any = facts
                    self.event("tool_result", role=role, tool=fname, call_id=call["id"], arguments=args, count=len(facts))
                except (ValueError, TypeError, KeyError) as exc:
                    result = {"error": str(exc)}
                    self.event("tool_error", role=role, error=str(exc))
                messages.append({
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": json.dumps(result, ensure_ascii=False),
                })

    async def repair(
        self,
        messages: list[dict[str, Any]],
        role: str,
        errors: Any,
        *,
        plan_stage: bool = False,
    ) -> dict[str, Any]:
        if plan_stage:
            if self.plan_repairs >= 1:
                raise ValueError("plan repair already used")
            self.plan_repairs += 1
        else:
            if self.repairs >= 1:
                raise ValueError("final local repair already used")
            self.repairs += 1
        self.event("repair", role=role, stage="plan" if plan_stage else "final", errors=errors)
        prompt = (
            "Repair ONLY the failed fields/scopes listed below. Return ONLY the required JSON object. "
            "If a required DE or Dir measurement was not yet queried, call lookup_de or lookup_direction first "
            "(do NOT re-query already covered scopes), then output the corrected JSON.\n"
            + json.dumps(errors, ensure_ascii=False)
        )
        if not plan_stage and self.memory is not None:
            prompt += "\n\nUpdated " + self._handoff_ledger()
        messages.append({"role": "user", "content": prompt})
        if plan_stage:
            message = await self.client.complete(messages, role=role, json_mode=True)
            messages.append(assistant_message(message))
            return message
        return await self.act(messages, role, final=True)

    async def run(self, query: str, task_id: str) -> dict[str, Any]:
        started = time.monotonic()
        result: dict[str, Any] = {
            "task_id": task_id,
            "variant": self.variant,
            "query": query,
            "started_at": utc_now(),
            "status": "failed",
            "initial_answer": None,
            "answer": None,
            "internal_errors_initial": [],
            "internal_errors": [],
            "final_repair_kind": "none",
            "is_test_fixture": False,
        }
        self.event(
            "task_start",
            task_id=task_id,
            variant=self.variant,
            architecture={
                "tools": self.tools_enabled,
                "react": self.is_react,
                "multi_agent": self.multi_agent,
                "skill": self.skill_enabled,
                "evidence_contract": self.contract_enabled,
            },
        )
        try:
            if self.variant == "direct_llm":
                msgs = [
                    {"role": "system", "content": prompts.DIRECT_SYSTEM},
                    {"role": "user", "content": query},
                ]
                proposed = await self.client.complete(msgs, role="DirectLLM", tools=None, json_mode=True)
                answer = parse_object(proposed.get("content"))
                result["initial_answer"] = answer
                result["answer"] = answer
                result["status"] = "completed"
            elif self.variant == "react_baseline":
                msgs = [
                    {"role": "system", "content": prompts.REACT_SYSTEM},
                    {"role": "user", "content": query},
                ]
                proposed = await self.act(msgs, "ReAct", final=True)
                answer = parse_object(proposed.get("content"))
                result["initial_answer"] = answer
                result["answer"] = answer
                result["status"] = "completed"
            else:
                # Planning stage (Coordinator or Single)
                plan_role = "Coordinator" if self.multi_agent else "Single"
                sys_plan = (
                    prompts.BASE
                    + ("\n" + prompts.COORDINATOR_PLAN if self.multi_agent else "\n" + prompts.SINGLE_ROLE + "\n" + prompts.COORDINATOR_PLAN)
                    + ("\n" + prompts.SKILL_CATALOG if self.skill_enabled else "")
                )
                planning = [
                    {"role": "system", "content": sys_plan},
                    {"role": "user", "content": query},
                ]
                msg = await self.client.complete(planning, role=plan_role, json_mode=True)
                planning.append(assistant_message(msg))
                try:
                    self.plan = parse_object(msg.get("content"))
                    p_errors = validate_plan(self.plan, use_skill=self.skill_enabled)
                except ValueError as exc:
                    p_errors = [f"JSON parsing: {exc}"]
                if p_errors:
                    msg = await self.repair(planning, plan_role, p_errors, plan_stage=True)
                    self.plan = parse_object(msg.get("content"))
                    p_errors = validate_plan(self.plan, use_skill=self.skill_enabled)
                    if p_errors:
                        raise ValueError("invalid plan after repair: " + str(p_errors))
                self.event("plan", role=plan_role, plan=self.plan)

                selected_skill_text = ""
                if self.skill_enabled:
                    selected_skill_text = "\n\n" + prompts.load_skills(self.plan["skills"])
                    self.event("skill_activation", skills=self.plan["skills"], steps=self.plan["steps"])

                plan_json = json.dumps(self.plan, ensure_ascii=False)

                if self.multi_agent:
                    ev_msgs = [
                        {"role": "system", "content": prompts.BASE + "\n" + prompts.EVIDENCE_ROLE + selected_skill_text},
                        {"role": "user", "content": query + "\n\nCoordinator plan:\n" + plan_json},
                    ]
                    ev_msg = await self.act(ev_msgs, "Evidence", final=False)
                    if self.contract_enabled:
                        handoff = self._handoff_ledger()
                        comp_role_prompt = prompts.COMPARATIVE_ROLE_LEDGER
                    else:
                        handoff = "Evidence Agent conversation transcript:\n" + json.dumps(ev_msgs[1:], ensure_ascii=False)
                        comp_role_prompt = prompts.COMPARATIVE_ROLE_TRANSCRIPT
                    self.event("handoff", kind="ledger" if self.contract_enabled else "transcript")
                    final_msgs = [
                        {"role": "system", "content": prompts.BASE + "\n" + comp_role_prompt + selected_skill_text},
                        {
                            "role": "user",
                            "content": (
                                query
                                + "\n\nCoordinator plan:\n" + plan_json
                                + "\n\n" + handoff
                                + "\n\nEvidence Agent note:\n" + (ev_msg.get("content") or "")
                            ),
                        },
                    ]
                    final_role = "Comparative"
                else:
                    final_msgs = planning
                    final_msgs.append({
                        "role": "user",
                        "content": (
                            selected_skill_text
                            + "\nExecute your plan now using lookup_de and lookup_direction (do not make redundant queries), "
                            "then output ONLY the final JSON object."
                        ),
                    })
                    final_role = "Single"

                proposed = await self.act(final_msgs, final_role, final=True)
                try:
                    initial_answer: dict[str, Any] | None = parse_object(proposed.get("content"))
                    init_errors: list[dict[str, str]] = []
                except ValueError as exc:
                    initial_answer = None
                    init_errors = [{"category": "json_parse", "field": "$", "detail": str(exc)}]

                result["initial_answer"] = initial_answer
                if initial_answer is not None and self.memory is not None:
                    init_errors = verify(self.plan, initial_answer, self.memory.merged_entries())
                    self.event("verification", stage="initial", errors=init_errors)
                result["internal_errors_initial"] = init_errors

                answer = initial_answer
                errors = init_errors

                # Only contract-enabled variants get deterministic Verifier + bounded 1x local repair.
                # Note: For w/o_evidence_contract, no verifier exists; if JSON parse failed, no repair either.
                if errors and self.contract_enabled and self.repairs == 0:
                    only_format = all(e.get("category") in ("json_parse", "schema") for e in errors)
                    self.final_repair_kind = "format_only" if only_format else "evidence_semantic"
                    proposed = await self.repair(final_msgs, final_role, errors, plan_stage=False)
                    try:
                        answer = parse_object(proposed.get("content"))
                        errors = verify(self.plan, answer, self.memory.merged_entries()) if self.memory else []
                    except ValueError as exc:
                        answer = None
                        errors = [{"category": "json_parse", "field": "$", "detail": str(exc)}]
                    self.event("verification", stage="after_repair", repair_kind=self.final_repair_kind, errors=errors)

                result["answer"] = answer
                result["internal_errors"] = errors
                result["final_repair_kind"] = self.final_repair_kind
                result["status"] = "completed" if (answer is not None and not errors) else "verification_failed"
        except (APIError, BudgetError, ValueError, TypeError, KeyError, sqlite3.Error, OSError) as exc:
            result["error"] = {"type": type(exc).__name__, "message": str(exc)}
            self.event("task_error", error=result["error"])

        ledger_stats = self._metrics_ledger.coverage_report()["stats"]
        result.update({
            "elapsed_seconds": time.monotonic() - started,
            "llm_calls": self.client.calls,
            "tool_calls": self.tool_calls,
            "repairs": self.repairs,
            "plan_repairs": self.plan_repairs,
            "returned_models": sorted(self.client.returned_models),
            "unique_de_facts": ledger_stats["unique_de_facts"],
            "unique_dir_facts": ledger_stats["unique_dir_facts"],
            "redundant_de_facts": ledger_stats["redundant_de_facts"],
            "redundant_dir_facts": ledger_stats["redundant_dir_facts"],
            "redundant_total_facts": ledger_stats["redundant_de_facts"] + ledger_stats["redundant_dir_facts"],
            **self.client.usage(),
        })
        self.event("task_end", status=result["status"], calls=self.client.calls, tool_calls=self.tool_calls)
        return result
