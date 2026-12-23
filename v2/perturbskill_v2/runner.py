"""Reproducible CLI runner for PerturbSkill V2 with freeze gate, concurrency, and resume."""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
import random
from pathlib import Path
from typing import Any

from .budget import SpendGuard
from .client import Settings
from .common import append_event, file_hash, read_json, utc_now, write_json
from .data import DEFAULT_DB
from .orchestration import VARIANTS, Task

TASK_DIR = Path("outputs/perturbskill_v2_tasks")
AUDIT_PATH = TASK_DIR / "v2_dataset_audit.json"
PROBE_PATH = Path("outputs/implementation_checks/v2_api_probe_001.json")


def v2_code_hashes() -> dict[str, str]:
    """Hash all V2 implementation files, skills, and tests (completely isolated from V1)."""
    paths = (
        sorted(Path("v2/perturbskill_v2").glob("*.py"))
        + sorted(Path("v2/skills").glob("*.md"))
        + sorted(Path("v2/tests").glob("*.py"))
    )
    return {p.as_posix(): file_hash(p) for p in paths}


def check_hashes(hashes: dict[str, str]) -> None:
    for name, expected in hashes.items():
        if file_hash(Path(name)) != expected:
            raise ValueError(f"frozen file changed: {name}")


def safe_stem(variant: str, task_id: str) -> str:
    return variant.replace("/", "_") + "__" + task_id


def cmd_freeze(args: argparse.Namespace) -> None:
    audit = read_json(AUDIT_PATH)
    probe = read_json(PROBE_PATH)
    if not audit.get("passed"):
        raise ValueError("V2 dataset audit must pass before freezing")
    check_hashes(audit["hashes"])
    manifest = {
        "created_at": utc_now(),
        "version": "perturbskill_v2",
        "code_hashes": v2_code_hashes(),
        "input_hashes": audit["hashes"],
        "probed_models": sorted(probe.keys()),
        "default_settings": Settings(
            model="glm-5.3",
            max_tokens=args.max_tokens,
            max_calls=args.max_calls,
            max_tool_calls=args.max_tool_calls,
            task_timeout=args.task_timeout,
            request_timeout=args.request_timeout,
        ).public(),
        "variants": list(VARIANTS),
    }
    write_json(args.out, manifest, exclusive=not args.overwrite)
    print(f"Frozen V2 manifest written to {args.out}")


def build_manifest(args: argparse.Namespace) -> dict[str, Any]:
    audit = read_json(AUDIT_PATH)
    probe = read_json(PROBE_PATH)
    if not audit.get("passed"):
        raise ValueError("V2 dataset audit must pass")
    check_hashes(audit["hashes"])
    if args.model not in probe:
        raise ValueError(f"Model {args.model} not found in successful probe {PROBE_PATH}")

    if args.split == "test":
        if not args.freeze:
            raise ValueError("test split requires --freeze manifest")
        frozen = read_json(args.freeze)
        check_hashes(frozen["code_hashes"])
        check_hashes(frozen["input_hashes"])
        if v2_code_hashes() != frozen["code_hashes"]:
            raise ValueError("V2 code file set differs from freeze manifest")
        base_settings = dict(frozen["default_settings"])
        base_settings["model"] = args.model
        settings = Settings(**base_settings).public()
        variants = list(frozen["variants"]) if args.variants == "all" else [v.strip() for v in args.variants.split(",")]
    else:
        settings = Settings(
            model=args.model,
            max_tokens=args.max_tokens,
            max_calls=args.max_calls,
            max_tool_calls=args.max_tool_calls,
            task_timeout=args.task_timeout,
            request_timeout=args.request_timeout,
        ).public()
        variants = list(VARIANTS) if args.variants == "all" else [v.strip() for v in args.variants.split(",")]

    for v in variants:
        if v not in VARIANTS:
            raise ValueError(f"unknown variant: {v}")

    questions = read_json(TASK_DIR / f"{args.split}_questions.json")
    rng = random.Random(20261222)
    schedule = []
    for q in questions:
        order = variants.copy()
        rng.shuffle(order)
        for v in order:
            schedule.append({"variant": v, "task_id": q["task_id"], "stem": safe_stem(v, q["task_id"])})

    # Conservative standard pricing upper bound for SpendGuard
    rates = (1.0, 4.0) if "flash" in args.model.lower() else (8.0, 28.0)
    return {
        "created_at": utc_now(),
        "split": args.split,
        "settings": settings,
        "variants": variants,
        "schedule": schedule,
        "seed": 20261222,
        "code_hashes": v2_code_hashes(),
        "input_hashes": audit["hashes"],
        "freeze_path": str(args.freeze) if args.freeze else None,
        "freeze_sha256": file_hash(args.freeze) if args.freeze else None,
        "cost_guard": {
            "ledger": str(args.spend_ledger),
            "limit_cny": args.budget_cny,
            "input_cny_per_million": rates[0],
            "output_cny_per_million": rates[1],
        },
        "is_test_fixture": False,
    }


async def run_execute(args: argparse.Namespace) -> None:
    run_dir: Path = args.run_dir
    if args.resume:
        manifest = read_json(run_dir / "config.json")
        check_hashes(manifest["code_hashes"])
        check_hashes(manifest["input_hashes"])
        if v2_code_hashes() != manifest["code_hashes"]:
            raise ValueError("V2 code changed during resume")
    else:
        manifest = build_manifest(args)
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "traces").mkdir()
        (run_dir / "predictions").mkdir()
        write_json(run_dir / "config.json", manifest, exclusive=True)

    cost = manifest["cost_guard"]
    spend = SpendGuard(
        Path(cost["ledger"]),
        cost["limit_cny"],
        (cost["input_cny_per_million"], cost["output_cny_per_million"]),
    )
    settings = Settings(**manifest["settings"])
    questions = {
        q["task_id"]: q["query"]
        for q in read_json(TASK_DIR / f"{manifest['split']}_questions.json")
    }

    sem = asyncio.Semaphore(max(1, args.concurrency))
    total = len(manifest["schedule"])
    done_counter = 0

    async def worker(idx: int, job: dict[str, Any]) -> None:
        nonlocal done_counter
        pred_path = run_dir / "predictions" / f"{job['stem']}.json"
        trace_path = run_dir / "traces" / f"{job['stem']}.jsonl"
        if pred_path.exists():
            done_counter += 1
            return
        async with sem:
            task = Task(job["variant"], settings, DEFAULT_DB, trace_path, spend)
            result = await task.run(questions[job["task_id"]], job["task_id"])
            write_json(pred_path, result, exclusive=True)
            done_counter += 1
            append_event(
                run_dir / "progress.jsonl",
                {
                    "done": done_counter,
                    "total": total,
                    "task_id": job["task_id"],
                    "variant": job["variant"],
                    "status": result["status"],
                    "repair_kind": result.get("final_repair_kind"),
                    "calls": result["llm_calls"],
                    "tools": result["tool_calls"],
                    "tokens": result["total_tokens"],
                    "guard_cny": round(spend.used(), 4),
                },
            )
            logging.info(
                "[%d/%d] %s | %s -> %s (calls=%d, tools=%d, rep=%s, tok=%d, %.1fs, guard=%.2f CNY)",
                done_counter,
                total,
                job["variant"],
                job["task_id"],
                result["status"],
                result["llm_calls"],
                result["tool_calls"],
                result.get("final_repair_kind"),
                result["total_tokens"],
                result["elapsed_seconds"],
                spend.used(),
            )
            await asyncio.sleep(0.5)

    await asyncio.gather(*(worker(i, job) for i, job in enumerate(manifest["schedule"], 1)))
    logging.info("Run finished: %s (%d/%d completed, guard=%.2f CNY)", run_dir, done_counter, total, spend.used())


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="PerturbSkill V2 Runner")
    sub = p.add_subparsers(dest="cmd", required=True)

    pf = sub.add_parser("freeze")
    pf.add_argument("--out", type=Path, default=Path("runs/v2_freeze.json"))
    pf.add_argument("--overwrite", action="store_true")
    pf.add_argument("--max-tokens", type=int, default=6144)
    pf.add_argument("--max-calls", type=int, default=12)
    pf.add_argument("--max-tool-calls", type=int, default=16)
    pf.add_argument("--task-timeout", type=float, default=300.0)
    pf.add_argument("--request-timeout", type=float, default=90.0)

    pr = sub.add_parser("run")
    pr.add_argument("--split", choices=["dev", "test"], required=True)
    pr.add_argument("--model", required=True)
    pr.add_argument("--run-dir", type=Path, required=True)
    pr.add_argument("--variants", default="all")
    pr.add_argument("--freeze", type=Path, default=None)
    pr.add_argument("--resume", action="store_true")
    pr.add_argument("--concurrency", type=int, default=1)
    pr.add_argument("--budget-cny", type=float, default=120.0)
    pr.add_argument("--spend-ledger", type=Path, default=Path("runs/v2_spend_ledger.jsonl"))
    pr.add_argument("--max-tokens", type=int, default=6144)
    pr.add_argument("--max-calls", type=int, default=12)
    pr.add_argument("--max-tool-calls", type=int, default=16)
    pr.add_argument("--task-timeout", type=float, default=300.0)
    pr.add_argument("--request-timeout", type=float, default=90.0)

    args = p.parse_args()
    if args.cmd == "freeze":
        cmd_freeze(args)
    else:
        asyncio.run(run_execute(args))


if __name__ == "__main__":
    main()
