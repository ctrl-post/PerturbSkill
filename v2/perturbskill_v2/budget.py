"""Persistent conservative API spend guard for V2 runs (separate ledger from V1)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .common import append_event


class BudgetError(RuntimeError):
    """Task-wide call, tool, token, spend, or deadline budget exhausted."""


class SpendGuard:
    """Reserve conservative per-attempt CNY cost before issuing HTTP requests."""

    def __init__(self, path: Path, limit: float | None, rates: tuple[float, float]) -> None:
        if (limit is not None and limit <= 0) or min(rates) <= 0:
            raise ValueError("positive cost limit and rates required")
        self.path = path
        self.limit = limit
        self.input_rate, self.output_rate = rates
        path.parent.mkdir(parents=True, exist_ok=True)

    def used(self) -> float:
        if not self.path.exists():
            return 0.0
        return sum(
            json.loads(line)["delta_cny"]
            for line in self.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )

    def reserve(self, payload: dict[str, Any], trace: Path) -> float:
        byte_size = len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
        input_bound = 2 * byte_size + 2048
        amount = (
            input_bound * self.input_rate + payload["max_tokens"] * self.output_rate
        ) / 1_000_000
        if self.limit is not None and self.used() + amount > self.limit:
            raise BudgetError("authorized V2 CNY spend guard reached")
        append_event(
            self.path,
            {
                "event": "reserve",
                "delta_cny": amount,
                "trace": str(trace),
                "input_token_bound": input_bound,
                "output_token_bound": payload["max_tokens"],
            },
        )
        return amount

    def settle(self, reservation: float, usage: Any, trace: Path) -> None:
        if not isinstance(usage, dict) or not all(
            isinstance(usage.get(k), int) and usage[k] >= 0
            for k in ("prompt_tokens", "completion_tokens")
        ):
            return
        amount = (
            usage["prompt_tokens"] * self.input_rate
            + usage["completion_tokens"] * self.output_rate
        ) / 1_000_000
        append_event(
            self.path,
            {
                "event": "settle",
                "delta_cny": amount - reservation,
                "estimated_cny": amount,
                "trace": str(trace),
            },
        )

    def release(self, reservation: float, trace: Path, reason: str) -> None:
        """Release reservation when a request failed before generating tokens (e.g. HTTP 429)."""
        if reservation <= 0:
            return
        append_event(
            self.path,
            {
                "event": "release",
                "delta_cny": -reservation,
                "reason": reason,
                "trace": str(trace),
            },
        )
