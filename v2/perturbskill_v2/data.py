"""Restricted read-only two-layer database primitives (DE and Dir) shared by all tool-enabled variants."""
from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

DEFAULT_DB = Path("outputs/perturbqa_real_audit_csv/perturbqa_audit.sqlite")
DATASET = "Genentech/PerturbQA"
MAX_GENES = 32

TOOL_LOOKUP_DE = {
    "type": "function",
    "function": {
        "name": "lookup_de",
        "description": (
            "Query observed PerturbQA differential expression (DE) records for one exact "
            "(cell_line, perturbation_target) and response_genes (1..32). K562/RPE1 only. "
            "Returns DE (label=1, significantly differentially expressed), NOT_DE (label=0, "
            "measured and not significantly DE), or NOT_MEASURED (absent from DE CSV), "
            "together with exact source CSV line IDs."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "cell_line": {"type": "string", "enum": ["K562", "RPE1"]},
                "perturbation_target": {"type": "string"},
                "response_genes": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": MAX_GENES,
                },
            },
            "required": ["cell_line", "perturbation_target", "response_genes"],
            "additionalProperties": False,
        },
    },
}

TOOL_LOOKUP_DIRECTION = {
    "type": "function",
    "function": {
        "name": "lookup_direction",
        "description": (
            "Query observed PerturbQA regulation direction (Dir) records for one exact "
            "(cell_line, perturbation_target) and response_genes (1..32). K562/RPE1 only. "
            "Only DE=1 records appear in Dir (0=DOWN, 1=UP). Absence from Dir returns "
            "NOT_AVAILABLE with null evidence_id; use lookup_de to distinguish NOT_DE "
            "from NOT_MEASURED."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "cell_line": {"type": "string", "enum": ["K562", "RPE1"]},
                "perturbation_target": {"type": "string"},
                "response_genes": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": MAX_GENES,
                },
            },
            "required": ["cell_line", "perturbation_target", "response_genes"],
            "additionalProperties": False,
        },
    },
}

TOOLS = [TOOL_LOOKUP_DE, TOOL_LOOKUP_DIRECTION]


def cell_name(value: Any) -> str:
    if not isinstance(value, str) or value.lower() not in ("k562", "rpe1"):
        raise ValueError("cell_line must be K562 or RPE1")
    return value.upper()


def symbol(value: Any) -> str:
    if not isinstance(value, str) or not value or len(value) > 80:
        raise ValueError("symbol must be a nonempty string of at most 80 characters")
    if value != value.strip() or any(ord(ch) < 32 for ch in value):
        raise ValueError("symbol contains whitespace padding or control characters")
    return value


def _validate_args(cell_line: str, perturbation_target: str, response_genes: list[str]) -> tuple[str, str, list[str]]:
    cell = cell_name(cell_line)
    target = symbol(perturbation_target)
    if not isinstance(response_genes, list) or not 1 <= len(response_genes) <= MAX_GENES:
        raise ValueError("response_genes must contain 1..32 symbols")
    genes = [symbol(g) for g in response_genes]
    if len(set(genes)) != len(genes):
        raise ValueError("response_genes contains duplicates")
    return cell, target, genes


def _query_records(db_path: Path, cell: str, measurement: str, target: str, genes: list[str]) -> dict[str, tuple[int, str]]:
    path = db_path.resolve(strict=True)
    uri = path.as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as con:
        con.execute("PRAGMA query_only=ON")
        placeholders = ",".join("?" for _ in genes)
        rows = con.execute(
            "SELECT gene, label, source FROM records "
            f"WHERE cell=? AND measurement=? AND pert=? AND gene IN ({placeholders})",
            (cell.lower(), measurement, target, *genes),
        ).fetchall()
    return {gene: (label, source) for gene, label, source in rows}


def lookup_de(
    db_path: Path, cell_line: str, perturbation_target: str, response_genes: list[str]
) -> list[dict[str, Any]]:
    cell, target, genes = _validate_args(cell_line, perturbation_target, response_genes)
    found = _query_records(db_path, cell, "de", target, genes)
    facts: list[dict[str, Any]] = []
    for gene in genes:
        rec = found.get(gene)
        if rec is not None and rec[0] not in (0, 1):
            raise ValueError("database contains invalid DE label")
        de_status = "NOT_MEASURED" if rec is None else ("DE" if rec[0] == 1 else "NOT_DE")
        facts.append({
            "dataset": DATASET,
            "measurement": "de",
            "cell_line": cell,
            "perturbation_target": target,
            "response_gene": gene,
            "de_status": de_status,
            "de_evidence_id": None if rec is None else rec[1],
        })
    return facts


def lookup_direction(
    db_path: Path, cell_line: str, perturbation_target: str, response_genes: list[str]
) -> list[dict[str, Any]]:
    cell, target, genes = _validate_args(cell_line, perturbation_target, response_genes)
    found = _query_records(db_path, cell, "dir", target, genes)
    facts: list[dict[str, Any]] = []
    for gene in genes:
        rec = found.get(gene)
        if rec is not None and rec[0] not in (0, 1):
            raise ValueError("database contains invalid direction label")
        direction = "NOT_AVAILABLE" if rec is None else ("UP" if rec[0] == 1 else "DOWN")
        facts.append({
            "dataset": DATASET,
            "measurement": "dir",
            "cell_line": cell,
            "perturbation_target": target,
            "response_gene": gene,
            "observed_direction": direction,
            "dir_evidence_id": None if rec is None else rec[1],
        })
    return facts
