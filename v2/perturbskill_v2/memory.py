"""Coverage-aware two-layer (DE + Dir) task-local evidence ledger."""
from __future__ import annotations

from typing import Any

ScopeKey = tuple[str, str, str]  # (cell_line, perturbation_target, response_gene)


def scope_key(obj: dict[str, Any]) -> ScopeKey:
    return (
        str(obj["cell_line"]).upper(),
        str(obj["perturbation_target"]),
        str(obj["response_gene"]),
    )


class TwoLayerEvidenceLedger:
    """Binds actual tool-returned DE and Dir facts by (cell, target, gene) and tracks coverage."""

    def __init__(self) -> None:
        self._de: dict[ScopeKey, dict[str, Any]] = {}
        self._dir: dict[ScopeKey, dict[str, Any]] = {}
        self.total_de_facts_returned = 0
        self.total_dir_facts_returned = 0
        self.redundant_de_facts = 0
        self.redundant_dir_facts = 0

    def record_de(self, facts: list[dict[str, Any]]) -> None:
        for f in facts:
            self.total_de_facts_returned += 1
            key = scope_key(f)
            if key in self._de:
                if self._de[key] != f:
                    raise ValueError(f"conflicting DE fact for {key}")
                self.redundant_de_facts += 1
            else:
                self._de[key] = dict(f)

    def record_dir(self, facts: list[dict[str, Any]]) -> None:
        for f in facts:
            self.total_dir_facts_returned += 1
            key = scope_key(f)
            if key in self._dir:
                if self._dir[key] != f:
                    raise ValueError(f"conflicting Dir fact for {key}")
                self.redundant_dir_facts += 1
            else:
                self._dir[key] = dict(f)

    def merged_entries(self) -> list[dict[str, Any]]:
        """Return deterministic merged two-layer records for every queried (cell, target, gene)."""
        keys = sorted(set(self._de.keys()) | set(self._dir.keys()))
        rows: list[dict[str, Any]] = []
        for key in keys:
            cell, target, gene = key
            de_f = self._de.get(key)
            dir_f = self._dir.get(key)
            de_checked = de_f is not None
            dir_checked = dir_f is not None
            de_status = de_f["de_status"] if de_f else None
            de_ev = de_f["de_evidence_id"] if de_f else None
            dir_val = dir_f["observed_direction"] if dir_f else None
            dir_ev = dir_f["dir_evidence_id"] if dir_f else None

            resolved_status: str | None = None
            if de_checked:
                if de_status == "NOT_MEASURED":
                    resolved_status = "NOT_MEASURED"
                elif de_status == "NOT_DE":
                    resolved_status = "NOT_DE"
                elif de_status == "DE" and dir_checked and dir_val in ("UP", "DOWN"):
                    resolved_status = f"DE_{dir_val}"

            rows.append({
                "cell_line": cell,
                "perturbation_target": target,
                "response_gene": gene,
                "de_checked": de_checked,
                "de_status": de_status,
                "de_evidence_id": de_ev,
                "dir_checked": dir_checked,
                "dir_direction": dir_val,
                "dir_evidence_id": dir_ev,
                "resolved_status": resolved_status,
            })
        return rows

    def coverage_report(self) -> dict[str, Any]:
        """Summarize covered scopes and any DE=1 items still missing Dir lookup."""
        entries = self.merged_entries()
        de_missing_dir = [
            {"cell_line": e["cell_line"], "perturbation_target": e["perturbation_target"], "response_gene": e["response_gene"]}
            for e in entries
            if e["de_status"] == "DE" and not e["dir_checked"]
        ]
        covered_scopes: dict[str, dict[str, list[str]]] = {}
        for e in entries:
            sk = f"{e['cell_line']}|{e['perturbation_target']}"
            bucket = covered_scopes.setdefault(sk, {"de_checked_genes": [], "dir_checked_genes": []})
            if e["de_checked"]:
                bucket["de_checked_genes"].append(e["response_gene"])
            if e["dir_checked"]:
                bucket["dir_checked_genes"].append(e["response_gene"])
        return {
            "covered_scopes_do_not_requery": covered_scopes,
            "de_records_needing_dir_lookup": de_missing_dir,
            "merged_two_layer_facts": entries,
            "stats": {
                "unique_de_facts": len(self._de),
                "unique_dir_facts": len(self._dir),
                "redundant_de_facts": self.redundant_de_facts,
                "redundant_dir_facts": self.redundant_dir_facts,
            },
        }
