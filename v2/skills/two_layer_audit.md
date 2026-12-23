# Skill: Two-Layer Perturb-seq DE -> Dir Evidence Audit

## Trigger
Use for every task requiring observed PerturbQA status classification (`DE_UP`, `DE_DOWN`, `NOT_DE`, `NOT_MEASURED`) and exact CSV line provenance.

## Required Procedure
1. **DE Layer First**: For each required `(cell_line, perturbation_target)` scope and candidate gene list, ALWAYS call `lookup_de` FIRST.
   - `de_status == "NOT_MEASURED"` -> final status is `NOT_MEASURED`, `de_evidence_id = null`, `dir_evidence_id = null`. Do NOT call `lookup_direction` for these genes.
   - `de_status == "NOT_DE"` -> final status is `NOT_DE`, `de_evidence_id = <exact DE CSV line ID>`, `dir_evidence_id = null`. Do NOT call `lookup_direction` for these genes, and NEVER confuse `NOT_DE` with `NOT_MEASURED`.
   - `de_status == "DE"` -> collect these genes into the `de_positive` subset.
2. **Dir Layer Only for DE=1 Subset**: Only if `de_positive` is non-empty for that scope, call `lookup_direction` for `de_positive`.
   - `UP` -> `status = "DE_UP"`, attach BOTH exact `de_evidence_id` and `dir_evidence_id`.
   - `DOWN` -> `status = "DE_DOWN"`, attach BOTH exact `de_evidence_id` and `dir_evidence_id`.
3. **Strict Provenance Grounding**: Copy every `de_evidence_id` and `dir_evidence_id` verbatim from tool returns or the evidence ledger. Never abbreviate, infer, or swap line numbers across scopes or measurements.
4. **No Redundant Retrieval**: Before issuing any tool call, check the evidence ledger coverage. Never re-query any `(cell_line, perturbation_target, response_gene)` already checked for that measurement layer.
