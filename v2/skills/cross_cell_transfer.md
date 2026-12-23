# Skill: Conditional Cross-Cell Transfer Audit (Stage 1 -> Stage 2)

## Trigger
Use when a query asks for a two-stage cross-cell audit: evaluate two targets in a source cell line (Stage 1, e.g., K562) and conditionally audit ONLY the triggered co-DE subset in a target cell line (Stage 2, e.g., RPE1).

## Required Procedure
1. **Stage 1 (Source Cell Line, all candidate genes)**:
   - Execute `two_layer_audit` and `pairwise_co_response` for `(source_cell, target_a)` and `(source_cell, target_b)` across ALL candidate genes.
   - Determine each candidate gene's Stage-1 pairwise relation (`CONCORDANT`, `DISCORDANT`, `SINGLE_SIDE_DE`, `BOTH_NOT_DE`, `NOT_COMPARABLE`).
2. **Exact Conditional Trigger Filter**:
   - Extract `triggered_genes` = strictly the genes whose Stage-1 relation is `CONCORDANT` or `DISCORDANT` (i.e., both targets are significantly DE in the source cell line).
   - Exclude all `SINGLE_SIDE_DE`, `BOTH_NOT_DE`, and `NOT_COMPARABLE` genes from Stage 2.
3. **Stage 2 (Target Cell Line, triggered_genes ONLY)**:
   - Run `two_layer_audit` (`lookup_de`, then `lookup_direction` for `DE=1` only) for `(target_cell, target_a)` and `(target_cell, target_b)` strictly for `triggered_genes`.
   - Compute each triggered gene's `target_relation` in `target_cell` using the five pairwise rules, then assign `transfer_status`:
     - `UNMEASURED_IN_TARGET_CELL`: `target_relation == "NOT_COMPARABLE"`.
     - `LOSS_OF_CO_DE`: `target_relation` is `SINGLE_SIDE_DE` or `BOTH_NOT_DE`.
     - `CONSERVED`: `target_relation` equals `source_relation` (both `CONCORDANT` or both `DISCORDANT`).
     - `REVERSED_RELATION`: `target_relation` is co-DE (`CONCORDANT`/`DISCORDANT`) but opposite to `source_relation`.
4. **Strict Output Scope**:
   - `observations`: all Stage-1 source-cell observations + ONLY `triggered_genes` observations in `target_cell` (zero non-triggered target-cell observations!).
   - `comparisons`: all Stage-1 candidate gene comparisons in `source_cell`.
   - `cross_cell_comparisons`: ONLY `triggered_genes` entries (one per triggered gene).
