# Skill: Same-Cell Pairwise Co-Response Comparison

## Trigger
Use when comparing two perturbation targets `(target_a, target_b)` within the same cell line across a shared set of candidate response genes.

## Required Procedure
1. Ensure complete two-layer (`DE` then `Dir` for `DE=1`) coverage for BOTH `(cell_line, target_a)` and `(cell_line, target_b)` across all candidate genes using `two_layer_audit`.
2. Align observations gene-by-gene for `(target_a, target_b)` in the same `cell_line` and classify every candidate gene into exactly one of five mutually exclusive relations:
   - `NOT_COMPARABLE`: at least one of `(target_a, gene)` or `(target_b, gene)` has status `NOT_MEASURED`.
   - `CONCORDANT`: both are `DE_UP`, OR both are `DE_DOWN`.
   - `DISCORDANT`: one is `DE_UP` and the other is `DE_DOWN`.
   - `BOTH_NOT_DE`: both have status `NOT_DE` (both measured in DE CSV with label=0).
   - `SINGLE_SIDE_DE`: one is `DE_UP`/`DE_DOWN` and the other is `NOT_DE`.
3. Double-check boundary cases:
   - `(DE_UP, NOT_MEASURED)` is `NOT_COMPARABLE`, NOT `SINGLE_SIDE_DE`.
   - `(NOT_DE, NOT_MEASURED)` is `NOT_COMPARABLE`, NOT `BOTH_NOT_DE`.
4. Emit every requested observation for both targets and every gene comparison with exact `target_a`, `target_b`, `cell_line`, and `gene` symbols.
