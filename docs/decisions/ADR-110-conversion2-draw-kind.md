# ADR-110: MOVE_CONVERSION2_TYPE becomes a forced draw kind (Reg M-D)

Status: ACCEPTED (human approval, 2026-12-03: "Implement conversion 2").
Protected files changed: docs/design/contract/drawkey.md (contract-hashes.md updated).

## Context
Reg M-D (ADR-109) makes Conversion 2 legal (Porygon-Z). Its onHit draws `this.sample(possibleTypes)`
(data/moves.ts:2842 at PS dd7a835). The contract listed MOVE_CONVERSION2_TYPE under "no legal user", so it had no
DrawKey and the engine could not reproduce it.

## Decision
- MOVE_CONVERSION2_TYPE is a forced kind: outcome = index into the possible types (in `this.dex.types.names()`
  order: the types whose damageTaken[lastMoveUsed.type] is 2 or 3 and that the user lacks); actor = user, target =
  the move's target, subject = the move, hit 0, ord 0. Degenerate when n <= 1 (degenerate.json, unchanged).
- Its 8-bit DrawKind code is appended after RUNSWITCH_INSERT_TIE (tools/datagen/codegen.py), so every existing code
  and trace is unchanged.
- The inventory row (oracle/data/rng_callsites.json, annotations) becomes reachable; oracle/lib/instrument.js keys it
  like MOVE_SHELLSIDEARM_TIE; harness/forced.py treats it as a move kind.
- lastMoveUsed is PS's ActiveMove, whose type is mutated by ModifyType: the engine records it per mon
  (Mons.last_move_used_type) when the move's type is final.

## Consequences
Traces with Conversion 2 must be generated at or after this change. No other contract file changes.
