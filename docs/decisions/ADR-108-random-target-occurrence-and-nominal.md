# ADR-108: RANDOM_TARGET occurrence counter; the engine consumes RANDOM_TARGET_NOMINAL

Status: ACCEPTED (human approval, 2026-11-28, both options marked "Recommended" in the decision prompt).
Protected files changed: docs/design/contract/drawkey.md (contract-hashes.md updated).

## Context
1. Ghost-type Curse retargeting (Champions curse, data/mods/champions/moves.ts:165-196) makes two getRandomTarget
   draws in one step whose DrawKeys are identical (ord encodes only the phase: resolve 0 / getTarget 1 / other 2).
   The forced replay can serve only one value per key, so ~half of such battles mismatched (batch 8a verification).
2. A spread move chosen without a target gets a nominal random target in resolveAction (RANDOM_TARGET_NOMINAL,
   don't-care). It has no direct effect, but PS stores its location in lastMoveTargetLoc, which the projection
   compares and which locked / two-turn moves later read: 4 regression battles mismatched.

## Decision
1. RANDOM_TARGET (and NOMINAL) keys: ord = phase + 3 * occurrence, where occurrence numbers same-key draws within a
   step (oracle/lib/instrument.js). Single draws keep ord = phase, so existing traces are unchanged. The engine
   uses ord 2 + 3 for Curse's second draw (vgcjax/effects/batch8a.py).
2. RANDOM_TARGET_NOMINAL stays out of the comparison, but harness/forced.py puts PS's value in the forced table
   (packed as RANDOM_TARGET), and the engine draws it quietly (core/rng.py quiet=True: forced value if present,
   no log, no missing-key flag) in move_pipeline.get_random_target, so lastMoveTargetLoc matches PS.

## Consequences
Traces with duplicate same-key RANDOM_TARGET draws must be regenerated to carry the new ord. No other contract file
changes; dontcare.json still lists RANDOM_TARGET_NOMINAL (dropped from the comparison).
