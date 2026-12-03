# ADR-111: the harness forces RANDOM_TARGET_NOEFFECT values (still never compared)

Status: ACCEPTED for the harness (no protected file changed). The drawkey.md §6 row for RANDOM_TARGET_NOEFFECT
("execution redraws") is inaccurate for tracksTarget users; correcting its wording needs human approval (ADR-029).

## Context
A resolveAction draw for a randomNormal move (Outrage, Thrash) is classified RANDOM_TARGET_NOEFFECT and dropped,
on the grounds that getTarget redraws at execution. But getTarget first returns originalTarget when tracksTarget
holds, and Stalwart / Propeller Tail set it ([C] data/mods/champions/scripts.ts:48-55), so that resolve pick is the
move's target. Encore's changeAction re-resolve (Champions encore.onStart) draws the same kind. Two M-D replays
diverged: a Stalwart Outrage (the engine's quiet resolve draw had no forced value and took the first foe) and an
Encore -> Outrage (the engine logged a draw PS had classified as don't-care).

## Decision
As ADR-108 did for RANDOM_TARGET_NOMINAL: harness/forced.py puts NOEFFECT values in the forced table (packed as
RANDOM_TARGET); they stay out of the comparison (dontcare.json unchanged). The engine draws resolve-time randomNormal
picks quietly (step.resolve_loc already did; move_pipeline.get_random_target(resolve=True) for Encore).

## Consequences
No trace regeneration. Forced rows for getActionSpeed-frame NOEFFECT draws are unused by the engine.
