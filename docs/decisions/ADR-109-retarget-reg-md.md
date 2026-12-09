# ADR-109: Retarget to VGC 2026 Reg M-D (PS re-pin before G-v0)

- **Status:** accepted (human approval, 2026-12-03: "Yes get started" after the re-pin proposal).
- **Supersedes, in part:** ADR-028 (target freeze until G-v0). The rest of ADR-028 stands: the format stays a
  parameter, a regulation switch is its own mini-milestone, and the previous engine stays available.

## Context
Reg M-C ended 2026-12-02. Pokémon Showdown added `[Gen 9 Champions] VGC 2026 Reg M-D` (Bo1, Open Team Sheets; Bo3
variant) with no banlist beyond Flat Rules, and changed the Champions mod itself: Champions v1.3.0 data (273d6e767),
the December 2026 balance changes (d5a4a8f1e), ability changes (a3f2e8ad3) and mechanic fixes (Flash Fire boost
permanent, Order Up after Tatsugiri faints, redirection to a commanding Tatsugiri, Last Resort disabling, Struggle
recoil at 0 damage, normalized forme learnsets). The project's goal is a pilot for the live regulation; training on
M-C after its end has little value, and G-v0 is not imminent.

## Decision
1. The conformance target becomes `gen9championsvgc2026regmd` at PS `dd7a835` (upstream master, 2026-12-03).
   Upstream is still landing Champions fixes; one follow-up re-pin within about a week is expected and needs only a
   note in docs/oracle-changelog.md, not a new ADR.
2. The M-C engine is preserved at tag `regmc-final` (commit 525f483, PS d601443, 3960/3960 replay-clean).
3. Procedure (01-decisions ADR-021): bump the submodule, `check-callsites`, regenerate data for the new format,
   diff the handler census, regenerate conformance corpora with the new PS and run the full suite; the coverage of
   real M-D teams drives the content backlog.
4. The oracle's format is configurable (`VGC_FORMAT`, default the current target) so both formats can be generated.

## Consequences
- Every conformance corpus generated with PS d601443 is stale for the new target and is regenerated.
- Content that changed in v1.3.0 / the balance patch can diverge until updated; the regenerated corpora find it.
- The pilot trains on M-D teams once real M-D sheets / usage exist (initially the legal pool and early replays).
