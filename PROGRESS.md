# PROGRESS
## Current status (2026-11-29)
- Engine: Reg M-C ladder coverage 99.9% (refreshed Smogon chaos + replay sheets). Verification: regress 32,738 battles
  99.93%; batches 8/9 + ADR corpora (traces/wx/r6, per-file 60) 3948/3960, then the 12 failures fixed (Encore
  changeAction satellites, substitute hp halves, Soundproof AllyTryHitSide, King's Rock vs Future Sight, Rest after
  Lum, Gravity DisableMove on fainted actives, Counter satellite draw order) -> the 9 affected corpora 540/540 clean
  (r7i box, merged integrate code incl. the agent stack).
- Agent stack (vgcjax/agent, train/): Bo1 set priors (data/priors/set_priors_bo1.npz, tools/belief/build_priors.py);
  belief filter (belief.py) with exact engine likelihoods; belief_step event glue (tracker.py); closed team sheet
  observations (EngineConfig.closed_sheets, battle/revealed.py); fastcalc (exact, 9.5x / ~170x faster belief
  updates, slow fallback for HP / speed-dependent effects); tools.py (DamageCalc, SpeedSieve, StatPrior: 10/10 exact).
- Pilot: train/pilot_ppo.py (flax + optax PPO self-play, 6.07M-param entity transformer, hall-of-fame league, team
  mix, eval vs random / heuristic, checkpoints + resume). Mock env 300 updates: 1.00 vs random, 0.75 vs heuristic;
  real env shape-checked (train/check_real_shapes.py). Not yet run on the real engine (needs a GPU box).
- Next: new regulation (datagen + coverage refresh); first real-engine pilot run on GPU; wire belief features +
  closed_sheets into the pilot; open issues: Lightning Rod / weather speed ties after Transform / Imposter, Berserk
  after Skill Swap, Perish Song target, impl_random legal mask, unify 8b attacked_by / 9a dmg_by trackers.

## Status 2026-12-01 (engine-slim merged)
- Engine compile size: GPU program 3.19M -> 0.69M traced ops (lean state / event helpers, single Update loop per
  post_action, move secondaries / per-active / tie loops as fori_loops, handlers traced only at their category's
  sites). GPU compile of the engine step: 10.2 min / 13.5 GB (was 20.6 min / 22.8 GB at 1.26M ops). Full replay
  (traces/wx/r6, per-file 60): 3960/3960 clean after every batch, incl. PublicEvents ring 32 -> 64.
  Tools: scripts/perf/op_tree.py, op_sites.py, op_lines.py, op_total.py. Next: unify the start / micro / residual
  phases (post_action x3, Update x6, end_turn x2, resolve_faints x4, switch_in_vec x5) toward ~200k ops.
- Pilot (train/): Bo1 closed sheets + belief input, Muon, target-KL epochs, truncation bootstrap, battle-long league
  opponents (HoF 64), Elo eval (elo.csv / elo.png), traced-hp sweep (train/sweep.py), NaN guards. Real-engine GPU
  smoke (L40S, 256 envs): compile 25 min / 21 GB host, 19.5 GB GPU; 150 updates healthy (EV 0.7, entropy 4 -> 2,
  Elo 263 -> 294 with heuristic at ~260, 0 engine errors, 0 non-finite), ~400 env-steps/s.
  Open: the evaluate() compile is separate (27 min) and the process peaked at 28.8 GB host RAM during an eval on the
  30 GB box (killed to protect a shared job): run evals in a separate process or shrink eval shapes before a long
  run; belief/overflow ~0.47 (the per-decision update budget, sticky per battle); throughput needs larger batches.

## Status 2026-12-03 (Reg M-D port, branch reg-md; ADR-109)
- Target: PS dd7a835, format gen9championsvgc2026regmd (M-C preserved at tag regmc-final). Call sites re-anchored
  (51 remapped, 3 new Champions getRandomTarget sites), data regenerated (NS 430, NM 522, NA 230, NI 179, NC 107).
- New content: Choice Band / Specs, Assault Vest, Flame / Toxic Orb, Weakness Policy, Adrenaline Orb, Mirror Herb;
  Storm Drain, Download, Special Order, Water Compaction, Toxic Boost, Transistor, Dragon's Maw, Commander (+ Order
  Up, commanding / commanded), Costar, Color Change, Slow Start, Battle Bond, Opportunist; Crush Grip, Dragon Energy,
  Magma Storm, Thunder Cage, Conversion. Changed mechanics: Flash Fire (no onEnd), Stalwart bypasssub, Struggle recoil
  rule, runTrappingImmunity (Ghost via hasType; fainted actives trapped by Fairy Lock).
- All Reg M-D catalogue additions implemented (incl. Conversion 2 via ADR-110's MOVE_CONVERSION2_TYPE draw kind, and
  Doodle). M-D usage stats not published yet (Smogon 2026-11 has M-C only).
- Verification (r7i, traces/mdall2 = M-D corpora + all md_specs, per-file 25): 6244/6250; the 6 fixed (roost typeWas
  projection, Heal Block on heal-move targets, Encore re-resolve of Curse / randomNormal, ADR-111 NOEFFECT forcing for
  Stalwart) -> those 6 corpora 360/360 clean. Oracle fix: context.js wrapped prototype methods, dropping the Champions
  getTarget / getRandomTarget overrides (Commander redirection).
- Engine ops 693k (slim) -> 892k with the M-D content (Mirror Herb / Opportunist via a pending foe-boost buffer).

## Milestone / task
M0 — Foundations (O, E) — done except M0.6 launchd agents and M0.7 pool-B sampler (infrastructure; not blocking)
- M0.1 repo layout — done (research/dex/raw *copied*, not moved, to data/raw/ so research/ stays reproducible)
- M0.2 PS submodule @ d601443, `make oracle` — done
- M0.3 POC oracle port — done (POC scripts 01–05, 08 reproduce research verdicts byte-for-byte except timings; check-callsites passes)
- M0.4 `oracle gen` + DrawKey + tie records + serve RPC — core done: byte-identical shards for 1 vs 12 workers; 4k battles
  (chaos + randdoubles, both classifiers) with 0 unmapped draws, 0 classifier disagreements, 0 forced-key collisions;
  RPC round trips (run/snapshot/from_snapshot/validate_team) tested at every decision point. Pending: `--legal`, `--stage`
  (needs M0.5), coverage counters (M3.8).
- M0.5 datagen — done: export_dex.js (lossless export, Champions PP asserted vs PS for every move, resolvePriority
  order metadata incl. order-only residual callbacks), legal_pool.js, census.js, dex_stages.py, catalogue stage column
  regenerated. Self-checks at d601443 reproduce exactly: v0 377/110/142 + 220 CUSTOM, v1 454/172/160 + 376,
  v2 510/215/166 + 483, core 197 moves / 6 abilities / 20 species. 17 datagen tests (self-tests 2 and 4).
- M0.6 Python env / Makefile — partial (pins + Makefile + lint + merge.sh; launchd agents todo)
- M0.7 team banks — partial: frozen real-sheet corpus done (3,211 sheets, all TeamValidator-valid, sha256 abacca4c…); pool-B sampler + validator bridge todo
- M0.8 test-support RPCs — done except `resolve_priority` (may slip to M3.1 per plan): fixedpoint, stats, sort_actions,
  legal (+ `gen --legal on|off|<fraction>`; parity with request-derived sets on 732 side-decisions), replay forced by
  DrawKey + tie records (600/600 battles reproduce under a different PS seed), minimal craft, damage (equal to the 4
  verified research examples), trace_events. `bench/oracle_legal_cost.js`: 12.4 ms per decision.


M1 — Core math and data (E) — done
- M1.1 codegen → vgcjax/data/{ids.py, tables.npz}: stage-independent ID spaces (NS 383, NM 512, NA 217, NI 167, NC 104,
  NEFFECT 1009 < 4096), per-stage `supported_*` masks, DATA_VERSION embedded and checked; deterministic; self-test 1
  (1,000 random legal sets: stats, maxpp, types, weight) passes
- M1.2 fixedpoint: 10^6 cases equal PS (domain value·m4096 < 2^31, documented)
- M1.3 stats: 1,000 random sets incl. stages, paralysis, Trick Room action speed equal PS
- M1.4 typechart: every attacking type × pool typing, plus the 10 immunity pseudo-keys, equal PS
- M1.5 damage core: 120k random core-subset cases + 3 verified research examples × 16 rolls equal PS
- M1.6 rng: contract §2 hash (checked vs a Python reference), χ² on distributions incl. 10^7 draws, vmap determinism,
  forced/draw-log/degenerate semantics, tie records (perm rank/unrank, SELECT winner)
- T0 25 s, T1 46 s (local); pre-commit hook installed

M2 — Harness core + core state machine (O, E) — done; **G-core run complete, pending human decision (ADR-102)**
- G-core run `gcore-2026-10-21-a` (50,000 fresh-seed core battles, random policy, --legal on 100%):
  CBR 100%, TMR 100%, MPR 100%, DPR 100%, error rate 0 — gate report:
  reports/conformance/gcore-2026-10-21-a/gate_report.md. Verdict FAIL only on coverage: RANDOM_TARGET 0 and
  SPEED_TIE_FIELD_EVENT 0 (structurally near-impossible / impossible in core). ADR-102 proposes counting RANDOM_TARGET
  from crafted Struggle scenarios (400/400 clean, 360 hits) and waiving FIELD_EVENT for G-core only.
- M2.7 from_ps_snapshot done (10k snapshots project equal; continued replays clean)
- M2.8 done: contract files (harness/contract/*, gates.yaml, waivers.json), gates.py (contract sha256 check),
  streaming corpus reader, coverage counts, parallel replay (~85 battles/s on 12 workers); on-device batched diff
  deferred to M9 (host replay is fast enough for now)
- done: M2.1 state/init/preview, M2.2 queue (re-key, SPEED_TIE_SELECT), M2.3 blocks A/B/C + tail + faint/win + end_turn,
  M2.4 switching (batched runSwitch, SPEED_TIE_SWITCHIN, dragIn), M2.5 core move pipeline (targeting incl. Dragon Darts,
  accuracy/OHKO/multiaccuracy, crit/roll, multihit, spread, drain/recoil/heal, boosts, secondaries, pivots, drags,
  Memento, Struggle), M2.6 masks, M2.9 core teams (oracle/lib/stageteams.js), M2.10 canary (tests/harness/test_canary.py)
- (superseded) M2.0/M2.8 harness — host-side single-battle replay (harness/replay_one.py) + parallel CLI
  (`python -m harness.cli replay <dir>`); still todo: on-device batched diff, triage/report/gates.py, protected
  harness/contract/* files and harness/gates.yaml (human must create docs/decisions/contract-hashes.md)
- todo: M2.7 from_ps_snapshot
- compile time of `step` (core, CPU): ~10 s after converting heavy unrolled loops to fori

M5 — Env API (R) — in progress (infrastructure lane)
- done: actions/canonical preview, to_ps_choice round trip, observations (leak + symmetry tests), api.step/StepOut,
  TeamBank + pair sampling (data/teams/bank_core.npz, 2000 validated core teams), AutoResetEnv + EpisodeStats
- CPU throughput (core, unoptimised): ~3,000 env-steps/s at batch 256-1024 (bench/throughput.py)
- todo: PublicEvents (obs.events is zeros), observe_privileged/hidden_targets, M5.5 PPO smoke trainer, M5.6 export

Comparison-quality work (2026-10-22)
- extended non-gating projection: found + fixed 2 hidden engine bugs; ADR-103 for promotion + SELECT-tie gap
- heuristic policy (M3.8b); 2000 heuristic core battles clean
- don't-care re-validation (07 §4.3): all kinds 0 state impact in 4000 battles except QUEUE_INSERT_TIE (1/424),
  evidence appended to ADR-101
- M3.9 shrinker (harness/shrink.py; oracle RPCs edit_snapshot, shrink_candidates, replay project_after): greedy
  PS+engine reduction, kept iff the signature persists; canary fixtures shrink 32 -> 3-4 moves, empty bench, full HP,
  ~1.5 s each. Fixtures carry `entities` (triage hint); STATE signatures erase mon indices. Condition removal waits
  for v0 conditions. `harness.cli replay --fixtures N` auto-emits shrunk fixtures per signature.
- 07 §11 two-sample distribution test (harness/distribution.py, tests/distribution, slow/T3): engine natural RNG vs
  PS on 12 fresh core states x 4000 runs: 26 per-mon HP tests, Bonferroni min p 0.46; the crit canary is rejected
  (17/26 tests, p ~ 0). Chain checks (Protect, sleep, freeze, confusion) wait for v0 content.
- PublicEvents (03 §4.7) in the engine (vgcjax/battle/events.py) + obs.events; checked against PS's protocol
  (oracle/lib/protocol.js reduction, `gen --events`): 3,000/3,000 core battles identical except 1 ADR-103 switch-order
  tie. Found on the way: PS boost message order = data key order (export now records boost_key_order);
  Struggle's -activate; [still] blanks the move-line target. EngineConfig.events=False compiles them out.
- bench/hlo_kernels.py (09 §1.1a): **119,789 kernel-like ops per env step without events, 138,172 with** (budget
  10,000, enforced at G-v0). Pre-existing: loop nesting (NB 8 x hit loop 10 x target fori 3 x secondaries 6);
  09 J5 asks for vmap over the target axis. Options in ADR-104 (needs a decision).

M3 status (2026-11-28) — coverage complete (unverified for batches 8-9)
- Batches 8a/b/c and 9a/b/c merged (~65 entities incl. Gravity, Iron Ball, Fling, Future Sight, Curse, Instruct, Mummy,
  Wandering Spirit, Symbiosis, Palafin). Coverage (impl stage): frozen Oct corpus 3210/3211; fresh bo3 replay sheets
  (2,561 unique teams, 2026-11-26/27) 99.9%; Smogon 2026-10 chaos 100% species usage. Engine 2.27M traced ops.
- Full regress replay (35,818 battles, r7i) running on pre-batch-8 code: ~99.93% clean; failures fixed as found
  (Roost/Soak, Flower Veil order, Disguise+Transform, Eject Button order, timesAttacked on subs, Poison Touch order,
  Steel Roller sub). Batch 8 (traces/wx/b8) and 9 (traces/wx/b9) corpora generated on the box, replay next.
- Fresh-data coverage method: memory note / scripts in /tmp (chaos_cov, replay_cov, replay_greedy); raw data in
  data/raw/smogon-chaos/2026-10 and data/raw/ps-replays/2026-11.

M3 status (2026-11-26) — Reg M-C ladder push
- Impl-stage coverage of the frozen real-sheet ladder corpus (3,211 teams): 95.4% before batch 7; batch 7 (a/b/c,
  ~40 entities: megas Meganium/Golurk/Heracross/Eelektross/Skarmory, Leek, Light Ball, Metronome, Zoom Lens, Magic
  Guard, Heatproof, Fur Coat, Rivalry, Stalwart, Pickpocket, Gluttony, Shed Skin, Quick Draw/Claw, Big Root, Red Card,
  Outrage, Octolock, Last Resort, Synthesis/Moonlight, Mirror Coat/Counter, Endure, Electrify, Wish, Supercell Slam,
  Shed Tail, Simple Beam/Simple, Entrainment, Focus Punch) brings the greedy list to ~98.8% (unverified).
- Batch 1-6 verification (46 targeted corpora, 5,996 battles, r7i box, scripts/corpora/replay_merged.py): 87.3% fully
  clean before fixes -> 99.75% after the first fix round (run2); remaining fixed since except the open items below.
- Run4 (22:13 UTC): batch-7 corpora + regress suite sample (15 battles x 317 corpora): 98.67% overall; regress sample
  6 failing battles of ~4,700 (a_cloudnine types, a_limber Meteor Beam 2nd turn, a_vitalspirit Icy Wind on subs [fixed],
  i_sitrus_uturn Solar Blade 2nd turn, n_steelroller item swap, tr_trace hp). Regress corpora were regenerated today
  (new impl pool), so some may be new content rather than regressions.
- Run5 (after Focus Punch charge RANDOM_TARGET / Eelevate / null-target secondary fixes): batch 7, 30 battles x 37
  corpora: 99.64% (1106/1110). Left: Counter pp (move_counter #439), Mega Sol hp (meganiumite #1003), weather speed
  tie (sirfetchd #1050), Skarmorite crit/damage draws (#1109).
- Engine traced program 4.52M -> 1.96M ops (Illusion alias batched out of emit; berries.update fori_loop); now 2.07M
  with batch 7. One replay worker compiles at ~44 GB on CPU; the Mac (36 GB) cannot replay; the r7i box (247 GB) runs
  4 workers at ~0.5 battles/s. harness/replay_one.py VGC_COMPILE_LOCK + malloc_trim under test to raise worker count.
- Open: lastMoveTargetLoc after a nominal (don't-care) random target (4 battles; needs a contract decision: let the
  engine consume RANDOM_TARGET_NOMINAL or exclude the field); Lightning Rod redirect speed tie after Transform;
  secondary roll on substitute-nulled spread targets (Rock Slide, 1 battle); twoturnmove ally target after Ally
  Switch; Roar FORCED_SWITCH_PICK (1 battle); weather residual speed tie after Imposter (1 battle).
- Batch 8c (effects/batch8c.py): Zero to Hero (+ Palafin; Mons.hero_msg = heroMessageDisplayed), Ice Body, Surge
  Surfer (+ Raichu-Alola), Marvel Scale; Alcremie-Salted-Cream (+ Florges / Furfrou cosmetic formes) now exported
  (export_dex: alias-only cosmetic formes) and in the id space (codegen), Salted Cream in impl (impl_stage EXTRA
  species). op_count 2,102,749 -> 2,111,217. Corpora: scripts/corpora/batch8c_specs.txt (not replayed yet).

M3 content (2026-10-23)
- Conditions framework (vgcjax/effects/conditions.py: storage, add/remove/restart, singleEvent, field schema +
  presence bits for the projection, effectOrder), fieldEvent walk for Residual and SwitchIn
  (effects/fieldevent.py: getKey duration, speedOrder-adjusted SwitchIn speeds, effectOrder, FIELD_EVENT tie
  records), BeforeMove / ModifyMove / DamagingHit / AfterMoveSecondary event sites, residual moved out of the
  micro-steps (once per step call), battle.speedOrder state.
- Statuses (Champions): brn/par/psn/tox/slp/frz incl. par 1/8, sleep [2,3,3], freeze cap 3, thaw paths, toxic
  switch-in reset, Corrosion, Early Bird; move status + secondary status. Found: exported ignoreImmunity is already
  resolved (Thunder Wave false), clampIntRange floors (toxic), checkFainted keeps the status state.
- `impl` stage (tools/datagen/impl_stage.py): core + 36 status moves. 2,500 impl battles 100% (CBR/TMR/MPR,
  events). docs/catalogue.csv: 260 v0 entities impl (tools/catalogue_mark.py).
- Flinch + confusion (22 more moves; oracle fix CONFUSION_SELFHIT_DAMAGE_ROLL subject), 1,000 impl battles 100%.
- Protect family: Protect, Detect, stall counter, Wide Guard, Feint (breaksProtect), Fake Out ([C] DisableMove),
  Try / PrepareHit preamble, multi-target TryHit (left-to-right), BreakProtect, side-move path (tryMoveHit),
  move onHit / onHitSide, addSideCondition. Targeted corpora (oracle `--teams stagereq:impl:<req>`): 400 battles
  each Protect+Fake Out / Wide Guard+Feint / Detect: 100%. Quick Guard implemented but unverified (no learner in
  the 20-species impl pool).
- Speed control + screens: Tailwind (ModifySpe chain), Trick Room (addPseudoWeather, restart toggle), Reflect /
  Light Screen (ModifyDamage chain), side/field start-end events; contract MUL tie records reproduced via exact
  mulhook_ord counting (every PS MUL runEvent: getStat('spe') sites, damage calc, accuracy) + rekey at the end of a
  completed runAction (PS skips it after early returns). Targeted corpora 100%.
- Weather (effects/weather.py): Sun / Rain / Sand / Snow from moves (setWeather, rocks, FieldStart/Residual/End,
  eachEvent('Weather') with SPEED_TIE_WEATHER_EACH records, sandstorm chip + typed immunity, WeatherModifyDamage,
  sand SpD / snow Def x1.5, frz immunity in Sun, Cloud Nine suppression), ActiveMove type / basePower / accuracy
  after ModifyType / ModifyMove (Exec.mtype / bp / acc: Weather Ball, Thunder, Hurricane, Blizzard). Targeted
  corpora (200 each: Sun+Weather Ball, Rain+Thunder, Sand, Snow+Blizzard) 100% incl. events.
- Terrain (effects/terrain.py): Electric / Grassy / Psychic / Misty from moves (setTerrain, Terrain Extender,
  BasePower x5325/4096 and halvings, Grassy heal residual, SetStatus / TryAddVolatile blocks, Psychic Terrain
  TryHit), full isGrounded. fieldEvent fix: customHolder rows (field / side effects listed per active mon) are
  callback-only and never tick durations (PS :507-508). Electric / Grassy corpora 100%; Psychic / Misty
  Terrain, Hurricane and Quick Guard have no learner in the 20-species impl pool (implemented, unverified) —
  widening the pool needs abilities (next).
- codegen: an ability / item without onSwitchIn gets its onStart as the SwitchIn handler (PS getCallback).
- Abilities batch 1 (effects/abilities.py): Drought / Drizzle / Sand Stream / Snow Warning, Electric / Grassy /
  Psychic / Misty Surge, Cloud Nine (abilityState.ending), Intimidate, Pressure (DeductPP), Unnerve, Frisk;
  abilityState projection (declared fields), ability End at live switch-out and at faint, '-ability' / '-item'
  events. impl species = core + every v0 species with an implemented ability (90). 300 random impl battles and
  targeted corpora (each ability, Psychic / Misty Terrain, Hurricane, Quick Guard) 100%.
- MUL-hook framework (effects/modifiers.py): BasePower / ModifyAtk / SpA / Def / SpD / STAB / Damage / Accuracy
  as pure registered mods over a static candidate list (findEventHandlers prefixes, sides, field), comparePriority
  sort, SPEED_TIE_HANDLER_MUL records + drawn fold order, chain vs replace handlers, final modify. Screens, terrain
  BasePower and sand/snow defence migrated onto it. Found: getDamage's attack event is always ModifyAtk/SpA by
  category on the user (Body Press / Foul Play only change the stat read, PS :1757-1762).
- Abilities batch 2 (effects/ability_mods.py, 26): Technician, Tough Claws, Iron Fist, Sharpness, Mega Launcher,
  Strong Jaw, Reckless, Punk Rock, Sand Force, Huge / Pure Power, Hustle, Guts (+ no burn halving), Blaze /
  Torrent / Overgrow / Swarm, Thick Fat, Solar Power, Multiscale, Filter, Solid Rock, Friend Guard, Sniper,
  Adaptability, Compound Eyes. impl pool 203 species. 300 random + 26 targeted + regression corpora 100%.
- Abilities batch 3 (effects/ability_blocks.py, 21, undispatched masked passes): TryBoost (Clear Body, White Smoke,
  Hyper Cutter, Keen Eye (+ignoreEvasion), Big Pecks, Flower Veil, Intimidate blockers Inner Focus / Own Tempo /
  Oblivious / Scrappy, Guard Dog's inverted boost + DragOut), SetStatus (Limber, Insomnia, Vital Spirit, Immunity,
  Water Veil, Water Bubble, Purifying Salt, Leaf Guard, Sweet / Flower Veil; speed-ordered with each other, before
  the terrains), TryAddVolatile (Inner Focus, Own Tempo), Immunity (Magma Armor), Own Tempo's Hit message, Scrappy
  ignoreImmunity. impl pool 254 species. Water Veil unverified (no placeable species).
- Abilities batch 4 (effects/ability_reactions.py, 29, undispatched): TryHit immunities (Volt / Water Absorb, Earth
  Eater, Sap Sipper, Motor Drive, Flash Fire (+volatile, mods, accuracy = true), Soundproof, Bulletproof,
  Telepathy, Good as Gold), DamagingHit (Rough Skin first; Static, Flame Body, Poison Point, Effect Spore, Spicy
  Spray, Stamina, Weak Armor, Gooey, Justified, Rattled, the attacker's Poison Touch; ABILITY_ONHIT_PROC draws),
  AfterEachBoost (Defiant, Competitive), AfterBoost (Rattled), Speed Boost, [C] Regenerator / Natural Cure
  (SwitchOut), Anger Point (-setboost), Steadfast. impl pool 294 species. Spicy Spray / Water Veil unverified
  (no placeable species). Found: has_volatile was not vectorised over refs (latent); field handlers run before an
  ability holder whose cached speed is <= 0 (Trick Room negative speeds); Protect's '-activate' vs Dragon Darts
  depends on getSmartTargets.
- Items batch 1 (effects/items.py): the 18 type-boost items (one table-driven family, modifiers.mod_family,
  ADR-106), Life Orb (ModifyDamage + AfterMoveSecondarySelf recoil), Expert Belt, Leftovers, Rocky Helmet,
  Focus Sash (Damage event + useItem, '-enditem' before '-damage'), weather rocks / Light Clay / Terrain Extender.
  useItem resets itemState.effectOrder; Struggle is '???' for the modifier events. 300 random + 10 targeted +
  76 regression corpora 100% (except the ADR-105 cases).
- Berries (effects/berries.py): Sitrus Berry via eachEvent('Update') at PS's call sites (runAction tail, each hit,
  after the hit loop, runPursuitActivation, after eachEvent('Weather')), the 17 resist berries (one family; eatItem
  '[eat]' + '[weaken]' inside ModifyDamage), foe Unnerve blocks eating. Found: a user put to sleep mid-move stops a
  multi-hit move ([C] scripts.ts:462); switch-flag clears must persist across sides.
- Mega Evolution (effects/mega.py, M3.6): megaEvo action -> formeChange (setSpecies, baseSpecies, updateMaxHp,
  'detailschange' / '-mega'), setAbility (End old, Start new: Drought / Intimidate etc. fire), one per side.
  impl gets the 37 Mega Stones whose Mega's ability is implemented; corpora use --policy random-weighted
  (megaProb 0.6). 37 per-stone corpora + 200 random 100%.
- Support-move batch (effects/disables.py): Taunt (DisableMove / BeforeMove, Oblivious immunity), choicelock +
  Choice Scarf (ModifySpe x1.5 in spe_chain), Follow Me / Rage Powder (RedirectTarget in getMoveTargets: clears
  smartTarget, retargets the move line), Helping Hand (x1.5 / x2.25 BasePower), Parting Shot (selfSwitch cancelled
  if nothing lowered). The move's own onTryHit now runs per hit ([C] spreadMoveHit). Targeted + regression 100%.
- Formula-callback moves (effects/move_callbacks.py, 23): basePowerCallback (weight, Eruption / Water Spout, Stomping
  Tantrum / Temper Flare, Last Respects, Rage Fist, Acrobatics, Power Trip / Stored Power, Rising Voltage),
  damageCallback (Super Fang), Grassy Glide priority, Sucker Punch onTry, Psychic Fangs / Brick Break screen break,
  Terrain Pulse, Toxic's Poison-type accuracy, Quick Guard / Iron Head. Targeted corpora 100%.
- Move batch B1 (effects/moves_b1.py): Spiky Shield / Baneful Bunker / King's Shield (King's unverified: no
  learner), Aurora Veil, Knock Off (move-effect BasePower row; Mega Stones can't be taken), Throat Chop, Dire Claw /
  Tri Attack (SECONDARY_STATUS_PICK), Alluring Voice, Freeze-Dry, Haze (HitField dispatch). Found: a cached jnp table
  created inside a trace leaked a tracer (ability_blocks, latent); secondary onHit statuses carry no '[from] move'.
- Locked moves B2a (effects/locked.py): mustrecharge (Hyper Beam, Giga Impact, Meteor Assault, Blast Burn, Frenzy
  Plant, Hydro Cannon, Rock Wrecker; self.volatileStatus now applied in selfDrops) and twoturnmove (Electro Shot,
  Solar Beam / Blade, Meteor Beam, Sky Attack: onTryMove, '-prepare', weather skip, MoveAborted). Locked request:
  one option, trapped, no Mega; forced choice at the locked target; no PP / Pressure. New events PREPARE,
  MUSTRECHARGE. Found: after a skipped charge turn's addMove('-anim'), later attrLastMove ([notarget] / [miss])
  lands on the -anim line, not the MOVE record. Phantom Force deferred: its move volatile has a duration, so the
  charge turn's residual has a 2-handler tie on one holder that a projection-only volatile can't reproduce.
- Move batch B2b (effects/moves_b2.py, move_callbacks.py): Expanding Force (ModifyMove target change to
  allAdjacentFoes threaded through getMoveTargets / Wide Guard / redirection; x1.5), Perish Song (HitField,
  per-mon TryHit, '-start perishN', FIELDACTIVATE), Yawn (TryAddVolatile ability blocks speed-ordered against the
  terrains; End -> trySetStatus slp), Clangorous Soul. Found: PS's residual loop does not resolveFaints after a
  duration-end End (perish0 lines all print before the faints); a static removeVolatile now dispatches only its
  own End handler. Targeted 100%; regression 34/34.
- Roost (types rewritten at Start / restored at End; Flying-only -> Normal) and Encore (Champions onStart:
  queue.changeAction — cancel + re-resolve with a RANDOM_TARGET phase-0 draw tagged COMMIT, two ModifySpe ticks;
  DisableMove; residual PP check). Found: Encore on a recharging Pokemon replaces its 'recharge' action with the
  encored move (queue entries for Recharge now carry move_slot -2); charge-turn / Clangorous Soul boosts are
  non-self, non-secondary: a capped stat still prints '-boost' 0. Targeted 100%; regression 14/16 (2 = ADR-105).
- Imprison (onFoeBeforeMove 'cant'; onFoeDisableMove 'hidden' disables = move_disabled 2) and Trick (takeItem /
  onTakeItem for the new holder, setItem effectOrder, '-item' / '-enditem' [silent]). Found: a fainted active gets
  no runEvent('DisableMove') handlers (isActive false) but its moves' singleEvents still run; a 'hidden' disable
  shows as enabled in the last active Pokemon's request yet chooseMove (getMoves without restrictData) rejects it;
  PS projects roost.typeWas (its own getTypes() call sets it). Targeted 100%; regression 13/13.
- Steel Roller (onTry terrain, clearTerrain), Double Shock (onTryMove '-fail' null; self.onHit typechange to
  '???'), Glaive Rush (unverified: no learner in the impl pool; Accuracy true, x2 onSourceModifyDamage, removed at
  BeforeMove). New event SINGLEMOVE; the reducer reads '-fail' reasons through fromEffect ('move: X' -> x).
- ADR-105 accepted (human, 2026-10-26): randomChance numerators compared as ceil(n) (PS rolls are integers, so
  random(d) < 67.5 is exactly < 68). The Population Bomb DRAW_ARGS:ACCURACY bucket is gone (s_followme,
  s_ragepowder 100%).
- Fidelity fix (found by a regenerated a_sapsipper corpus): a last active Pokemon whose only non-disabled moves are
  Imprison-hidden still gets a request listing its moves (restrictData); Side.chooseMove accepts any listed move
  index with a valid target (and Mega) and turns it into Struggle because getMoves() is empty. Engine masks and
  decode now do the same (requests.struggle_state).
- Ability batch C1a (content resumed after ADR-107): Unburden (AfterUseItem / TakeItem volatile, ModifySpe x2; the
  ability's TakeItem handler runs before a Mega Stone's veto), Aerilate / Pixilate (ModifyType + x1.2 BasePower, incl.
  Struggle), No Guard (Accuracy, also the multi-hit re-roll; Glaive Rush likewise), Fairy Aura (switch-in message,
  x5448 Any BasePower), Prankster (+1 priority, Dark immunity at TryImmunity), Rock Head, Chlorophyll / Swift Swim /
  Sand Rush (+ Sand Rush's sandstorm immunity). Targeted corpora 100%. Mega Salamence / Floette now in the pool.
- Ability batch C1b-i: Armor Tail (runEvent('TryMove') veto: false, not null), Contrary (ChangeBoost, incl. the
  secondary self-boost path), Shadow Tag (end-of-turn hidden trap, Ghost immune; Mega Gengar), Hospitality. Targeted
  corpora 100% (Armor Tail activations checked in the traces).
- Item batch C1b-ii: terrain seeds (switch-in in a matching terrain via the walk's item rows; eachEvent('TerrainChange')
  after setTerrain; useItem: '-enditem', self boost, Unburden) and Eject Button (Champions: the attacker's switch is
  not cancelled). Targeted corpora 100%.
- White Herb (onAnySwitchIn walk rows, onAnyAfterMove / onAnyAfterMega via new runEvent('AfterMove' / 'AfterMega')
  sites, onResidual; '-clearnegativeboost'); Trick runs the received item's Start (White Herb / seeds / choicelock
  removal). Found: PS getCallback uses onStart as the SwitchIn handler only without onAnySwitchIn, and resolvePriority
  reads onSwitchInPriority (seeds -1, Hospitality -2): codegen fixed. K_SWITCHIN 8 -> 12. Targeted corpora 100%.
- Batch C2a: Disable (move + condition; Champions BeforeMove spares cantusetwice; duration -1 when the target still
  moves or is the active mover), Cursed Body (3/10 on-hit disable), Snow Cloak, Liquid Voice, Aura Guard (Champions),
  Thermal Exchange, Gale Wings, Infiltrator (screens / Aurora Veil). Unlocks Gengar / Froslass (+ Megas) and Mega
  Lucario Z. Targeted corpora 100%.
- Emergency Exit (Champions): runEvent('EmergencyExit') at the hit-loop tail (per target: hurtThisTurn + damage),
  per hit for the attacker, after recoil, after AfterMoveSecondarySelf (Life Orb) and for residualPokemon after the
  residual tail's Update. Unlocks Golisopod / Mega Golisopod. 126 activations in the targeted corpora, all 100%.
- Sheer Force (secondaries and move.self deleted, x5325 BasePower incl. hasSheerForceBoost moves, Life Orb recoil /
  its EmergencyExit suppressed; Champions keeps AfterMoveSecondary), Wide Lens. codegen read hasSheerForce instead of
  hasSheerForceBoost (flag was all zero, unused until now). Mega Camerupt unlocked. Targeted corpora 100%.
- D1 formula moves: Assurance, Hex, Payback, Hard Press, Gyro Ball (pre-ticked getStat MUL), Triple Axel (20 * hit),
  Final Gambit (damageCallback faints the user before the target's faint is queued), Endeavor (+TryImmunity), Lash
  Out / Facade / Venoshock BasePower x2, Poltergeist, First Impression (Champions onDisableMove), Upper Hand, Steel
  Beam (mindBlownRecoil + MoveFail damage + EmergencyExit), Ice Spinner (clearTerrain). Targeted corpora 100%.
- partiallytrapped (Bind, Fire Spin, Infestation, Sand Tomb, Whirlpool, Wrap; Snap Trap has no impl learner):
  VOL_STATEFUL (boundDivisor + raw source / sourceEffect slots), random(5, 7) duration, Binding Band /6, residual
  source-left silent removal, onTrapPokemon -> trapped (Ghost immune) before Shadow Tag. Targeted corpora 100%.
- Hazards (effects/hazards.py): Stealth Rock, Spikes, Toxic Spikes (layers; Poison absorbs), Sticky Web; Toxic
  Debris. Fixes found on the way: fieldevent customHolder side rows read the mon's side (was side 0); hazard rows
  tie on the side condition's effectOrder (stored at SideStart); foeSide moves keep targets[0] = a fainted foe
  (getMoveTargets foes(true)) and their side follows the move target; a side move's moveHit skips the hit-loop
  alive gate; runSwitch actions run EmergencyExit with the pre-runSwitch hp (PS battle.ts:2932, hazard damage).
  Targeted corpora + regression subset 100%.
- Fixes exposed by regenerated regression teams: runMoveEffects didAnything reduces only this call's targets (a
  TryHit-null first slot seeded it true: Teeter Dance into Good as Gold + confused foes printed no -fail); Struggle
  is never -ate boosted (its onModifyMove sets '???' before runEvent('ModifyType')).
- Mirror Armor (boost_v TryBoost): drops from another mon (capped, above -6) deleted and bounced as a nested isSecondary
  boost on the source (effect Mirror Armor: no re-bounce; zero changes print; source's Defiant / Clear Body apply);
  '-ability' per bounced stat; Parting Shot keeps selfSwitch vs Mirror Armor. Several bouncing targets in one boost,
  or a multi-stat bounce into a source TryBoost message, raise ERR_UNSUPPORTED_EFFECT. 191 bounces in corpora 100%.
- Phantom Force: charge move (locked.py) whose data-only condition (duration 2) is a real volatile; census /
  dex_stages now treat an owned condition with a duration as reachable (NC 104 -> 105). trySpreadMoveHit step 0
  Invulnerability (No Guard, Helping Hand, Poison Toxic exceptions; a false result counts as a failure), Perish
  Song's miss, and isSemiInvulnerable in the terrain checks (Grassy heal / quake, Electric / Misty blocks, boosts,
  Psychic Terrain priority block). The '[broken]' ACTIVATE flag is gone (the reducer keeps no such tag).
- Lum Berry (AfterSetStatus after every status line + Update; cureStatus [msg], confusion removed), Unaware
  (ModifyBoost on the stat user: target holder zeroes attack-stat / accuracy boosts, user holder zeroes defense /
  evasion), Lightning Rod (TryHit +1 SpA or '-immune'; onAnyRedirectTarget after Follow Me, '-activate'),
  Sceptilite. Targeted corpora 100% (46 Lum eats, 82 redirects).
- Healing Wish (addSlotCondition; slotConditions now projected; onSwitchIn / Swap full heal + clearStatus), Trace
  (onStart seek + Update; index draw over the non-notrace adjacent foes; setAbility: '-ability ... [from] ability:
  Trace', new abilityState, Start of the copied ability). mons.ability_state_of records abilityState.id: PS keeps the
  state when clearVolatile resets the ability (a fainted Trace holder keeps Cloud Nine's {ending}).
- Parental Bond (onPrepareHit: two hits unless Status / data multihit / noparentalbond / charge / futuremove /
  spreadHit; second hit x0.25 in modifyDamage; '-hitcount' skipped when only hit 1 ran), Kangaskhanite.
- Stance Change (onModifyMove: Aegislash-Blade for a damaging move, Aegislash for King's Shield; formeChange via
  setSpecies). PublicEvents gain FORMECHANGE ('-formechange' X species: oracle/lib/protocol.js + engine kind; the
  traces carry no '[from]' for it). Aegislash corpora 100%.
- Queenly Majesty (Armor Tail's onFoeTryMove), Sturdy (onTryHit OHKO '-immune'; onDamage priority -30 before Focus
  Sash: full HP -> hp - 1, '-ability' X Sturdy), Stone Axe (onAfterHit Stealth Rock on the foe side, not with Sheer
  Force). Mega Stone take-lock now follows both PS forms (megaStone[baseSpecies.baseSpecies] and the newer
  baseSpecies.name in keys / values: a Floette-Mega keeps Floettite vs Trick / Knock Off).
- Heal Pulse (Mega Launcher 0.75, '-fail' heal / NOT_FAIL), Strength Sap (boosted unmodified Atk, isSelf -1 Atk,
  heal), Soak ('-start' typechange Water or '-fail' / null), Pollen Puff (ally: basePower 0 + heal / NOT_FAIL).
- Substitute: the move (TryHit '-fail' / [weak], directDamage maxhp / 4), the volatile (hp, Start removes
  partiallytrapped, '-end'), and spreadMoveHit step 0 TryPrimaryHit: unless bypasssub / infiltrates (Infiltrator,
  ally Pollen Puff) the getDamage result goes to the substitute ('-activate' [damage] or '-ohko' + break), recoil,
  ceil drain, AfterSubDamage; status moves '-fail' [still]; HIT_SUBSTITUTE targets are null: no damage / effects /
  DamagingHit, but selfDrops, secondary rolls (draw target -1) and secondary self effects run; U-turn still switches.
  Intimidate '-immune'; resist berries skip a substitute hit. 900 targeted battles + regression slice 100%.
- Magic Bounce: onTryHit / onAllyTryHitSide record the reflection (move.hasBounced); the reflected move runs as a
  useMove (move_slot BOUNCE_SLOT: no BeforeMove / PP / lastMove / Pressure; choicelock's state is created then
  dropped) through the single move_begin call site, then the bouncing move's runMove tail (stashed). move_begin is
  split into front (to trySpreadMoveHit step 1) and back (steps 2-5): a spread move with other targets still hit is
  suspended after step 1 (Scratch.res) and resumed after the reflection, PS order; its resumed accuracy draws key
  hit = the reflection's (activeMove is not restored); a second '[spread]' tag keeps the first slots.
  Also: Substitute hits see battle.activeTarget = the accuracy loop's last target (Unaware); the projection keeps
  a real move volatile's own duration (Phantom Force vs twoturnmove).
- Revival Blessing: onTryHit (no fainted party member -> false), slotCondition, selfSwitch flag even without
  canSwitch; the runAction tail keeps a reviving slot's switch request; that slot's legal picks are fainted party
  members (no pass); commit queues the 'revivalblessing' action (order 6): pokemonLeft++, an instaswitch when the
  target is still in its active position, fainted cleared, hp = maxhp / 2, '-heal' [from] move, slot condition
  removed. Oracle player: reviving slots counted in mustSwitch (no 'default' fallback); harness: a move step's
  subject resolves to the move (Revival Blessing's id equals an action kind).
- Damaging batch (effects/batch_damaging.py): Beat Up (onModifyMove multihit = side.pokemon order allies, per-hit set
  species Atk BP, '-hitcount', no Parental Bond), Water Shuriken (data 2-5), High Jump Kick (MoveFail crash floor(maxhp
  / 2)), Ceaseless Edge / Mortal Spin (AfterHit + AfterSubDamage), Raging Bull (screens + Tauros-Paldea type), Bug Bite
  (steal + Eat on the user), Psychic Noise + healblock (2 turns, BeforeMove / DisableMove heal moves, TryHeal at every
  battle.heal site incl. drain / Leftovers / Sitrus TryEatItem / absorb abilities, Pollen Puff branches). Trace check
  only so far; corpora pending (coordinator).
- Copy batch (effects/batch_copy.py; NOT yet replayed against PS): Baton Pass (onHit '-fail' / NOT_FAIL without a
  switch; moveData.self suppresses the did-nothing '-fail'; switchIn copyVolatileFrom: boosts + every non-noCopy
  volatile, after the ability End), Psych Up (boosts; '-copyboost' -> new COPYBOOST kind), Skill Swap ('-activate',
  End both, swap + new abilityStates, Start target then source), Worry Seed (TryImmunity truant / insomnia,
  TryHit cantsuppress, setAbility('insomnia') '-ability', cureStatus slp), Transform / Imposter (transformInto:
  setSpecies speed, target types / stats / weight / boosts / timesAttacked, moves pp = min(5, pp); new Mons fields
  transformed + base_slots, clearVolatile restores the sheet moves; '-transform' -> new TRANSFORM kind; setAbility
  Start only for a different ability), Protean / Libero (PrepareHit typechange once per abilityState; abilityState
  {protean} projected). Transform / Skill Swap / Worry Seed state work runs undispatched after the first target's Hit
  events (move_pipeline post_hit, one switch_in_vec pass for the Starts); Imposter runs at the head of
  switch_in_vec, which then plays the copied ability's Start. Unburden onEnd (removeVolatile) added to end_vec.
- Utility batch (effects/batch_utility.py; trace-checked only, corpora pending): Leech Seed (raw sourceSlot, residual
  drain to the mon now in that slot, '-heal' [silent]; Grass onTryImmunity), Belly Drum ('-setboost' [from], Contrary
  -6), Focus Energy / Dragon Cheer (mutually exclusive Starts, hasDragonType; ModifyCritRatio in get_damage), No
  Retreat ([C] Start: 'trapped' volatile + its onTrapPokemon in end_turn), Destiny Bond (PrepareHit, BeforeMove -1,
  MoveAborted; onFaint in the hit-loop tail's resolveFaints: '-activate', the source's faint in a second pass,
  checkWin forced), Quash (willMove order 201), Round (onTry prioritizeAction: order 3 + source_effect; move_begin
  doubles basePower for move.sourceEffect round), Ally Switch (allyswitch volatile counter, ALLY_SWITCH_STALL draw,
  swapPosition: active / ps_order, new PublicEvent SWAP, Healing Wish onSwap), Chilly Reception (priorityChargeMove
  queue action at order 107 -> chillyreception volatile, '-prepare' [premajor]; weather + selfSwitch from data).
- Batch reactive (effects/batch_reactive.py; not yet replayed, trace check only): Synchronize (AfterSetStatus:
  source.trySetStatus with a non-Move/Ability effect carrying .status; the source's bounce '-fail' + Lum), Moody
  (two ABILITY_MOODY_STAT index draws, ord = occurrence; boost in raise/lower key order), Magician (after
  AfterMoveSecondarySelf gate, speedSort hitTargets with a SPEED_TIE_ABILITY record; Life Orb skipped after a steal),
  [C] Berserk (checkedBerserk on every Damage event, TryEatItem veto for Sitrus, AfterMoveSecondary +1 SpA),
  Electromorphosis + the charge volatile (Start/Restart '[from] ability', BasePower x2, AfterMove / MoveAborted),
  Cud Chew (EatItem arms berry/counter, residual re-eat), Moxie (faint queue now keeps the Move source per entry:
  meta.faint_src; AfterFaint after checkWin), Supreme Overlord ('-start' / '-end' fallenN mapped in harness/events.py,
  BasePower powMod), Mold Breaker (mask: breakable abilities of the other actives -> 0 from ModifyMove to the move's
  end / the mover's faint; mons.mold_saved), Chesto Berry (Update / Eat). abilityState kind "item" in harness/project.py.
- Batch 7b (effects/batch7b.py; trace check + op count only, corpora pending): Stalwart (tracksTarget also gates
  getMoveTargets' RedirectTarget; + Skarmorite via the Mega rule), Heatproof (Fire ModifyAtk/SpA x0.5, brn damage / 2),
  Magic Guard (Damage event false for every non-Move effect at statuses.effect_damage + recoil / Steel Beam in
  apply_recoil; '-activate' for Rough Skin), Rivalry, Fur Coat, Gluttony (abilityState.gluttony on Start / Damage; no
  pinch berry is legal), Shed Skin (ABILITY_RESIDUAL_PROC), Quick Draw / Quick Claw (FRAC_PRIO draws in
  queue.frac_priority, which now returns st), Big Root (drain incl. substitute drain, Strength Sap, Leech Seed),
  Pickpocket / Red Card (AfterMoveSecondary after the per-target loop, targets in speed order, one fori_loop).
  op_count 1,997,360 -> 2,014,856 (+0.9%).
- CPU testing: scripts/memguard.sh caps the process tree (default cap 22 GB, 1 worker).
- scripts/regress/run.py + suite.txt: the regression suite as one command (generate + replay + SUMMARY.txt),
  runnable on a bigger machine (replay is CPU-bound: one battle per process).
- Kernel count 191.6k after batches 3-4 (167.5k events off; was 136k). Ablations: no single culprit — cost grows
  ~0.6-1.2k ops per implemented entity with masked per-entity code. ADR-106 (proposed): table-driven handler
  families (O(1) per family). Reaction boosts / on-hit statuses already batched into one call per target set.
- Found via the wider pool: Gigaton Hammer's cantusetwice disable; Dragon Darts — any step failure and Protect's
  TryHit clear smartTarget, a single remaining target takes every hit, spreadHit is fixed before the steps.
- Regression suite regenerated with the current reducer (/tmp/wx/mkreg.sh pattern: same seeds, current stage).
  Empty zstd frames are skipped by the trace reader.
- ADR-105 (proposed, needs human approval): Population Bomb's fractional accuracy numerator (67.5) is truncated by
  the harness (67) while the engine logs the equivalent integer bound (68) -> 1 DRAW_ARGS bucket in 300 battles.
- fieldEvent tie fix: a tie group is detected at its first *live* member (a fainted holder sorted first hid it).
- Replays use a persistent XLA cache (.jax_cache, keyed by HLO): repeated corpora skip recompilation.
- harness/debug.py: per-decision PS vs engine projection / events side by side for one battle.
- Kernel budget (impl stage, bench/hlo_kernels.py): 82.6k after Protect, 102.7k after weather/terrain, 315k after
  ability batches 1-2, now 135.8k. Cause found by ablation: a lax.switch under vmap runs every branch on the
  whole state, so handlers dispatched inside other dispatches (Weather event inside the weather residual inside
  the fieldEvent switch; ability SwitchIn branches; ability End per faint slot) multiply. Fixed by running fixed-
  data handler families undispatched as masked passes (weather.each_weather / residual_each, abilities.switch_in_vec
  / end_vec) and compacting the modifier fold. Rule going forward: no new dispatch inside a dispatched handler.
- Kernel-like ops/step (impl, before weather): 76,818 (15,231 core-only). Planned: a hook-machinery optimisation pass once more
  of v0 lands (centralised in effects/hooks.py, fieldevent.py, conditions.py).

## Last T2/T3 run
local conformance runs (not formal gate runs), PS d601443, contract_version 1:
| corpus | battles | CBR | TMR | MPR | DPR | errors |
|---|---|---|---|---|---|---|
| core seed 1 (random) | 500 | 100% | 100% | 100% (no legal recorded) | 100% | 0 |
| core seed 101 (random, --legal on) | 2000 | 100% | 100% | 100% | 100% | 0 |
| core seed 102 (random-weighted, --legal on) | 2000 | 100% | 100% | 100% | 100% | 0 |

## Top 5 buckets
none yet (no engine)

## Watch items
- [CONFIRMED, ADR-103] SPEED_TIE_SELECT ties whose members include inactive/fainted actors are not recorded (contract §4 filter); seen in
  ~0.8–2% of battles (`final.diag.unrecordedSelectTies`). If these move state (e.g. instaswitch order replacing two
  fainted mons), it will surface as STATE buckets and needs a contract ADR.
- G-core coverage requires ≥ 50 SPEED_TIE_FIELD_EVENT hits, but the core stage has no residual/SwitchIn handlers, so
  that tie kind cannot occur (0 in 4.5k core battles). Needs a waiver in docs/coverage/waivers.json (protected → human).
- PS draws Population Bomb's per-hit accuracy with a float numerator under accuracy/evasion stages; the engine logs
  ceil(); DRAW_ARGS would differ if it ever occurs (not seen yet). May need a normalisation ADR.
- SPEED_TIE_HANDLER_MUL ordinal (`mulhook_ord`) counts every MUL-hook runEvent call; the engine will have to count
  identically once hooks exist (M3.1). Brittle; watch.
- Kernel count 12x over the 09 §1.1a budget (see above); CPU throughput 2,930 env-steps/s at B=256 without events,
  ~1,650 with (noisy: another user process was loading the machine during the event benchmarks).
- Trace size ≈ 95 KB/battle uncompressed, ~7 KB zstd (requests dominate); design estimate was 35 KB.

- ADR-101 (oracle answers the don't-care QUEUE_INSERT_TIE canonically) — needs human review; see docs/decisions.

## Blocked (docs/blocked/)
none

## Pending escalations
- (2026-11-26) lastMoveTargetLoc vs RANDOM_TARGET_NOMINAL: RESOLVED by ADR-108 (human-approved: occurrence counter,
  engine consumes the forced nominal draw).
- (2026-10-24) ADR-106 proposed: kernel count grows linearly with content (~192k now, budget 10k); table-driven
  handler families recommended; the ADR-104 budget needs revisiting with the human.
- (2026-10-24) ADR-105 proposed: canonicalise fractional randomChance numerators to ceil in draw-arg comparison.
- (2026-10-23) contract_version 2 implemented (ADR-101 b + ADR-103). ADR-104 option 4 (micro-steps) implemented:
  ≈15.4k kernel-like ops per decision (from 119.8k); new phase CONT. G-core re-run under v2 on the micro-step engine:
  PASS (50,000 battles, 100%, contract verified). L40S: ~0.94M decision-steps/s at B=65k (events on). M3 content started (see below).
- (2026-10-23) G-core ACKNOWLEDGED by the human; ADR-102 and ADR-103 ACCEPTED. G-core re-evaluated: PASS
  M3 content unblocked. contract-hashes.md written on the human's instruction; ADR-101 option (b) accepted
  (record QUEUE_INSERT_TIE; with ADR-103 in contract_version 2).
- ADR-104: option 3 (target-axis vectorisation) done: 119,789 -> 74,684 kernels/step (events off). Waiting for the
  human's L40S run of bench/gpu_check.sh before deciding option 4 (micro-step rewrite).

## Contract hashes (must match docs/decisions/contract-hashes.md)
not yet created (harness/contract/* is written in M2.8)

## Next 3 tasks
1. M3 content in 05 §4 order: core volatiles (confusion, flinch, partial trap, lockedmove, mustrecharge,
   twoturnmove, choicelock), Protect family + Fake Out, field (weather / terrain), speed control, switching...
   Previously listed infrastructure: M3.8 coverage-steering deficit scores + crafted templates,
   kernel-count reduction (09 §1.1a: target-axis vmap J5, hit-loop
   restructuring), observe_privileged, M5.5 PPO smoke trainer
2. After acknowledgement: M3.2 handler classification, then M3.3-M3.7 content (conditions, statuses, Protect, Mega,
   mid-turn switch family) using effects/hooks.py
3. MUL-hook tie records (hooks.py TODO) with the first MUL content
