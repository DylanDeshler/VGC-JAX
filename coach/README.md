# coach: replay your own battles against the trained policy

Coach replays one of your Pokémon Champions VGC battles (Reg M-D doubles), one decision at a time. At each decision it
shows what the trained policy would have done:

- its top joint actions, with the rank and probability of what you actually chose;
- the value head's win chance before and after;
- for Bo1, the belief over each opponent's set.

It is separate from the training dashboard but reuses the dashboard's style sheet and its board / log renderer
(`train/dash/web/js/battle_ui.js`).

## Run

```sh
MEM_CAP_GB=8 bash scripts/memguard.sh uv run python -m coach serve \
    --ckpt run:/path/to/run_dir[@update] --port 8770        # http://127.0.0.1:8770/
```

- The server listens on loopback only and loads the policy (CPU) in the background.
- Saved battles are JSON files under `coach/battles/` (gitignored; change with `--battles DIR`).
- `--belief reveals` uses the cheap belief (reveals only, no damage-calc chain) instead of the full Bo1 chain.

Other commands:

```sh
uv run python -m coach import-showdown <replay-url | log.txt> --paste team.txt --me "<your Showdown name>"
MEM_CAP_GB=8 bash scripts/memguard.sh uv run python -m coach analyse coach/battles/<id>.json --ckpt run:<dir>
```

## The transcript

Every input route produces the same artifact, a transcript (`coach/transcript.py`). Its fields:

- `lines`: the battle in Showdown protocol, from your side's point of view.
- `team`: your six sets, parsed from a PokePaste with Stat Points in the EVs/SPs line.
- `brought`: the four you brought, leads first.
- `opp_species`: the opponent's team preview.
- `opp_sheet`: the opponent's open team sheet (Bo3 only).
- `format`: `bo1` or `bo3`.
- `hp_exact`: whether your own HP is exact (manual entry, your own log) or a percentage (a replay).
- `choices`: your choice at each decision.

From a transcript, coach derives the following:

- **Decision points** (`transcript.decisions`):
  - team preview;
  - a move decision after every `|turn|`;
  - a forced switch after one of your mons faints;
  - a mid-turn switch after a U-turn-style move, Eject Button / Eject Pack, or Emergency Exit.
- **Showdown requests** (`synth.OwnSide`): rebuilt from the protocol plus your team, because replays and manual entry
  carry no `|request|`. They include HP, PP (with Pressure), item and ability changes, Choice locks, Encore, Disable,
  charge / recharge, trapping, Commander, the Fake Out first-turn rule, Mega availability, and Illusion (identified by
  exact max HP).
- **Your choices** (`transcript.infer_choices`), read back from the log. A choice is unknown when a flinch, sleep,
  paralysis, a faint before moving, or an Encore started that turn hides it. You can fix any choice in the editor.
- **Observations**: `pipeline.build` feeds the lines and the rebuilt requests to the arena tracker
  (`arena/policy/tracker.py`). This is the same code path the policy uses on the ladder.

## Routes

### A. Showdown replay

On the New battle page, choose "Import a Showdown replay". Give either a replay URL or the pasted log text, plus your
player name (or your side) and your team paste.

- **Fetching.** Coach fetches only when you give a URL, and only from `replay.pokemonshowdown.com/<id>.json`. It sends a
  generic User-Agent, nothing personal, and caps the download at 4 MB. The download is treated as data: only its
  protocol lines are kept, and chat, timer and HTML lines are dropped.
- **Team order.** Your paste is reordered to match the replay's team preview.
- **Bo3.** `|showteam|` lines give the opponent's sheet.
- **Brought four.** Inferred from the leads and from which mons appeared. A mon that stayed in the back never shows in
  a replay, so check this in the editor.
- **HP.** A replay shows only percentages, so your own HP is estimated as the middle of the range that rounds to that
  percentage.

### B. Manual entry (Champions has no replays)

**Setup** (New battle page, "Enter by hand"):

1. Paste your team once; the browser remembers it.
2. Pick the format. For Bo3 you can also paste the opponent's open team sheet.
3. Type the opponent's six species. Autocomplete shows sprites; press Enter after each.
4. Click your four brought mons. Shift-click (or press L on) your two leads, a then b.
5. Click the opponent's two leads, then Start battle.

Your leads' switch-in abilities (Intimidate, weather and terrain setters) are added automatically.

**Each turn** (Transcript page, "+ turn N"). The page shows the board as it stands: HP, status, boosts, field and side
conditions, and revealed moves.

1. **What each Pokémon did.**
   - Your mons: press 1-4 (or click a move), then click the target. Press `t` to cycle targets and `m` for Mega.
   - Opponent mons: click a move it has already revealed, or type one. Typing searches its open sheet if there is one,
     otherwise its learnset.
   - Switches have their own buttons. A target is pre-selected.
2. **Order.** The default is switches, then Megas, then priority and Speed. Speed is exact for your mons and a guess
   for the opponent's (base Speed, neutral). Trick Room reverses Speed order. Drag, or use Alt+↑/↓, to match what
   happened.
3. **Outcomes, one row per action.**
   - Choose what happened: moved, flinched, fully paralysed, asleep, frozen, or fainted first.
   - For each target hit:
     - HP after the hit, in %. For your mons you can also give exact HP (`123/201` or `123hp`). 0 faints the target.
     - Toggles: crit, super effective, not very effective, immune, miss, protected.
     - Status, stat changes, and flinch.
   - **Pre-filled and suggested:**
     - Protect state carries over from earlier in the turn.
     - Fake Out flinches its target, and a flinched mon's later action becomes "flinched".
     - Effects whose protocol line is added automatically: Protect, weather and terrain moves, Tailwind / screens,
       Trick Room.
     - Default stat changes: the move's own boosts (Make It Rain, Parting Shot ...).
     - Self HP is split into Recoil, drain, and Life Orb (yours).
     - A switch-in can toggle its switch-in ability.
     - A U-turn-style move asks which mon came in.
   - You can also enter the item used and a revealed ability.
4. **End of turn.** Residual effects are suggested: Leftovers, Grassy Terrain, burn / poison, sand. Each is a toggle
   with an HP field. Anything else can be typed as extra protocol lines. Mark "I won" / "I lost" on the last turn.
5. **Replacements** for mons that fainted, then Save (Ctrl+Enter).

Each save regenerates the protocol (`manual.generate`). The readable log, warnings and the turn list update. Warnings
include: a fainted mon acting, a move not on your set, PP exceeded, an opponent move outside its sheet or learnset,
switching to an active or fainted mon, more than four opponent mons. You can open and edit any earlier turn (it keeps
the wizard state), and Undo reverts the last save. The page also offers a raw protocol editor per turn. Its edits are
parsed back into the manual model (`manual.parse` round-trips exactly).

`manual.resolve_turn` is a stub left for auto-resolving a turn with an engine. It is not implemented.

**Effort per turn.** A typical turn needs about 10-14 clicks and 10-25 keystrokes, roughly 60-90 s:

- moves: about 4 clicks or digit keys for your two mons;
- the opponent's moves: about 2 clicks once revealed, or about 6 keystrokes each the first time;
- 0-1 order fixes;
- one 2-3 digit HP value per hit: about 3-4 values, about 10 keystrokes;
- occasional toggles;
- Ctrl+Enter.

Turns with Protect, status moves, or moves already revealed are faster.

### C. Video / OCR (design only, not built)

A recording of the game's battle screen becomes a third transcript source. It feeds the same editor, the same
validation and the same `manual` model, so nothing downstream changes. Planned pipeline:

1. **Frames → messages.** Sample at about 4 fps. Detect a new message by differencing the text-box region frame to
   frame, and OCR only those frames: macOS Vision (`VNRecognizeTextRequest`, on device), or Tesseract elsewhere.
   Separately crop the HP bars and read their fill (or digits) when the HP changes.
2. **Messages → events.** A table of Champions' battle-text templates (English first) maps each message to a protocol
   event: "X used Y!", "It's super effective!", "X fainted!", "X's Intimidate", stat-change texts, weather and terrain
   texts, switch texts. Names resolve against your team and the opponent's six species, so fuzzy matching runs over 12
   names, not the whole dex.
3. **Events → transcript.** Group events into turns at the "What will X do?" prompt and emit `manual` events (`move`
   with `hits`, `switch`, generic). Run `manual.generate`, then the same warnings.
4. **Review.** Open the result in the transcript editor, flagging low-confidence OCR lines and gaps such as a missed
   message or an HP the bars cannot resolve. Fix it with the manual wizard.

The code hook: a module `coach/video.py` exposing `transcript_from_video(path, team, opp_species) -> transcript`, plus
an `/api/import/video` endpoint next to `/api/import/showdown`.

## Analysis

`analysis.Analyzer` processes a whole game in one batch:

1. Run the tracker over the transcript and collect every decision's state, masks, labels and request.
2. Run the Bo1 belief chain. It is sequential, with one step per request including the opponent's switch points.
3. Make one jitted, vmapped pass over all decisions: observe + belief_obs + the policy heads (value, team preview,
   slot A, slot B for all 29 slot-A actions). Pad the batch to a bucket of 16/32/64/128/256/512, then scatter results
   back.

Each row stores:

- the value and win chance (value ±1 mapped to %);
- the top-5 joint actions with labels;
- each slot's marginals;
- your choice's rank and probability;
- for team preview, the top orders;
- the belief's top-3 sets per opponent slot.

The summary has the agreement rate, the mean probability of your choice, and key moments (the biggest drops in win
chance).

Re-analysing after an edit recomputes only decisions whose transcript prefix or choice changed (sha1 per decision),
still batched.

Measured on this Mac (CPU, mock checkpoint `ladder_smoke/mock_a@100`, full belief; peak RSS about 5 GB):

| case | time |
|---|---|
| first analysis in a fresh process, empty compile cache | ~30 s (belief chain compile ~28 s; policy pass 1.2 s at bucket 16) |
| first analysis in a fresh process, persistent JAX cache warm (`.jax_cache/`) | ~12.6 s |
| another game in the same process | 0.14-0.23 s per game |
| re-analysis with no change | 0.2 s (0 policy rows recomputed) |

## Pages

- **Battles**: the saved list.
- **New battle**: route A or route B setup.
- **Transcript**:
  - the turn list and the board;
  - the readable log of the selected turn, plus a raw protocol editor;
  - your choices per decision, each fixable from a dropdown, and the brought / lead order;
  - for manual battles, the turn wizard.
- **Analysis**:
  - summary tiles;
  - a win-chance chart with one series, hover tooltips, numbered key moments, and click to select;
  - the decision list;
  - for the selected decision: the board you saw, the top joint actions and per-slot bars with your choice marked,
    the belief, and the log up to that point.

## Tests

`tests/unit/test_coach.py` runs on the arena oracle fixture, which contains the pinned PS's protocol, requests and
choices. Every expectation comes from PS:

- Paste round-trip; stats match PS's `|request|`.
- Decision points and rebuilt requests match PS's requests, for the player view and the spectator (replay) view.
- Pipeline observations match the arena tracker fed the real requests, at every decision. The spectator view may
  differ only in your exact HP.
- Oracle protocol → manual model → generated protocol is identical line for line.
- Inferred choices match the recorded choices.
- Showdown import of a spectator log gives the same transcript.
- The store works.
- The web API covers the manual flow, the board, list, delete, path confinement, and the error with no checkpoint.

## Known gaps

- **Fixture recording quirk.** A forced switch that PS asks for inside the same loop step is not recorded as its own
  decision. Coach detects it, as a real client would; the tests accept these extra switch decisions. p2's recorded
  choices are unreliable in the fixture, so choice tests use p1.
- **Redirected targets.** A target redirected after a faint reads back as the new target (counted in tests, not
  failed). `[notarget]` and `[still]` moves give no target.
- **Spectator logs (replays):**
  - your Illusion is invisible, so such battles are skipped in replay checks;
  - your HP is estimated from %;
  - the opponent's nicknames and genders come from team preview only.
- **Rarely seen effects.** Transform (your own Ditto) and a few Trick / trap edge cases in the rebuilt requests have
  not been verified.
- **Showdown's auto-choose.** When only one action is legal, Showdown may skip the request. Coach still creates the
  decision.
- **Manual speed order.** The default order ignores Tailwind, paralysis and Grassy Glide priority; drag to fix.
- **Manual opponent abilities.** The opponent's switch-in abilities at the start of the battle are not suggested (only
  your leads'). Add them as extra lines.
- **Belief.** The full Bo1 belief compiles in about 28 s the first time in each process (a persistent JAX cache makes
  later starts faster). Use `--belief reveals` for a faster but cruder belief.
