"""Replay viewer frame logic (train/dash/web/js/pages/replay_model.js, run under node) over materialised battles:
every active mon has a species on every frame of every perspective (the turn-1 "no sprites" bug: team-preview
placeholder rows reached the lead switch-ins blank), narration / highlight / pacing never fail, and the Log tab and
the board caption share one readable text."""
import json
import os
import shutil
import subprocess

import pytest

from train.dash import replay as RPL

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL = os.path.join(ROOT, "train/dash/web/js/pages/replay_model.js")

# Reads {model, battles: [path]} on stdin; prints {problems: [...], stats: {...}}.
WALK = r"""
const fs = require('fs');
const inp = JSON.parse(fs.readFileSync(0, 'utf8'));
const src = fs.readFileSync(inp.model, 'utf8');
import('data:text/javascript;base64,' + Buffer.from(src).toString('base64')).then((M) => {
  const problems = [], stats = { frames: 0, turn1_frames: 0, captions: 0, highlighted: 0, deltas: 0 };
  for (const path of inp.battles) {
    const b = JSON.parse(fs.readFileSync(path, 'utf8'));
    const frames = M.buildFrames(b);
    const log = M.readableLog(b.protocol);
    const bad = (msg) => { if (problems.length < 50) problems.push(`${path.split('/').pop()}: ${msg}`); };
    // the frame after which both sides' leads are on the field: the last SWITCH of the first step with events
    const leadsIn = frames.findIndex((f, i) => i > 0 && frames[i - 1].e >= 0 && f.e < 0 && b.steps[frames[i - 1].t].events.some((e) => e.kind === 'SWITCH'));
    for (const persp of ['learner', 'opponent', 'omniscient']) {
      frames.forEach((f, i) => {
        let nr;
        try { nr = M.narrate(b, frames, i, persp, log); } catch (e) { bad(`${persp} frame ${i}: narrate threw ${e}`); return; }
        const { state } = nr;
        stats.frames++;
        if (!nr.caption.html) bad(`${persp} frame ${i}: empty caption`);
        else stats.captions++;
        if (nr.src.length || nr.tgt.length) stats.highlighted++;
        if (Object.keys(nr.delta).length) stats.deltas++;
        if (!(M.frameDelay(b, frames, i) > 0)) bad(`${persp} frame ${i}: no play delay`);
        if (state.preview) return;
        state.view.sides.forEach((sd, s) => {
          for (const m of sd.mons) if (m.slot >= 0 && !m.species) bad(`${persp} frame ${i} (step ${f.t} event ${f.e}): active p${s + 1} mon b=${m.b} has no species`);
          if (leadsIn >= 0 && i >= leadsIn && !state.end) {
            for (const k of [0, 1]) if (!sd.mons.some((m) => m.slot === k)) bad(`${persp} frame ${i} (step ${f.t} event ${f.e}): p${s + 1} slot ${'ab'[k]} empty`);
          }
        });
        if (state.turn === 1 && !state.end) {
          stats.turn1_frames++;
          const act = state.view.sides.flatMap((sd) => sd.mons.filter((m) => m.slot >= 0 && m.species));
          if (leadsIn >= 0 && i >= leadsIn && act.length !== 4) bad(`${persp} frame ${i}: turn 1 shows ${act.length} active mons`);
        }
      });
    }
    // the caption of an event frame is the Log tab's line for that event
    frames.forEach((f, i) => {
      if (f.e < 0) return;
      const ev = b.steps[f.t].events[f.e];
      if (ev.line == null) return;
      const nr = M.narrate(b, frames, i, 'omniscient', log);
      if (nr.caption.html !== log[ev.line].html) bad(`frame ${i}: caption differs from the log line`);
    });
  }
  console.log(JSON.stringify({ problems, stats }));
});
"""


def walk(paths):
    out = subprocess.run(["node", "-e", WALK], input=json.dumps(dict(model=MODEL, battles=list(paths))),
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_readable_log_and_narration_units(tmp_path):
    """A hand-built two-turn battle: leads from a blank preview board (the old format), a resisted multi-hit, a faint."""
    sheet = lambda sp: dict(species=sp, item="lifeorb", ability="levitate", maxhp=150)  # noqa: E731
    blank = lambda b: dict(b=b, sheet=0, species="", slot=-1, hp_pct=0, hp=0, maxhp=0, status="", fainted=False,  # noqa: E731
                           boosts={}, item="", ability="", item_known=True, ability_known=True, volatiles=[])
    side = lambda mons, unseen=0: dict(left=4, fainted=0, mega_used=False, conditions=[], mons=mons, unseen=unseen)  # noqa: E731
    field = dict(weather="", weather_turns=0, terrain="", terrain_turns=0, pseudo=[])
    v_own = lambda s: dict(field=field, sides=[side([blank(i) for i in range(4)]) if k == s else side([], 4) for k in range(2)])  # noqa: E731
    views = dict(truth=dict(field=field, sides=[side([blank(i) for i in range(4)]) for _ in range(2)]), p0=v_own(0), p1=v_own(1))
    proto = ["|start|", "|switch|p1a: Hydreigon|Hydreigon|100/100", "|switch|p1b: Amoonguss|Amoonguss|100/100",
             "|switch|p2a: Goodra|Goodra|100/100", "|switch|p2b: Gholdengo|Gholdengo|100/100", "|turn|1",
             "|move|p1a: Hydreigon|Double Hit|p2a: Goodra", "|-resisted|p2a: Goodra", "|-damage|p2a: Goodra|94/100",
             "|-damage|p2a: Goodra|89/100", "|-hitcount|p2a: Goodra|2", "|-damage|p2b: Gholdengo|0 fnt",
             "|faint|p2b: Gholdengo", "|win|learner"]
    ev = lambda k, a, ln, t=-1, v1=0: dict(kind=k, actor=a, target=t, move="", v1=v1, v2=0, flags=0, line=ln)  # noqa: E731
    steps = [dict(t=0, turn=1, has_dec=[True, True], actions=[None, None], board=0, lines=[1, 6],
                  events=[ev("SWITCH", 0, 1, v1=100), ev("SWITCH", 1, 2, v1=100), ev("SWITCH", 4, 3, v1=100),
                          ev("SWITCH", 5, 4, v1=100), ev("TURN", -1, 5, v1=1)]),
             dict(t=1, turn=1, has_dec=[True, True], actions=["Double Hit -> p2a Goodra  +  Protect -> self", None], board=0,
                  lines=[6, 14], events=[ev("MOVE", 0, 6, t=4), ev("RESISTED", 4, 7), ev("DAMAGE", 4, 8, v1=94),
                                         ev("DAMAGE", 4, 9, v1=89), ev("HITCOUNT", 4, 10, v1=2), ev("DAMAGE", 5, 11, v1=0),
                                         ev("FAINT", 5, 12)])]
    teams = [dict(label="learner", brought=[0, 1, 2, 3], sheets=[sheet(x) for x in ("hydreigon", "amoonguss", "a", "b")]),
             dict(label="heuristic", brought=[0, 1, 2, 3], sheets=[sheet(x) for x in ("goodra", "gholdengo", "c", "d")])]
    b = dict(meta=dict(learner_seat=0, turns=1, end_reason="ko"), teams=teams, protocol=proto, steps=steps,
             boards=[dict(t=0, turn=0, phase=0, views=views)], decisions=[], beliefs=[])
    p = tmp_path / "b.json"
    p.write_text(json.dumps(b))
    res = walk([str(p)])
    # step 1 continues from the preview board here (no decision board in between), so slots fill from the events
    assert res["problems"] == [], res["problems"]
    probe = r"""
const fs = require('fs');
const inp = JSON.parse(fs.readFileSync(0, 'utf8'));
import('data:text/javascript;base64,' + Buffer.from(fs.readFileSync(inp.model, 'utf8')).toString('base64')).then((M) => {
  const b = JSON.parse(fs.readFileSync(inp.battle, 'utf8'));
  const fr = M.buildFrames(b), log = M.readableLog(b.protocol);
  const at = (t, e) => M.narrate(b, fr, fr.findIndex((f) => f.t === t && f.e === e), 'learner', log);
  console.log(JSON.stringify({ lead: at(0, 1), move: at(1, 0), dmg: at(1, 3), faint: at(1, 6), dec: at(1, -1),
    end: M.narrate(b, fr, fr.length - 1, 'learner', log), delays: fr.map((_, i) => M.frameDelay(b, fr, i)) }));
});
"""
    out = json.loads(subprocess.run(["node", "-e", probe], input=json.dumps(dict(model=MODEL, battle=str(p))),
                                    capture_output=True, text=True, check=True).stdout)
    own = [m for m in out["lead"]["state"]["view"]["sides"][0]["mons"] if m["slot"] >= 0]
    assert [m["species"] for m in own] == ["hydreigon", "amoonguss"] and own[0]["maxhp"] == 150
    assert out["move"]["caption"]["html"] == "Hydreigon (p1) used <b>Double Hit</b> on Goodra (p2)"
    assert out["move"]["src"] == [0] and out["move"]["tgt"] == [4]
    assert out["dmg"]["caption"]["html"] == "Goodra (p2) took damage: 94% → 89%"
    assert out["dmg"]["src"] == [0] and out["dmg"]["tgt"] == [4] and out["dmg"]["delta"] == {"4": -5}
    assert out["dmg"]["hist"][-2:] == ["It's not very effective...", "Goodra (p2) took damage: 100% → 94%"]
    assert out["faint"]["caption"]["html"] == "<b>Gholdengo (p2) fainted!</b>"
    assert out["dec"]["caption"]["kind"] == "decision" and "Double Hit -&gt; p2a Goodra + Protect" in out["dec"]["caption"]["html"]
    assert out["end"]["caption"]["html"] == "<b>learner won the battle!</b>"
    assert out["dec"]["state"]["turn"] == 1 and out["lead"]["state"]["phase"] == "leads"
    assert all(d > 0 for d in out["delays"])


def test_preview_board_names_brought_mons():
    """materialise() fills the team-preview board's placeholder rows from the brought order (FORMAT_VERSION 6)."""
    assert RPL.FORMAT_VERSION >= 6
    teams = [[dict(sheet=i, species=f"s{k}{i}", item=f"it{i}", ability=f"ab{i}", maxhp=100 + i) for i in range(6)]
             for k in range(2)]
    brought = [[5, 2, 0, 1], [3, 4, 1, 0]]
    blank = lambda b, own: dict(b=b, sheet=0, species="", slot=-1, hp_pct=0, hp=0 if own else None,  # noqa: E731
                                maxhp=0 if own else None, item="", ability="", item_known=True, ability_known=True,
                                fainted=False)
    views = dict(truth=dict(sides=[dict(mons=[blank(i, True) for i in range(4)]) for _ in range(2)]),
                 p0=dict(sides=[dict(mons=[blank(i, True) for i in range(4)]), dict(mons=[])]))
    boards = [dict(phase=0, views=views), dict(phase=1, views=dict(truth=dict(sides=[dict(mons=[blank(0, True)])] * 2)))]
    RPL._fill_preview(boards, teams, brought)
    m = boards[0]["views"]["p0"]["sides"][0]["mons"][0]
    assert (m["species"], m["sheet"], m["hp_pct"], m["hp"], m["maxhp"], m["item"]) == ("s05", 5, 100, 105, 105, "it5")
    t = boards[0]["views"]["truth"]["sides"][1]["mons"][1]
    assert t["species"] == "s14" and t["item_known"] is False and t["ability_known"] is False
    assert boards[1]["views"]["truth"]["sides"][0]["mons"][0]["species"] == ""      # only preview boards


def test_real_battles_if_present(tmp_path):
    """The captured battles of a live run, when a copy is on this machine (developer check; skipped elsewhere)."""
    d = os.environ.get("DASH_REPLAY_NPZ_DIR", "/tmp/rp_test/u20")
    if shutil.which("node") is None or not os.path.isdir(d):
        pytest.skip("no captured battles here")
    paths = []
    for f in sorted(os.listdir(d)):
        if f.endswith(".npz"):
            b = RPL.materialise(os.path.join(d, f))
            out = str(tmp_path / (f[:-4] + ".json"))
            with open(out, "w") as fh:
                json.dump(b, fh)
            paths.append(out)
    if not paths:
        pytest.skip("no captured battles here")
    res = walk(paths)
    assert res["problems"] == [], res["problems"]
    assert res["stats"]["turn1_frames"] > 0 and res["stats"]["highlighted"] > 0 and res["stats"]["deltas"] > 0
