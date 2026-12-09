"""08 §4: observe() shows only what the PS protocol has shown the player, for the timed-effect counters and the
apparent species. States come from PS snapshots (vgcjax/battle/snapshot.py) of oracle battles between teams built to
set weather / terrain / screens with and without their duration extenders (Heat Rock, Terrain Extender, Light Clay)
and to field Greninja-Bond; the expectations are read off the snapshot's protocol log, never hand-written:

  counters  the source of each effect is PS's effectState.source. The observer knows whether the effect was
            extended when the source is its own mon, or the opponent's with open sheets (the sheet lists the item):
            then the counter is PS's true remaining duration. Otherwise (closed sheets, the source's item not shown
            in the protocol) it counts from the start line ('-weather' / '-fieldstart' / '-sidestart'): elapsed =
            the '|upkeep' lines since (each residual phase ends with one, sim/battle.ts runAction 'residual'); while
            elapsed < the condition's base duration (PS data, generated cond_duration) it is base - elapsed, after
            that (the extension has shown) PS's true remaining duration.
  species   an opponent mon row shows the species of its last details line ('|switch|' / '|drag|' /
            '|detailschange|' / '|replace|'); with closed sheets the opponent sheet rows show the '|poke|' species.

Only observe() is compiled (no engine step)."""
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from harness.oracle_client import OracleClient
from vgcjax.battle import state as S
from vgcjax.battle.snapshot import from_ps_snapshot
from vgcjax.config import EngineConfig
from vgcjax.core.dex import load_tables_np
from vgcjax.data import ids
from vgcjax.env import obs as O


def _mon(sp, item, ability, moves):
    return {"species": sp, "item": item, "ability": ability, "moves": moves, "nature": "serious", "evs": {},
            "gender": ""}


def _sets(team):
    """oracle/lib/trace.js teamSets of a team given as ids."""
    return [{"species": m["species"], "item": m["item"], "ability": m["ability"], "moves": m["moves"],
             "nature": m["nature"], "evs": [0] * 6, "gender": ""} for m in team]


# p1 holds every extender; p2 sets the same effects unextended
EXT = [_mon("grimmsnarl", "lightclay", "prankster", ["reflect", "lightscreen", "protect", "hypervoice"]),
       _mon("torkoal", "heatrock", "drought", ["sunnyday", "protect", "hypervoice", "tailwind"]),
       _mon("greninjabond", "greninjite", "battlebond", ["watershuriken", "protect", "hypervoice", "raindance"]),
       _mon("rillaboom", "terrainextender", "grassysurge", ["grassyterrain", "protect", "hypervoice", "electricterrain"])]
PLAIN = [_mon("whimsicott", "sitrusberry", "prankster", ["reflect", "lightscreen", "tailwind", "dazzlinggleam"]),
         _mon("pelipper", "leftovers", "drizzle", ["raindance", "protect", "hypervoice", "sunnyday"]),
         _mon("indeedee", "focussash", "psychicsurge", ["psychicterrain", "protect", "hypervoice", "trickroom"]),
         _mon("greninja", "mysticwater", "protean", ["watershuriken", "protect", "hypervoice", "snowscape"])]
# Illusion: Zoroark last in the party disguises as the last other party member (data/abilities.ts illusion)
ZORO = PLAIN[:3] + [_mon("zoroark", "blackglasses", "illusion", ["nightdaze", "protect", "hypervoice", "sunnyday"])]
SEEDS = [f"sodium,{i:032x}" for i in range(1, 7)]
PAIRS = [(EXT, PLAIN)] * len(SEEDS) + [(EXT, ZORO), (ZORO, EXT)] * 3
COND = {name: i for i, name in enumerate(ids.CONDITIONS)}
BASE = load_tables_np()["cond_duration"]


def _toid(x):
    return "".join(c for c in x.lower() if c.isalnum())


def _public(log):
    """Public protocol lines: of each '|split|pN' block keep the shared copy (the second line)."""
    out, skip = [], 0
    for line in log:
        if skip:
            skip -= 1
            continue
        if line.startswith("|split|"):
            skip = 1
            continue
        out.append(line)
    return out


def _effect_name(field):
    """'move: Reflect' / 'Reflect' -> 'reflect'."""
    return _toid(field.split(":", 1)[1] if ":" in field else field)


def _protocol_view(log):
    """From the public lines: per effect key ('weather', 'terrain', ('side', s, cond), ('pw', cond)) the condition and
    the upkeeps since it started; per (side, nickname) the last details species; per side the '|poke|' species."""
    eff, details, poke = {}, {}, {0: [], 1: []}
    for line in _public(log):
        f = line.split("|")[1:]
        if not f:
            continue
        tag = f[0]
        if tag == "upkeep":
            for v in eff.values():
                v[1] += 1
        elif tag == "-weather" and "[upkeep]" not in f:
            if f[1] == "none":
                eff.pop("weather", None)
            else:
                eff["weather"] = [_toid(f[1]), 0]
        elif tag in ("-fieldstart", "-fieldend"):
            c = _effect_name(f[1])
            key = "terrain" if c.endswith("terrain") else ("pw", c)
            if tag == "-fieldstart":
                eff[key] = [c, 0]
            else:
                eff.pop(key, None)
        elif tag in ("-sidestart", "-sideend"):
            s, c = int(f[1][1]) - 1, _effect_name(f[2])
            if tag == "-sidestart":
                eff.setdefault(("side", s, c), [c, 0])
            else:
                eff.pop(("side", s, c), None)
        elif tag in ("switch", "drag", "detailschange", "replace"):
            s, nick = int(f[1][1]) - 1, f[1].split(": ", 1)[1]
            details[(s, nick)] = _toid(f[2].split(",")[0])
        elif tag == "poke":
            poke[int(f[1][1]) - 1].append(_toid(f[2].split(",")[0]))
    return eff, details, poke


def _expected_counter(cond, elapsed, ps_duration):
    base = int(BASE[COND[cond]])
    return base - elapsed if elapsed < base else ps_duration


def _source(ps, es):
    """(side, nickname, item id) of an effectState's source ('[Pokemon:p1b]': side.pokemon[1] in this snapshot)."""
    ref = es["source"].split(":", 1)[1].rstrip("]")
    side, pos = int(ref[1]) - 1, "abcdef".index(ref[2])
    pk = ps["sides"][side]["pokemon"][pos]
    return side, pk["set"]["name"], _toid(pk["item"] or "")


def _item_shown(log, side, nick, item):
    """Whether a public line named the mon and its item (Frisk, '[from] item:', '-enditem' ...)."""
    who = f"p{side + 1}"
    for line in _public(log):
        f = line.split("|")[1:]
        if any(x.startswith(who) and x.endswith(": " + nick) for x in f) and any(
                _toid(x.split(":", 1)[-1]) == item for x in f[2:]):
            return True
    return False
@functools.lru_cache(maxsize=None)
def _observe_fn(closed):
    cfg = EngineConfig(stage="core", closed_sheets=closed)
    masks = {"slot": jnp.zeros((2, 2, 29), bool), "pair_ok": jnp.zeros((2, 29, 29), bool),
             "preview": jnp.zeros((2, 360), bool)}
    return jax.jit(lambda st, p: O.observe(st, p, cfg, masks), static_argnums=1)


def _battles():
    with OracleClient() as oc:
        for i, teams in enumerate(PAIRS):
            seed = SEEDS[i % len(SEEDS)]
            spec = {"teams": list(teams), "seed": seed, "policy": "random"}
            run = oc.call("run", spec)
            choices = [d["choices"] for d in run["decisions"]]
            for k in range(1, len(choices)):
                snap = oc.call("snapshot", {**spec, "choices": choices, "at": k})["snapshot"]
                yield (seed, i), k, snap, teams


@pytest.fixture(scope="module")
def snaps():
    return list(_battles())


def _state(snap, teams):
    return jax.tree_util.tree_map(jnp.asarray, from_ps_snapshot(snap, [_sets(t) for t in teams]))


def _effects(snap, st):
    """[(key, cond, elapsed, ps duration, source side, item shown, engine ext)] of the live timed effects."""
    ps = snap["state"]
    eff, _, _ = _protocol_view(ps["log"])
    out = []
    for key, (cond, elapsed) in eff.items():
        if key == "weather":
            es, ext = ps["field"]["weatherState"], int(st.field.dur_ext[0])
        elif key == "terrain":
            es, ext = ps["field"]["terrainState"], int(st.field.dur_ext[1])
        elif key[0] == "side":
            es = ps["sides"][key[1]]["sideConditions"][cond]
            ext = int(st.sides.side_cond_ext[key[1], COND[cond] - ids.SIDE_BASE])
        else:
            continue                                   # pseudo-weathers: constant durationCallbacks (no extender)
        side, nick, item = _source(ps, es)
        out.append((key, cond, elapsed, es["duration"], side, _item_shown(ps["log"], side, nick, item), ext))
    return out


def _got(ob, key, cond, p):
    if key == "weather":
        return int(ob.field[1])
    if key == "terrain":
        return int(ob.field[3])
    return int(ob.side[0 if key[1] == p else 1, 3 + COND[cond] - ids.SIDE_BASE])


@pytest.mark.parametrize("closed", [False, True])
def test_duration_counters_follow_knowledge(snaps, closed):
    """Own source or open sheets: PS's true remaining duration from the start (8 with an extender). Closed sheets and
    an opponent source whose item the protocol has not shown: base - elapsed until the base runs out, then the true
    remainder (5..1 then 3..1 with an extender). Coverage: every case with extended effects."""
    obs_fn = _observe_fn(closed)
    n, cases, skipped = 0, set(), 0
    for seed, k, snap, teams in snaps:
        st = _state(snap, teams)
        effs = _effects(snap, st)
        for p in (0, 1):
            ob = jax.tree_util.tree_map(np.asarray, obs_fn(st, p))
            for key, cond, elapsed, ps_dur, side, shown, ext in effs:
                own = side == p
                if closed and not own and shown and ext > 0:
                    skipped += 1                       # the snapshot carries no Revealed record (State.events.rev)
                    continue
                known = own or not closed or shown     # shown and unextended: both counters agree
                want = ps_dur if known else _expected_counter(cond, elapsed, ps_dur)
                got = _got(ob, key, cond, p)
                assert got == want, (seed, k, p, key, cond, elapsed, ps_dur, side, got, want)
                n += 1
                if ext > 0:
                    base = int(BASE[COND[cond]])
                    cases.add(("own" if own else "opp_known" if known else "opp_hidden",
                               elapsed == 0, elapsed >= base))
    want_cases = {("own", True, False), ("own", False, True)} | (
        {("opp_hidden", True, False), ("opp_hidden", False, True)} if closed else {("opp_known", True, False)})
    assert n > 50 and want_cases <= cases and skipped == 0, (n, cases, skipped)


def test_extension_hidden_only_when_unknown(snaps):
    """Flipping the extension (and the true duration with it) before the base expires: no counter changes for an
    observer who does not know the source's item (closed sheets, opponent source); a knowing observer (own source,
    or open sheets) sees the change."""
    n_hidden = n_known = 0
    for closed in (False, True):
        obs_fn = _observe_fn(closed)
        for seed, k, snap, teams in snaps:
            st = _state(snap, teams)
            f, sd = st.field, st.sides
            variants = []                              # (source ref, perturbed state, obs group)
            for i, c in enumerate((int(f.weather), int(f.terrain))):
                dur = int([f.weather_state, f.terrain_state][i][0])
                ext = int(f.dur_ext[i])
                if c <= 0 or dur <= 0 or ext not in (0, 3):
                    continue
                elapsed = int(BASE[c]) + ext - dur
                if elapsed >= int(BASE[c]):
                    continue
                e2 = 3 - ext
                ws = [f.weather_state, f.terrain_state][i]
                new = {"dur_ext": f.dur_ext.at[i].set(np.int8(e2)),
                       ["weather_state", "terrain_state"][i]: ws.at[0].set(np.int16(int(BASE[c]) + e2 - elapsed))}
                variants.append((int(f.dur_src[i]), st.replace(field=f.replace(**new)), "field"))
            for s in range(2):
                for kk in range(S.NSC):
                    dur, ext = int(sd.side_cond_state[s, kk, 0]), int(sd.side_cond_ext[s, kk])
                    base = int(BASE[ids.SIDE_BASE + kk])
                    if not (int(sd.side_cond_bits[s]) >> kk) & 1 or dur <= 0 or ext not in (0, 3) \
                            or base + ext - dur >= base:
                        continue
                    e2 = 3 - ext
                    sd2 = sd.replace(side_cond_ext=sd.side_cond_ext.at[s, kk].set(np.int8(e2)),
                                     side_cond_state=sd.side_cond_state.at[s, kk, 0].set(
                                         np.int16(base + e2 - (base + ext - dur))))
                    variants.append((int(sd.side_cond_src[s, kk]), st.replace(sides=sd2), "side"))
            for p in (0, 1):
                base_ob = jax.tree_util.tree_map(np.asarray, obs_fn(st, p))
                for src, st2, grp in variants:
                    if src < 0:
                        continue
                    same = np.array_equal(getattr(jax.tree_util.tree_map(np.asarray, obs_fn(st2, p)), grp),
                                          getattr(base_ob, grp))
                    if closed and src // 4 != p:
                        assert same, (seed, k, p, src, grp)
                        n_hidden += 1
                    else:
                        assert not same, (seed, k, p, src, grp, closed)
                        n_known += 1
    assert n_hidden > 20 and n_known > 20, (n_hidden, n_known)


@pytest.mark.parametrize("closed", [False, True])
def test_opponent_species_as_details(snaps, closed):
    """Opponent mon rows show the details species (Greninja-Bond -> 'Greninja'); closed sheets show the '|poke|'
    species in the opponent's sheet rows. Own rows keep the true species."""
    obs_fn = _observe_fn(closed)
    n_bond = n_ill = 0
    for seed, k, snap, teams in snaps:
        sheets = teams
        st = _state(snap, teams)
        ps = snap["state"]
        _, details, poke = _protocol_view(ps["log"])
        for p in (0, 1):
            o = 1 - p
            ob = jax.tree_util.tree_map(np.asarray, obs_fn(st, p))
            nick = {}                                   # sheet index -> nickname on side o
            for pk in ps["sides"][o]["pokemon"]:
                sp = _toid(pk["set"]["species"])
                nick[[m["species"] for m in sheets[o]].index(sp)] = pk["set"]["name"]
            for row in ob.mon[1]:
                if row[0] == 0:
                    continue
                assert (o, nick[int(row[1])]) in details, (seed, k, p, int(row[1]))   # shown only once seen
                want = details[(o, nick[int(row[1])])]
                n_ill += sheets[o][int(row[1])]["species"] != "zoroark" and any(
                    pk.get("illusion") for pk in ps["sides"][o]["pokemon"])
                assert ids.SPECIES[int(row[8])] == want, (seed, k, p, int(row[1]), ids.SPECIES[int(row[8])], want)
                n_bond += want == "greninja" and sheets[o][int(row[1])]["species"] == "greninjabond"
            if closed:
                assert [ids.SPECIES[int(x)] for x in ob.sheet[1, :4, 0]] == poke[o], (seed, k, p)
            else:
                assert [ids.SPECIES[int(x)] for x in ob.sheet[1, :4, 0]] == [m["species"] for m in sheets[o]]
            assert [ids.SPECIES[int(x)] for x in ob.sheet[0, :4, 0]] == [m["species"] for m in sheets[p]]
    assert n_bond > 0 and n_ill > 0, (n_bond, n_ill)


def test_revealed_item_shows_true_duration(snaps):
    """Closed sheets: once the Revealed record (State.events.rev, what PublicEvents showed) lists the opponent source's
    sheet item, the counter is PS's true remaining duration (8 from the start with an extender)."""
    obs_fn = _observe_fn(True)
    n = 0
    for seed, k, snap, teams in snaps:
        st = _state(snap, teams)
        for key, cond, elapsed, ps_dur, side, shown, ext in _effects(snap, st):
            if ext <= 0 or elapsed >= int(BASE[COND[cond]]):
                continue
            src = int(st.field.dur_src[0 if key == "weather" else 1]) if key in ("weather", "terrain") else \
                int(st.sides.side_cond_src[key[1], COND[cond] - ids.SIDE_BASE])
            sh = int(st.sides.brought_sheet_idx[src // 4, src % 4])
            rv = S.unpack_revealed(st.events.rev)
            rv = rv.replace(item=rv.item.at[src // 4, sh].set(st.team.item[src // 4, sh]))
            st2 = st.replace(events=st.events.replace(rev=S.pack_revealed(rv)))
            p = 1 - side
            assert _got(jax.tree_util.tree_map(np.asarray, obs_fn(st, p)), key, cond, p) != ps_dur
            assert _got(jax.tree_util.tree_map(np.asarray, obs_fn(st2, p)), key, cond, p) == ps_dur, (seed, k, key)
            n += 1
    assert n > 10, n


@pytest.mark.parametrize("closed", [False, True])
def test_perspective_symmetry_on_snapshots(snaps, closed):
    """observe(st, 1) == observe(swap_sides(st), 0) (08 §4 leak test 2) on the snapshot states, counters included."""
    from vgcjax.env.symmetry import swap_sides
    obs_fn = _observe_fn(closed)
    for seed, k, snap, teams in snaps[::3]:
        st = _state(snap, teams)
        a = jax.tree_util.tree_map(np.asarray, obs_fn(st, 1))
        b = jax.tree_util.tree_map(np.asarray, obs_fn(swap_sides(st), 0))
        for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)):
            assert np.array_equal(x, y), (seed, k)
