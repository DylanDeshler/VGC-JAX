"""08 §4: observe() shows only what the PS protocol has shown the player, for the timed-effect counters and the
apparent species. States come from PS snapshots (vgcjax/battle/snapshot.py) of oracle battles between teams built to
set weather / terrain / screens with and without their duration extenders (Heat Rock, Terrain Extender, Light Clay)
and to field Greninja-Bond; the expectations are read off the snapshot's protocol log, never hand-written:

  counters  the turn an effect started is its '-weather' / '-fieldstart' / '-sidestart' line; elapsed = the
            '|upkeep' lines since (each residual phase ends with one, sim/battle.ts runAction 'residual'). While
            elapsed < the condition's base duration (PS data, generated cond_duration) the counter is base - elapsed;
            after that (the extension has shown) PS's true remaining duration.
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


def _check_counters(seed, k, snap, st, ob, p):
    ps = snap["state"]
    eff, _, _ = _protocol_view(ps["log"])
    n = 0
    for key, (cond, elapsed) in eff.items():
        if key == "weather":
            got, ps_dur = int(ob.field[1]), ps["field"]["weatherState"]["duration"]
        elif key == "terrain":
            got, ps_dur = int(ob.field[3]), ps["field"]["terrainState"]["duration"]
        elif key[0] == "side":
            s = key[1]
            ps_dur = ps["sides"][s]["sideConditions"][cond]["duration"]
            got = int(ob.side[0 if s == p else 1, 3 + COND[cond] - ids.SIDE_BASE])
        else:
            continue                                   # pseudo-weathers: constant durationCallbacks (no extender)
        want = _expected_counter(cond, elapsed, ps_dur)
        assert got == want, (seed, k, p, key, cond, elapsed, ps_dur, got, want)
        n += 1
    return n


def test_duration_counters_follow_protocol(snaps):
    """Counters are base - elapsed until the base duration has run out, then PS's true remainder: identical for
    both observers, whatever item the setter holds. The run must include extended and unextended effects."""
    obs_fn = _observe_fn(False)
    n, extended, revealed = 0, set(), 0
    for seed, k, snap, teams in snaps:
        st = _state(snap, teams)
        eff, _, _ = _protocol_view(snap["state"]["log"])
        for p in (0, 1):
            ob = jax.tree_util.tree_map(np.asarray, obs_fn(st, p))
            n += _check_counters(seed, k, snap, st, ob, p)
        for key, (cond, elapsed) in eff.items():
            if key == "weather" and int(st.field.dur_ext[0]) > 0 or key == "terrain" and int(st.field.dur_ext[1]) > 0 \
                    or key[0] == "side" and int(st.sides.side_cond_ext[key[1], COND[cond] - ids.SIDE_BASE]) > 0:
                extended.add(cond)
                revealed += elapsed >= int(BASE[COND[cond]])
    assert n > 50 and len(extended) >= 3 and revealed > 0, (n, extended, revealed)


def test_extension_hidden_until_base_runs_out(snaps):
    """Perturbing the hidden extension (and the true duration with it) changes no counter before the base expires."""
    obs_fn = _observe_fn(False)
    n = 0
    for seed, k, snap, teams in snaps:
        st = _state(snap, teams)
        f, sd = st.field, st.sides
        ext = np.asarray(f.dur_ext)
        side_ext = np.asarray(sd.side_cond_ext)
        dur = np.asarray([f.weather_state[0], f.terrain_state[0]], np.int32)
        sdur = np.asarray(sd.side_cond_state[..., 0], np.int32)
        # elapsed = dur - (base + ext); before expiry flip ext 0 <-> 3 keeping elapsed fixed
        for p in (0, 1):
            base_ob = jax.tree_util.tree_map(np.asarray, obs_fn(st, p))
            for i, c in enumerate((int(f.weather), int(f.terrain))):
                if c <= 0 or dur[i] <= 0:
                    continue
                base = int(BASE[c])
                elapsed = base + ext[i] - dur[i]
                if elapsed >= base:
                    continue
                e2 = 3 - ext[i] if ext[i] in (0, 3) else 0
                ws = [f.weather_state, f.terrain_state][i]
                new = {"dur_ext": f.dur_ext.at[i].set(np.int8(e2)),
                       ["weather_state", "terrain_state"][i]: ws.at[0].set(np.int16(base + e2 - elapsed))}
                ob2 = jax.tree_util.tree_map(np.asarray, obs_fn(st.replace(field=f.replace(**new)), p))
                assert np.array_equal(ob2.field, base_ob.field), (seed, k, i)
                n += 1
            for s in range(2):
                for kk in range(S.NSC):
                    if not (int(sd.side_cond_bits[s]) >> kk) & 1 or sdur[s, kk] <= 0:
                        continue
                    base = int(BASE[ids.SIDE_BASE + kk])
                    elapsed = base + side_ext[s, kk] - sdur[s, kk]
                    if elapsed >= base:
                        continue
                    e2 = 3 - side_ext[s, kk] if side_ext[s, kk] in (0, 3) else 0
                    sd2 = sd.replace(side_cond_ext=sd.side_cond_ext.at[s, kk].set(np.int8(e2)),
                                     side_cond_state=sd.side_cond_state.at[s, kk, 0].set(np.int16(base + e2 - elapsed)))
                    ob2 = jax.tree_util.tree_map(np.asarray, obs_fn(st.replace(sides=sd2), p))
                    assert np.array_equal(ob2.side, base_ob.side), (seed, k, s, kk)
                    n += 1
    assert n > 20, n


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
