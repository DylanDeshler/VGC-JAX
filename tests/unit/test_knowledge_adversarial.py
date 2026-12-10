"""Adversarial tests of train/knowledge.py (the policy's game-knowledge features): where the approximate calc and the
assembled features disagree with PS.

Every expected damage comes from PS: the extended getDamage probe scripts/agent/kn_ps_probe.js (oracle/lib/support.js
`damage` plus knobs for HP, fainted allies, Rage Fist hits, Gravity, Mega Evolution, removed items) and, for effects
getDamage does not apply (Focus Sash, move order), full PS battles through the same probe. Cases that expose a real
bug or blind spot are xfail(strict=True) with the reason; flip them when train/knowledge.py handles the case.
Usage shares quoted in reasons: share of M-D team sheets (data/teams/real_sheets_md_v1.jsonl, scripts/agent/kn_usage.py).
"""
import json
import os
import re
import subprocess

import numpy as np
import pytest

from train import knowledge as KN
from vgcjax.data import ids

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROBE = os.path.join(ROOT, "scripts", "agent", "kn_ps_probe.js")
to_id = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())   # noqa: E731
XF = lambda reason: pytest.mark.xfail(strict=True, reason=reason)   # noqa: E731


def _ps_root():
    r = os.environ.get("PS_ROOT") or os.path.join(ROOT, "oracle", "ps")
    return r if os.path.exists(os.path.join(r, "dist", "sim", "index.js")) else None


needs_ps = pytest.mark.skipif(_ps_root() is None, reason="PS build not found (set PS_ROOT / NODE_PATH)")


def ps_probe(req):
    env = dict(os.environ, PS_ROOT=_ps_root())
    out = subprocess.run(["node", PROBE], input=json.dumps(req), capture_output=True, text=True, env=env, cwd=ROOT,
                         timeout=300)
    assert out.returncode == 0, out.stderr[-3000:]
    return json.loads(out.stdout)


def S(species, item="", ability="", moves="Protect", nature="Serious", sp="", gender="M"):
    """A packed PS set at Lv50 (SP in the EV slots: hp, atk, def, spa, spd, spe)."""
    return f"{species}||{item}|{ability}|{moves}|{nature}|{sp}|{gender}|||50|"


FILLER = S("Snorlax", "", "Gluttony", "Tackle", "Hardy")


# ------------------------------------------------------------------ our calc on the same sets
def _mon(packed):
    f = packed.split("|")
    sp = to_id(f[0])
    s = ids.SPECIES.index(sp)
    sp6 = np.array(([int(x or 0) for x in f[6].split(",")] + [0] * 6)[:6], np.float32)
    nat = ids.NATURES.index(to_id(f[5]))
    hp, st = KN._stats(np.asarray(KN._T["species_base_stats"][s]), sp6, np.asarray(nat))
    it = ids.ITEMS.index(to_id(f[2])) if f[2] else 0
    ab = ids.ABILITIES.index(to_id(f[3])) if f[3] else 0
    return KN._T["species_types"][s].astype(np.int32), np.asarray(st), it, ab, float(hp)


BOOST_KEYS = ("atk", "def", "spa", "spd", "spe", "accuracy", "evasion")
WEATHER = {None: 0, "sunnyday": ids.COND_SUNNYDAY, "raindance": ids.COND_RAINDANCE, "sandstorm": ids.COND_SANDSTORM,
           "snowscape": ids.COND_SNOWSCAPE}


STATUS = {None: 0, "brn": ids.COND_BRN, "par": ids.COND_PAR, "psn": ids.COND_PSN, "tox": ids.COND_TOX,
          "slp": ids.COND_SLP}
TERRAIN = {None: 0, "electricterrain": ids.COND_ELECTRICTERRAIN, "grassyterrain": ids.COND_GRASSYTERRAIN,
           "psychicterrain": ids.COND_PSYCHICTERRAIN, "mistyterrain": ids.COND_MISTYTERRAIN}


def ours(c):
    """(lo, hi) in HP points and immune, for one probe case: our calc gets what an observation shows of the case's
    board (weather, terrain, Gravity, statuses, HP, the fainted count, Smack Down, Fairy Aura on the field); hidden
    state (Rage Fist's hit count) never reaches it."""
    at, ast, ait, aab, _ = _mon(c["attacker"])
    dt, dst, dit, dab, dhp = _mon(c["defender"])
    if c.get("megaAtk") or c.get("megaDef"):
        raise ValueError("give the Mega forme as the species instead")
    if c.get("defNoItem"):
        dit = 0
    b7 = lambda d: np.array([(d or {}).get(k, 0) for k in BOOST_KEYS], np.float32)   # noqa: E731
    sc = c.get("sideConditions", {}).get("p2", [])
    sp = lambda f: ids.SPECIES.index(to_id(f.split("|")[0]))   # noqa: E731
    grav = "gravity" in c.get("pseudo", [])
    smack = "smackdown" in c.get("defVolatiles", [])
    aura = ids.ABILITIES.index("fairyaura") in (aab, dab)
    lo, hi, imm = KN.damage(np.asarray(ids.MOVES.index(c["move"])), at, ast, b7(c.get("atkBoosts")), ait, aab,
                            c.get("atkStatus") == "brn", dt, dst, b7(c.get("defBoosts")), dit, dab, dhp,
                            c.get("defHP", 1.0), WEATHER[c.get("weather")],
                            ("reflect" in sc) or ("auroraveil" in sc), ("lightscreen" in sc) or ("auroraveil" in sc),
                            2 if c.get("spread") else 1, terrain=TERRAIN[c.get("terrain")], gravity=grav,
                            a_hp_frac=c.get("atkHP", 1.0), a_fainted=c.get("atkFainted", 0),
                            a_status=STATUS[c.get("atkStatus")], d_status=STATUS[c.get("defStatus")],
                            a_species=sp(c["attacker"]), d_species=sp(c["defender"]),
                            d_grounded=KN.grounded(dt, dab, dit, grav, smack) if smack else None, fairy_aura=aura)
    return float(lo) * dhp, float(hi) * dhp, bool(imm), dhp


def C(att, dfn, move, **kw):
    return dict(attacker=att, defender=dfn, move=move, filler=FILLER, **kw)


# common targets
INCIN = S("Incineroar", "Sitrus Berry", "Blaze", "Fake Out", "Careful", "32,,2,,32,")
GARCHOMP = S("Garchomp", "Life Orb", "Rough Skin", "Earthquake", "Jolly", "2,32,,,,32")
HEATRAN = S("Heatran", "Leftovers", "Flame Body", "Protect", "Modest", "32,,2,32,,")
SNORLAX = S("Snorlax", "Leftovers", "Thick Fat", "Protect", "Careful", "32,,16,,16,")
RILLA = S("Rillaboom", "Assault Vest", "Overgrow", "Wood Hammer", "Adamant", "30,25,,,3,8")
BASCU = S("Basculegion", "Life Orb", "Swift Swim", "Wave Crash", "Adamant", ",32,2,,,32")
GENGAR = S("Gengar", "Focus Sash", "Cursed Body", "Protect", "Timid", "2,,,32,,32")
ROTOM = S("Rotom-Wash", "Sitrus Berry", "Levitate", "Protect", "Bold", "32,,32,,2,")
TTAR = S("Tyranitar", "Leftovers", "Unnerve", "Protect", "Careful", "32,,2,,32,")
NINE = S("Ninetales-Alola", "Light Clay", "Snow Cloak", "Protect", "Timid", "2,,,32,,32")
SALA_MEGA = S("Salamence-Mega", "Salamencite", "Aerilate", "Protect", "Jolly", "2,32,,,,32")

# (id, case, the finding the case was written for, or None for a control). Every finding except those in OPEN is
# fixed in train/knowledge.py and now passes; OPEN ones stay strict xfails with that reason.
CALC_CASES = [
    # --- controls: modifiers the calc claims to handle
    ("ctrl_bodypress_def_boost", C(S("Corviknight", "Leftovers", "Pressure", "Body Press", "Impish", "32,,32,,2,"),
                                   INCIN, "bodypress", atkBoosts={"def": 2}), None),
    ("ctrl_foulplay_boosted_target", C(S("Grimmsnarl", "Light Clay", "Prankster", "Foul Play", "Careful", "32,,2,,32,"),
                                       GARCHOMP, "foulplay", defBoosts={"atk": 2}), None),
    ("ctrl_guts_burn", C(S("Conkeldurr", "Flame Orb", "Guts", "Mach Punch", "Adamant", "32,32,,,2,"), INCIN,
                         "machpunch", atkStatus="brn"), None),
    ("ctrl_burn_halves", C(GARCHOMP, INCIN, "earthquake", atkStatus="brn"), None),
    ("ctrl_multiscale_full", C(GARCHOMP, S("Dragonite", "Leftovers", "Multiscale", "Protect", "Careful", "32,,,,32,"),
                               "dragonclaw"), None),
    ("ctrl_spread_lightscreen", C(S("Charizard", "Choice Specs", "Blaze", "Heat Wave", "Timid", ",,,32,2,32"), RILLA,
                                  "heatwave", spread=True, sideConditions={"p2": ["lightscreen"]}), None),
    ("ctrl_sun_fire", C(S("Charizard", "Choice Specs", "Blaze", "Heat Wave", "Timid", ",,,32,2,32"), INCIN,
                        "heatwave", weather="sunnyday"), None),
    ("ctrl_adaptability", C(BASCU.replace("Swift Swim", "Adaptability"), INCIN, "wavecrash"), None),
    ("ctrl_knockoff_item", C(S("Incineroar", "", "Blaze", "Knock Off", "Adamant", "32,32,,,2,"), GARCHOMP, "knockoff"),
     None),
    # --- variable / fixed damage
    ("seismictoss_fixed", C(S("Snorlax", "", "Thick Fat", "Seismic Toss", "Careful"), GARCHOMP, "seismictoss"),
     "fixed damage (move_fixed_damage -1 = level 50) reads 0: no damage, P(KO) 0"),
    ("superfang_half", C(S("Snorlax", "", "Thick Fat", "Super Fang", "Adamant"), SNORLAX, "superfang"),
     "Super Fang (half current HP) reads 0 (bp 0 in the table)"),
    ("lastrespects_2fainted", C(BASCU.replace("Swift Swim", "Adaptability"), INCIN, "lastrespects", atkFainted=2),
     "Last Respects reads base 50, ignores +50 per fainted ally (29.8% of teams; Basculegion's main nuke)"),
    ("ragefist_3hits", C(S("Annihilape", "Leftovers", "Defiant", "Rage Fist", "Adamant", "32,32,,,2,"), INCIN,
                         "ragefist", timesAttacked=3), "Rage Fist reads base 50, ignores +50 per hit taken"),
    ("eruption_third_hp", C(S("Typhlosion-Hisui", "Choice Scarf", "Blaze", "Eruption", "Timid", ",,,32,2,32"), RILLA,
                            "eruption", atkHP=0.33),
     "Eruption / Water Spout read 150 at any HP (no attacker-HP input): x3 overestimate at 1/3 HP"),
    ("dragonenergy_half_hp", C(S("Regidrago", "Choice Specs", "Dragon's Maw", "Dragon Energy", "Modest", "32,,,32,2,"),
                               GARCHOMP, "dragonenergy", atkHP=0.5),
     "Dragon Energy reads 150 at any HP (Regidrago 18.2% of teams), plus Dragon's Maw x1.5 missing"),
    ("lowkick_heavy", C(S("Sneasler", "White Herb", "Unburden", "Low Kick", "Jolly", "2,32,,,,32"), SNORLAX, "lowkick"),
     "weight-based moves (Low Kick 8.2%, Heavy Slam 3.4%, Grass Knot) read bp 0: no damage at all"),
    ("heavyslam", C(S("Archaludon", "Leftovers", "Stamina", "Heavy Slam", "Adamant", "32,32,,,2,"), GENGAR,
                    "heavyslam"), "weight-ratio Heavy Slam reads bp 0"),
    ("hardpress_full", C(S("Archaludon", "Leftovers", "Stamina", "Hard Press", "Adamant", "32,32,,,2,"), INCIN,
                         "hardpress"), "Hard Press (100 x target HP fraction) reads bp 0"),
    ("facade_burned", C(S("Zangoose", "Flame Orb", "Immunity", "Facade", "Adamant", "32,32,,,2,"), INCIN, "facade",
                        atkStatus="brn"),
     "Facade: burned / poisoned / paralysed doubles bp and ignores the burn halving; ours halves 70"),
    ("weatherball_sun", C(S("Venusaur", "Life Orb", "Chlorophyll", "Weather Ball", "Modest", ",,,32,2,32"), INCIN,
                          "weatherball", weather="sunnyday"),
     "Weather Ball in sun / rain / sand / snow: type and 100 bp (18.0% of teams); ours Normal 50"),
    ("weatherball_rain_vs_heatran", C(S("Pelipper", "Choice Specs", "Drizzle", "Weather Ball", "Modest", ",,,32,2,"),
                                      HEATRAN, "weatherball", weather="raindance"),
     "Weather Ball in rain is Water 100 (Pelipper teams): ours Normal 50 into a Steel resist"),
    # --- -ate / type-changing abilities and attacking abilities
    ("liquidvoice_hypervoice", C(S("Primarina", "Choice Specs", "Liquid Voice", "Hyper Voice", "Modest", "32,,,32,2,"),
                                 HEATRAN, "hypervoice"),
     "Liquid Voice makes sound moves Water (20.5% of teams): ours keeps Normal, so Hyper Voice into Heatran reads "
     "resisted instead of super effective"),
    ("pixilate_hypervoice", C(S("Sylveon", "Choice Specs", "Pixilate", "Hyper Voice", "Modest", "32,,,32,2,"),
                              GARCHOMP, "hypervoice"), "Pixilate (6.1%): Normal -> Fairy x1.2 missing"),
    ("aerilate_mega_salamence", C(SALA_MEGA, RILLA, "doubleedge"),
     "Mega Salamence's Aerilate (Salamencite 20.6%): Normal -> Flying x1.2 missing"),
    ("fairyaura_mega_floette", C(S("Floette-Mega", "Floettite", "Fairy Aura", "Moonblast", "Modest", "32,,,32,2,"),
                                 GARCHOMP, "moonblast"),
     "Mega Floette's Fairy Aura (Floettite 20.0%) x1.33 Fairy (also boosts the opponent's Fairy moves) missing"),
    ("dragonsmaw", C(S("Regidrago", "Choice Specs", "Dragon's Maw", "Dragon Pulse", "Modest", "32,,,32,2,"), GARCHOMP,
                     "dragonpulse"), "Dragon's Maw x1.5 Dragon (18.2% of teams) missing"),
    ("transistor", C(S("Regieleki", "Life Orb", "Transistor", "Thunderbolt", "Timid", ",,,32,2,32"), BASCU,
                     "thunderbolt"), "Transistor x1.3 Electric (16.5% of teams) missing"),
    ("technician", C(S("Scizor", "Life Orb", "Technician", "Bullet Punch", "Adamant", "32,32,,,2,"), NINE,
                     "bulletpunch"), "Technician x1.5 for bp <= 60 missing"),
    ("toughclaws_mega_metagross", C(S("Metagross-Mega", "Metagrossite", "Tough Claws", "Iron Head", "Jolly",
                                      "2,32,,,,32"), NINE, "ironhead"),
     "Tough Claws x1.3 contact (Mega Metagross / Mega Golisopod) missing"),
    ("sheerforce_mega_camerupt", C(S("Camerupt-Mega", "Cameruptite", "Sheer Force", "Earth Power", "Quiet",
                                     "32,,,32,2,"), HEATRAN, "earthpower"),
     "Sheer Force x1.3 (Mega Camerupt, Cameruptite 3.5%) missing"),
    ("sharpness", C(S("Gallade", "Life Orb", "Sharpness", "Sacred Sword", "Jolly", "2,32,,,,32"), INCIN, "sacredsword"),
     "Sharpness x1.5 slicing moves missing"),
    ("punkrock", C(S("Toxtricity", "Choice Specs", "Punk Rock", "Boomburst", "Modest", ",,,32,2,32"), INCIN,
                   "boomburst"), "Punk Rock x1.3 sound missing"),
    ("flowertrick_willcrit", C(S("Meowscarada", "Life Orb", "Overgrow", "Flower Trick", "Jolly", "2,32,,,,32"), BASCU,
                               "flowertrick"), "always-crit moves (move_will_crit) read as non-crits (x1.5 missing)"),
    # --- weather / terrain defensive and offensive modifiers
    ("sand_spd_rock", C(S("Primarina", "Choice Specs", "Torrent", "Moonblast", "Modest", "32,,,32,2,"), TTAR,
                        "moonblast", weather="sandstorm"),
     "Sandstorm x1.5 SpD for Rock types (Tyranitar sand 4.8%) missing"),
    ("snow_def_ice", C(GARCHOMP, NINE, "stoneedge", weather="snowscape"),
     "Snow x1.5 Def for Ice types (Snow Warning 5.8%, incl. Mega Froslass' Snow Warning) missing"),
    ("grassy_terrain_grass_boost", C(RILLA, BASCU, "woodhammer", terrain="grassyterrain"),
     "terrain is not an input: Grassy Terrain x1.3 Grass for grounded attackers (Grassy Surge 59.7% of teams, Wood "
     "Hammer / Grassy Glide) missing"),
    ("grassy_terrain_halves_eq", C(GARCHOMP, INCIN, "earthquake", terrain="grassyterrain", spread=True),
     "Grassy Terrain halves Earthquake / Bulldoze into grounded targets (Earthquake 10.7%; Grassy Surge 59.7%)"),
    ("psychic_terrain_expandingforce", C(S("Indeedee-F", "Psychic Seed", "Psychic Surge", "Expanding Force", "Modest",
                                           "32,,,32,2,"), RILLA, "expandingforce", terrain="psychicterrain"),
     "Psychic Terrain: x1.3 Psychic and Expanding Force x1.5 (Psychic Surge 6.8%, Expanding Force 5.6%) missing"),
    ("electric_terrain_risingvoltage", C(S("Raichu-Mega-X", "Raichunite X", "Electric Surge", "Rising Voltage",
                                           "Modest", ",,,32,2,32"), BASCU, "risingvoltage",
                                         terrain="electricterrain"),
     "Electric Terrain x1.3 Electric and Rising Voltage x2 missing"),
    # --- immunity / effectiveness overrides
    ("freezedry_water", C(NINE.replace("Light Clay", "Choice Specs"), BASCU, "freezedry"),
     "Freeze-Dry is super effective on Water: ours reads resisted (x4 off on Water)"),
    ("scrappy_vs_ghost", C(S("Kangaskhan", "Silk Scarf", "Scrappy", "Double-Edge", "Adamant", "32,32,,,2,"), GENGAR,
                           "doubleedge"), "Scrappy hits Ghosts with Normal / Fighting: ours reads immune"),
    ("gravity_grounds_levitate", C(GARCHOMP, ROTOM, "earthquake", pseudo=["gravity"]),
     "Gravity grounds Levitate / Flying: pseudo-weather is not an input, reads immune"),
    ("airballoon_immune", C(GARCHOMP, S("Heatran", "Air Balloon", "Flame Body", "Protect", "Modest", "32,,2,32,,"),
                            "earthquake"), "Air Balloon Ground immunity missing (1.0% of teams): ours shows x4 damage"),
    ("moldbreaker_vs_levitate", C(S("Excadrill", "Life Orb", "Mold Breaker", "High Horsepower", "Jolly", "2,32,,,,32"),
                                  ROTOM, "highhorsepower"),
     "Mold Breaker ignores Levitate / immunity abilities: ours reads immune"),
    ("smackdown_grounds_flyer", C(GARCHOMP, S("Charizard", "Life Orb", "Blaze", "Protect", "Timid", ",,,32,2,32"),
                                  "earthquake", defVolatiles=["smackdown"]),
     "a Smacked-Down Flying type is hit by Ground (volatile not observed): reads immune"),
    # --- defender-side
    ("unaware_ignores_boosts", C(GARCHOMP, S("Dondozo", "Leftovers", "Unaware", "Protect", "Impish", "32,,32,,2,"),
                                 "dragonclaw", atkBoosts={"atk": 2}),
     "Unaware ignores the attacker's boosts (Dondozo, Unaware 4.4%): ours applies +2"),
    ("knockoff_vs_megastone", C(S("Incineroar", "", "Blaze", "Knock Off", "Adamant", "32,32,,,2,"), SALA_MEGA,
                                "knockoff"),
     "Knock Off gets no x1.5 against a Mega Stone holder (can't be removed; Mega stones on ~6 of the top-45 items)"),
    ("psyshock_vs_assaultvest", C(S("Latios", "Choice Specs", "Levitate", "Psyshock", "Timid", ",,,32,2,32"), RILLA,
                                  "psyshock"),
     "Psyshock hits Def, which Assault Vest does not boost; ours applies AV's x1.5 to the special category "
     "(AV 50.8% of teams)"),
]


@pytest.fixture(scope="module")
def calc_ps():
    if _ps_root() is None:
        pytest.skip("PS build not found")
    req = []
    for _, c, _ in CALC_CASES:
        req += [dict(c, roll=0), dict(c, roll=15)]
    got = ps_probe({"mode": "damage", "cases": req})
    return {name: (got[2 * i], got[2 * i + 1]) for i, (name, _, _) in enumerate(CALC_CASES)}


OPEN = {"ragefist_3hits": "Rage Fist's hit count (timesAttacked) is not in the observation: reads base 50"}


def _calc_params():
    for name, c, _ in CALC_CASES:
        yield pytest.param(name, c, id=name, marks=[XF(OPEN[name])] if name in OPEN else [])


@needs_ps
@pytest.mark.parametrize("name,case", list(_calc_params()))
def test_calc_vs_ps(name, case, calc_ps):
    mx, mn = calc_ps[name]
    lo, hi, imm, dhp = ours(case)
    assert mx["maxhp"] == int(dhp), (mx["maxhp"], dhp)
    ps_hi = mx["dmg"] or 0
    assert imm == (ps_hi == 0), f"immune: ours {imm} PS dmg {ps_hi} (PS move type {mx['type']})"
    if ps_hi:
        assert abs(hi / ps_hi - 1) < 0.05 or abs(hi - ps_hi) <= 1, f"max roll ours {hi:.1f} PS {ps_hi}"
        assert abs(lo / (mn["dmg"] or 1) - 1) < 0.06 or abs(lo - mn["dmg"]) <= 1, f"min roll ours {lo:.1f} PS {mn['dmg']}"


@needs_ps
def test_corpus_accuracy_without_ability_filter():
    """test_knowledge.py measures accuracy after skipping exactly the abilities the calc lacks (Liquid Voice,
    Transistor, Dragon's Maw, -ate, Technician ...) plus multi-hit / fixed-damage moves. On real M-D pairs with only
    board-changing switch-ins skipped (scripts/agent/kn_corpus_unfiltered.py), PS's terrain from Grassy Surge
    included, the share within 5% drops from ~97.7% to ~80%."""
    import sys
    sys.path.insert(0, os.path.join(ROOT, "scripts", "agent"))
    import kn_corpus_unfiltered as U
    cs = U.cases(400, 7)
    got = ps_probe({"mode": "damage", "cases": [dict(c, roll=0) for c in cs]})
    ok = []
    for c, g in zip(cs, got):
        _, hi, imm, _ = ours(c)
        hi /= KN.MULTIHIT[ids.MOVES.index(c["move"])]
        ps = g["dmg"] or 0
        ok.append((ps == 0) == imm and (ps == 0 or abs(hi / ps - 1) < 0.05))
    share = float(np.mean(ok))
    assert share > 0.6                                             # harness sanity
    assert_finding(share > 0.95, f"only {share:.1%} of unfiltered corpus cases within 5% of PS (immunity included)")


# ------------------------------------------------------------------ feature assembly: synthetic observations
def _ids_of(packed):
    f = packed.split("|")
    mv = [ids.MOVES.index(to_id(x)) for x in f[4].split(",") if x] + [0] * 4
    return dict(species=ids.SPECIES.index(to_id(f[0])), item=ids.ITEMS.index(to_id(f[2])) if f[2] else 0,
                ability=ids.ABILITIES.index(to_id(f[3])) if f[3] else 0, nature=ids.NATURES.index(to_id(f[5])),
                moves=mv[:4], sp6=([int(x or 0) for x in f[6].split(",")] + [0] * 6)[:6])


def make_obs(own, opp, weather=0, trick_room=False, tailwind=(False, False), terrain=0):
    """An observation in player 0's frame. own / opp: lists of dicts {set: packed, pos: 0 | 1 | -1, hp: fraction (own)
    / pct: public % (opp), status, boosts {stat: n}, item: row item override (own: the current item; opp: the row's
    public item), fainted}. Own stats / max HP come from PS (oracle stats). The opponent's sheet rows show the set
    (open-sheet style: item / ability / moves known)."""
    import jax.numpy as jnp
    from vgcjax.battle import state as ST
    from vgcjax.env import obs as OB
    Obs = OB.Obs
    st = ps_probe({"mode": "stats", "sets": [o["set"] for o in own]})
    sheet = np.zeros((2, 6, 12), np.int32)
    ownv = np.zeros((6, 18), np.int32)
    mon = np.zeros((2, 4, 22), np.int32)
    b7 = lambda d: [(d or {}).get(k, 0) for k in BOOST_KEYS]   # noqa: E731
    for s, side in enumerate((own, opp)):
        for b, o in enumerate(side):
            d = _ids_of(o["set"])
            pos = o.get("pos", -1)
            sheet[s, b, :9] = [d["species"], d["item"], d["ability"], d["nature"] if s == 0 else 0, 0, *d["moves"]]
            sheet[s, b, 9:12] = [1, 1, 63]
            fainted = int(o.get("fainted", False))
            if s == 0:
                maxhp = st[b]["maxhp"]
                stats = [st[b]["storedStats"][k] for k in ("atk", "def", "spa", "spd", "spe")]
                hp = 0 if fainted else max(1, int(maxhp * o.get("hp", 1.0)))
                ownv[b, :5], ownv[b, 5:11], ownv[b, 11:13], ownv[b, 17] = stats, d["sp6"], (hp, maxhp), pos
            else:
                hp, maxhp = (0 if fainted else o.get("pct", 100)), 100
            item = o.get("item", d["item"])
            mon[s, b] = [1, b, pos, hp, 0, maxhp, o.get("status", 0), fainted, d["species"], item, d["ability"], 0, 1,
                         *b7(o.get("boosts")), 0, int(pos >= 0)]
    field = np.zeros(4 + 2 * ST.NPW, np.int32)
    field[0] = weather
    field[2] = terrain
    field[4 + ids.COND_TRICKROOM - ids.PW_BASE] = int(trick_room)
    side = np.zeros((2, 3 + ST.NSC), np.int32)
    for s in range(2):
        side[s, KN.SIDE(ids.COND_TAILWIND)] = 3 * int(tailwind[s])
    i16 = lambda x: jnp.asarray(x, jnp.int16)   # noqa: E731
    return Obs(meta=i16(np.zeros(8)), field=i16(field), side=i16(side), sheet=i16(sheet), own=i16(ownv), mon=i16(mon),
               events=i16(np.zeros((16, 8))), vol=i16(np.zeros((2, 4, OB.NVOL))), masks_slot=jnp.zeros((2, 29), bool),
               masks_pair=jnp.zeros((29, 29), bool), masks_preview=jnp.zeros(360, bool))


def make_bel(skels, sp_mean=None, K=4):
    """skels[sheet idx] = [(p, packed set whose item / ability / nature / moves form the skeleton), ...]."""
    import jax.numpy as jnp
    from train.belief_obs import BeliefObs
    p, item, ab, nat, mv = (np.zeros((6, K), np.float32), np.zeros((6, K), np.int32), np.zeros((6, K), np.int32),
                            np.zeros((6, K), np.int32), np.zeros((6, K, 4), np.int32))
    for i, lst in enumerate(skels):
        for k, (pk, packed) in enumerate(lst):
            d = _ids_of(packed)
            p[i, k], item[i, k], ab[i, k], nat[i, k], mv[i, k] = pk, d["item"], d["ability"], d["nature"], d["moves"]
    spm = np.zeros((6, 6), np.float32) if sp_mean is None else np.asarray(sp_mean, np.float32)
    return BeliefObs(p=jnp.asarray(p), item=jnp.asarray(item, jnp.int16), ability=jnp.asarray(ab, jnp.int16),
                     nature=jnp.asarray(nat, jnp.int16), moves=jnp.asarray(mv, jnp.int16), sp_mean=jnp.asarray(spm),
                     sp_std=jnp.zeros((6, 6)), flags=jnp.zeros((6, 3)))


def kn(obs, bel=None):
    k = KN.knowledge(obs, bel)
    return np.asarray(k.move), np.asarray(k.own), np.asarray(k.opp)


def battle(p1, p2, turns):
    """Plays team preview then `turns` ([[p1 choice, p2 choice], ...]) in PS; returns the probe's battle answer."""
    n1, n2 = len(p1.split("]")), len(p2.split("]"))
    pre = [["team " + "".join(str(i + 1) for i in range(n1)), "team " + "".join(str(i + 1) for i in range(n2))]]
    return ps_probe({"mode": "battle", "p1": p1, "p2": p2, "choices": pre + turns})


def first(order, a, b):
    """True if the mon labelled a moved before b in PS's log of the last turn."""
    names = [x.split(":")[0] for x in order]
    assert a in names and b in names, order
    return names.index(a) < names.index(b)


TANK = S("Snorlax", "Leftovers", "Gluttony", "Double-Edge", "Careful", "32,,32,,32,")      # filler that survives a turn
# the opponent with bel=None: SP 0 and nature id 0 in our calc
ELEKI = S("Regieleki", "Magnet", "Transistor", "Thunderbolt,Protect", "Adamant", "")


@needs_ps
def test_priority_fake_out_moves_first():
    """PS: Fake Out (+3) from a slow Incineroar moves before a fast Regieleki."""
    p1 = "]".join([S("Incineroar", "Sitrus Berry", "Blaze", "Fake Out,Flare Blitz", "Careful", "32,,2,,32,"), TANK])
    p2 = "]".join([ELEKI, TANK])
    r = battle(p1, p2, [["move 1 2, move 1 2", "move 1 2, move 1 2"]])
    assert first(r["order"], "p1a", "p2a")
    obs = make_obs([dict(set=p1.split("]")[0], pos=0), dict(set=TANK, pos=1)],
                   [dict(set=ELEKI, pos=0), dict(set=TANK, pos=1)])
    mv, _, _ = kn(obs)
    assert mv[0, 1, 0, 3] == 0.0          # Flare Blitz: slower, consistent with PS's speed order (control)
    assert_finding(mv[0, 0, 0, 3] == 1.0,
                    "P(user moves first) ignores move priority: same value for every move of a mon (Fake Out 78.3%, "
                    f"Grassy Glide 59.6%, Aqua Jet 30.2%, Sucker Punch 17.4%; Prankster 26.1%): ours {mv[0, 0, 0, 3]}")


def assert_finding(ok, reason):
    """A fixed finding: a plain assert carrying the original reason."""
    assert ok, reason


@needs_ps
def test_trick_room_flips_order():
    """Control. PS: under Trick Room a 0-Speed Snorlax moves before Regieleki."""
    snor = S("Snorlax", "Leftovers", "Thick Fat", "Yawn,Trick Room", "Brave", "32,32,,,,")      # Yawn: Eleki survives
    p1, p2 = "]".join([snor, TANK]), "]".join([ELEKI, TANK])
    r = battle(p1, p2, [["move 2, move 1 2", "move 1 2, move 1 2"], ["move 1 1, move 1 2", "move 1 2, move 1 2"]])
    assert first(r["order"], "p1a", "p2a")
    obs = make_obs([dict(set=snor, pos=0), dict(set=TANK, pos=1)], [dict(set=ELEKI, pos=0), dict(set=TANK, pos=1)],
                   trick_room=True)
    mv, own, _ = kn(obs)
    assert mv[0, 0, 0, 3] == 1.0 and own[0, 2] == 0.0
    mv2, _, _ = kn(make_obs([dict(set=snor, pos=0), dict(set=TANK, pos=1)],
                            [dict(set=ELEKI, pos=0), dict(set=TANK, pos=1)]))
    assert mv2[0, 0, 0, 3] == 0.0


@needs_ps
def test_psychic_terrain_blocks_priority():
    """PS: in Psychic Terrain, Fake Out into a grounded Regieleki fails; ours reads it immune with no damage, while
    Flare Blitz still lands."""
    inc = S("Incineroar", "Sitrus Berry", "Blaze", "Fake Out,Flare Blitz", "Careful", "32,,2,,32,")
    indee = S("Indeedee-F", "Psychic Seed", "Psychic Surge", "Follow Me", "Bold", "32,,32,,2,")
    p1, p2 = "]".join([inc, TANK]), "]".join([ELEKI, indee])
    r = battle(p1, p2, [["move 1 1, move 1 2", "move 1 2, move 1"]])
    assert any("Psychic Terrain" in ln and "-activate" in ln and "p2a" in ln for ln in r["log"]), r["log"]
    obs = make_obs([dict(set=inc, pos=0), dict(set=TANK, pos=1)], [dict(set=ELEKI, pos=0), dict(set=indee, pos=1)],
                   terrain=ids.COND_PSYCHICTERRAIN)
    mv, _, _ = kn(obs)
    assert mv[0, 0, 0, 0] == 0.0 and mv[0, 0, 0, 2] == 1.0 and mv[0, 1, 0, 0] > 0


@needs_ps
def test_armor_tail_blocks_priority_on_its_side():
    """PS: Farigiraf's Armor Tail stops Fake Out into its partner (16.1% of teams carry it)."""
    inc = S("Incineroar", "Sitrus Berry", "Blaze", "Fake Out,Flare Blitz", "Careful", "32,,2,,32,")
    fari = S("Farigiraf", "Sitrus Berry", "Armor Tail", "Psychic,Trick Room", "Quiet", "32,,2,32,,")
    p1, p2 = "]".join([inc, TANK]), "]".join([ELEKI, fari])
    r = battle(p1, p2, [["move 1 1, move 1 2", "move 1 2, move 1 1"]])
    assert any("Armor Tail" in ln for ln in r["log"]), r["log"]
    obs = make_obs([dict(set=inc, pos=0), dict(set=TANK, pos=1)], [dict(set=ELEKI, pos=0), dict(set=fari, pos=1)])
    mv, _, _ = kn(obs)
    assert mv[0, 0, 0, 0] == 0.0 and mv[0, 0, 0, 2] == 1.0          # into the partner: blocked
    assert mv[0, 0, 1, 0] == 0.0 and mv[0, 0, 1, 2] == 1.0          # into Farigiraf itself
    assert mv[0, 1, 0, 0] > 0


@needs_ps
def test_grassy_glide_priority_and_foe_priority():
    """PS: in Grassy Terrain Grassy Glide (+1) from a slow Rillaboom moves before Regieleki; and a slow foe's Aqua
    Jet (its only attack) moves before my faster Garchomp, so P(foe first) on my mon is 1."""
    rilla = S("Rillaboom", "Assault Vest", "Grassy Surge", "Grassy Glide,Wood Hammer", "Adamant", "30,25,,,3,")
    p1, p2 = "]".join([rilla, TANK]), "]".join([ELEKI, TANK])
    r = battle(p1, p2, [["move 1 1, move 1 2", "move 1 2, move 1 2"]])
    assert first(r["order"], "p1a", "p2a")
    obs = make_obs([dict(set=rilla, pos=0), dict(set=TANK, pos=1)], [dict(set=ELEKI, pos=0), dict(set=TANK, pos=1)],
                   terrain=ids.COND_GRASSYTERRAIN)
    mv, _, _ = kn(obs)
    assert mv[0, 0, 0, 3] == 1.0 and mv[0, 1, 0, 3] == 0.0
    chomp = S("Garchomp", "Life Orb", "Rough Skin", "Dragon Claw", "Jolly", "2,32,,,,32")
    bascu = S("Basculegion", "Life Orb", "Adaptability", "Aqua Jet,Protect", "Adamant", "")
    r = battle("]".join([chomp, TANK]), "]".join([bascu, TANK]), [["move 1 1, move 1 2", "move 1 1, move 1 2"]])
    assert first(r["order"], "p2a", "p1a")
    _, own, _ = kn(make_obs([dict(set=chomp, pos=0), dict(set=TANK, pos=1)],
                            [dict(set=bascu, pos=0), dict(set=TANK, pos=1)]))
    assert own[0, 2] == 1.0 and own[0, 8] == 0.0


@needs_ps
def test_unburden_after_white_herb():
    """PS: after White Herb is used (Close Combat's drops), Unburden doubles Sneasler's Speed and it outspeeds
    Regieleki, which outsped it the turn before."""
    snea = S("Sneasler", "White Herb", "Unburden", "Close Combat,Dire Claw", "Jolly", "2,32,,,,32")
    p1, p2 = "]".join([snea, TANK]), "]".join([ELEKI, TANK])
    r = battle(p1, p2, [["move 1 2, move 1 2", "move 1 2, move 1 2"]])
    assert first(r["order"], "p2a", "p1a")
    r = battle(p1, p2, [["move 1 2, move 1 2", "move 1 2, move 1 2"], ["move 2 1, move 1 2", "move 1 2, move 1 2"]])
    assert first(r["order"], "p1a", "p2a")
    obs = make_obs([dict(set=snea, pos=0, item=0), dict(set=TANK, pos=1)],
                   [dict(set=ELEKI, pos=0), dict(set=TANK, pos=1)])
    mv, _, _ = kn(obs)
    assert_finding(mv[0, 1, 0, 3] == 1.0,
                    "Unburden (39.0% of teams; Sneasler + White Herb / Focus Sash) speed x2 after the item is gone is "
                    "not modelled (the sheet item vs the row item 0 shows it): P(first) reads 0")


@needs_ps
def test_chlorophyll_in_sun():
    """PS: in sun, Chlorophyll Venusaur outspeeds Regieleki."""
    venu = S("Venusaur", "Life Orb", "Chlorophyll", "Giga Drain,Sludge Bomb", "Timid", ",,,32,2,32")
    zard = S("Charizard-Mega-Y", "Charizardite Y", "Drought", "Heat Wave", "Timid", ",,,32,2,32")
    p1, p2 = "]".join([venu, zard]), "]".join([ELEKI, TANK])
    r = battle(p1, p2, [["move 1 2, move 1", "move 1 2, move 1 2"]])
    assert first(r["order"], "p1a", "p2a")
    obs = make_obs([dict(set=venu, pos=0), dict(set=zard, pos=1)], [dict(set=ELEKI, pos=0), dict(set=TANK, pos=1)],
                   weather=ids.COND_SUNNYDAY)
    mv, _, _ = kn(obs)
    assert_finding(mv[0, 0, 0, 3] == 1.0,
                    "weather speed abilities (Chlorophyll 3.1%, Sand Rush 3.8%, Swift Swim 2.4%) not modelled")


@needs_ps
def test_focus_sash_blocks_ohko():
    """PS: a full-HP Focus Sash Heatran survives Garchomp's High Horsepower at 1 HP (without the Sash it faints).
    Focus Sash is on 66.4% of M-D teams."""
    chomp = S("Garchomp", "Choice Band", "Rough Skin", "High Horsepower", "Jolly", "2,32,,,,32")
    sash = S("Heatran", "Focus Sash", "Flame Body", "Flash Cannon", "Modest", "")
    lefties = sash.replace("Focus Sash", "Leftovers")
    r = battle("]".join([chomp, TANK]), "]".join([sash, TANK]), [["move 1 1, move 1 2", "move 1 2, move 1 2"]])
    assert r["hp"]["p2a"][0] == 1
    r = battle("]".join([chomp, TANK]), "]".join([lefties, TANK]), [["move 1 1, move 1 2", "move 1 2, move 1 2"]])
    assert "p2a" not in r["hp"] or r["hp"]["p2a"][0] == 0
    mv, _, _ = kn(make_obs([dict(set=chomp, pos=0), dict(set=TANK, pos=1)],
                           [dict(set=lefties, pos=0), dict(set=TANK, pos=1)]))
    assert mv[0, 0, 0, 1] == 1.0                                     # control: no Sash, a sure KO
    mv, _, _ = kn(make_obs([dict(set=chomp, pos=0), dict(set=TANK, pos=1)],
                           [dict(set=sash, pos=0), dict(set=TANK, pos=1)]))
    assert_finding(mv[0, 0, 0, 1] == 0.0,
                    f"P(KO) ignores Focus Sash at full HP (sheet / skeleton item): ours {mv[0, 0, 0, 1]}, PS survives")


@needs_ps
def test_flash_fire_absorbs_in_battle():
    """Control. getDamage alone does not apply Flash Fire's TryHit absorption, so the truth is a PS battle: Heatran
    takes no damage from Flamethrower; ours reads immune."""
    zard = S("Charizard", "Choice Specs", "Blaze", "Flamethrower", "Timid", ",,,32,2,32")
    ff = S("Heatran", "Leftovers", "Flash Fire", "Flash Cannon", "Modest", "")
    r = battle("]".join([zard, TANK]), "]".join([ff, TANK]), [["move 1 1, move 1 2", "move 1 2, move 1 2"]])
    assert any(ln.startswith("|-start|p2a: Heatran|ability: Flash Fire") for ln in r["log"]), r["log"]
    assert r["hp"]["p2a"][0] == r["hp"]["p2a"][1]
    mv, _, _ = kn(make_obs([dict(set=zard, pos=0), dict(set=TANK, pos=1)], [dict(set=ff, pos=0), dict(set=TANK, pos=1)]))
    assert mv[0, 0, 0, 2] == 1.0 and mv[0, 0, 0, 0] == 0.0


def _ps_frac(case):
    """PS's mean of the max and min roll, as a fraction of the defender's max HP."""
    d = ps_probe({"mode": "damage", "cases": [dict(case, roll=0), dict(case, roll=15)]})
    return (d[0]["dmg"] + d[1]["dmg"]) / 2.0 / d[0]["maxhp"]


@needs_ps
def test_no_belief_default_nature():
    """bel=None claims a neutral nature with 0 SP; nature id 0 is Adamant (-SpA), so a special attacker's threat reads
    10% low. Truth: PS getDamage with a neutral-natured, 0-SP Primarina."""
    chomp = S("Garchomp", "Life Orb", "Rough Skin", "Earthquake", "Jolly", "2,32,,,,32")
    prim = S("Primarina", "Leftovers", "Torrent", "Moonblast,Protect", "Serious", "")
    want = _ps_frac(C(prim, chomp, "moonblast"))
    _, own, _ = kn(make_obs([dict(set=chomp, pos=0), dict(set=TANK, pos=1)],
                            [dict(set=prim, pos=0), dict(set=TANK, pos=1)]))
    assert ids.NATURES[0] == "adamant"
    assert_finding(abs(own[0, 0] / want - 1) < 0.03,
                    f"bel=None uses nature id 0 = Adamant, not neutral: foe special damage ours {own[0, 0]:.3f} vs PS "
                    f"{want:.3f} (every no-belief / open-sheet call)")


@needs_ps
def test_spread_with_ally_and_one_foe():
    """PS: Earthquake hits the ally too, so with one foe left (and the ally alive) the spread x0.75 still applies;
    ours counts foes only. Control: two foes."""
    chomp = S("Garchomp", "Life Orb", "Rough Skin", "Earthquake", "Jolly", "2,32,,,,32")
    inc = S("Incineroar", "Sitrus Berry", "Blaze", "Fake Out", "Adamant", "")
    want = _ps_frac(C(chomp, inc, "earthquake", spread=True))
    mv, _, _ = kn(make_obs([dict(set=chomp, pos=0), dict(set=TANK, pos=1)],
                           [dict(set=inc, pos=0), dict(set=TANK, pos=1)]))
    assert abs(mv[0, 0, 0, 0] / want - 1) < 0.03, (mv[0, 0, 0, 0], want)
    mv, _, _ = kn(make_obs([dict(set=chomp, pos=0), dict(set=TANK, pos=1)],
                           [dict(set=inc, pos=0), dict(set=TANK, pos=-1, fainted=True)]))
    assert_finding(abs(mv[0, 0, 0, 0] / want - 1) < 0.03,
                    f"spread x0.75 counts foes only: Earthquake (10.7%) with one foe + a live ally ours "
                    f"{mv[0, 0, 0, 0]:.3f} vs PS {want:.3f}")


@needs_ps
def test_knocked_off_assault_vest():
    """PS: once the Assault Vest is gone (row item 0, sheet item AV) it no longer boosts SpD. The docstring keeps the
    sheet item for a consumed item; Knock Off (7.6%) removing AV (50.8%) is the common case."""
    prim = S("Primarina", "Choice Specs", "Torrent", "Moonblast", "Modest", "32,,,32,2,")
    rilla = S("Rillaboom", "Assault Vest", "Grassy Surge", "Wood Hammer", "Adamant", "")
    with_av = _ps_frac(C(prim, rilla, "moonblast"))
    no_av = _ps_frac(C(prim, rilla, "moonblast", defNoItem=True))
    mv, _, _ = kn(make_obs([dict(set=prim, pos=0), dict(set=TANK, pos=1)],
                           [dict(set=rilla, pos=0), dict(set=TANK, pos=1)]))
    assert abs(mv[0, 0, 0, 0] / with_av - 1) < 0.03, (mv[0, 0, 0, 0], with_av)
    mv, _, _ = kn(make_obs([dict(set=prim, pos=0), dict(set=TANK, pos=1)],
                           [dict(set=rilla, pos=0, item=0), dict(set=TANK, pos=1)]))
    assert_finding(abs(mv[0, 0, 0, 0] / no_av - 1) < 0.03,
                    f"a removed / consumed item still counts (AV after Knock Off): ours {mv[0, 0, 0, 0]:.3f} vs PS "
                    f"{no_av:.3f}")


@needs_ps
def test_off_prior_revealed_move_ignored():
    """With a belief, the foe's moves come only from the skeletons; a revealed attacking move (sheet row) that no
    skeleton has (off-prior set) is ignored, so the foe reads harmless. Truth: PS damage of that move."""
    chomp = S("Garchomp", "Life Orb", "Rough Skin", "Earthquake", "Jolly", "2,32,,,,32")
    prim = S("Primarina", "Leftovers", "Torrent", "Moonblast,Protect", "Modest", "")
    skel = S("Primarina", "Leftovers", "Torrent", "Protect,Encore,Haze", "Modest", "")
    want = _ps_frac(C(prim, chomp, "moonblast"))
    bel = make_bel([[(1.0, skel)], [(1.0, TANK)]])
    _, own, _ = kn(make_obs([dict(set=chomp, pos=0), dict(set=TANK, pos=1)],
                            [dict(set=prim, pos=0), dict(set=TANK, pos=1)]), bel)
    assert_finding(own[0, 0] > 0.5 * want,
                    f"revealed moves are not merged into the skeleton moves: foe threat ours {own[0, 0]:.3f} vs PS "
                    f"{want:.3f} for its revealed Moonblast")


# ------------------------------------------------------------------ belief edge cases / robustness (no PS numbers)
def _pair():
    chomp = S("Garchomp", "Life Orb", "Rough Skin", "Earthquake,Dragon Claw", "Jolly", "2,32,,,,32")
    rilla = S("Rillaboom", "Assault Vest", "Grassy Surge", "Wood Hammer,Fake Out", "Adamant", "")
    return chomp, rilla


@needs_ps
def test_belief_mixture_is_linear():
    """The feature under p = (1/2, 1/2) over two skeletons is the mean of the two one-hot features (damage, KO)."""
    chomp, rilla = _pair()
    lo = S("Rillaboom", "Life Orb", "Grassy Surge", "Fake Out", "Jolly", "")
    obs = make_obs([dict(set=chomp, pos=0), dict(set=TANK, pos=1)],
                   [dict(set=rilla, pos=0, item=0), dict(set=TANK, pos=1, item=0)])
    f = lambda sk: kn(obs, make_bel([sk, [(1.0, TANK)]]))   # noqa: E731
    a, b, m = f([(1.0, rilla)]), f([(1.0, lo)]), f([(0.5, rilla), (0.5, lo)])
    np.testing.assert_allclose(m[0][..., :3], (a[0][..., :3] + b[0][..., :3]) / 2, atol=1e-5)
    np.testing.assert_allclose(m[1][:, :14], (a[1][:, :14] + b[1][:, :14]) / 2, atol=1e-5)   # 14: combined KO uses mean rolls
    assert a[1][0, 0] > b[1][0, 0]                       # Wood Hammer skeleton threatens more than Fake Out only
    # p unnormalised (sums to 3) gives the same as normalised
    u = f([(1.5, rilla), (1.5, lo)])
    np.testing.assert_allclose(u[0], m[0], atol=1e-5)


@needs_ps
def test_zero_mass_and_garbage_belief_is_safe():
    chomp, rilla = _pair()
    obs = make_obs([dict(set=chomp, pos=0), dict(set=TANK, pos=1)], [dict(set=rilla, pos=0), dict(set=TANK, pos=1)])
    for bel in (make_bel([[(0.0, rilla)], [(0.0, TANK)]]), make_bel([[(1.0, rilla)], [(1.0, TANK)]],
                                                                       sp_mean=np.full((6, 6), 5.0))):
        for x in kn(obs, bel):
            assert np.isfinite(x).all() and x.min() >= 0.0 and x.max() <= 2.0


@needs_ps
def test_empty_slot_and_one_hp():
    """A single foe in slot 1: slot-0 features are zero, slot-1 nonzero. A foe at 1% public HP: any damaging hit
    reads P(KO) 1 (PS shows 1% for any HP below 2%)."""
    chomp, rilla = _pair()
    mv, own, opp = kn(make_obs([dict(set=chomp, pos=0), dict(set=TANK, pos=1)],
                               [dict(set=rilla, pos=-1, fainted=True), dict(set=TANK, pos=1, pct=1)]))
    assert (mv[:, :, 0] == 0).all() and (own[:, [0, 1, 2, 6, 7, 8]] == 0).all()
    assert mv[0, 0, 1, 1] == 1.0 and mv[0, 1, 1, 1] == 1.0
    assert (opp[0, :11] == 0).all()                      # 11+: move-class beliefs stay for a shown mon


if __name__ == "__main__":      # quick table: uv run python tests/unit/test_knowledge_adversarial.py
    req = []
    for _, c, _ in CALC_CASES:
        req += [dict(c, roll=0)]
    got = ps_probe({"mode": "damage", "cases": req})
    for (name, c, why), g in zip(CALC_CASES, got):
        lo, hi, imm, dhp = ours(c)
        print(f"{name:34s} ours {hi:7.1f}{' IMM' if imm else '    '} PS {g['dmg']!s:>6} ({g['type']}) "
              f"{'XF' if why else 'ctrl'}")


def test_merge_revealed_moves_into_skeletons():
    """Each revealed move a skeleton lacks takes a slot whose move was not revealed; revealed moves the skeleton has
    stay; nothing is lost when the skeleton already agrees."""
    import jax.numpy as jnp
    mv = lambda *n: [ids.MOVES.index(x) if x else 0 for x in n]   # noqa: E731
    skel = jnp.asarray([[mv("protect", "encore", "haze", ""), mv("moonblast", "protect", "haze", "encore")]])
    rev = jnp.asarray([mv("moonblast", "protect", "", "")])
    out = np.asarray(KN._merge_revealed(skel, rev))
    for k in range(2):
        assert set(mv("moonblast", "protect")) <= set(out[0, k].tolist())
    assert out[0, 1].tolist() == skel[0, 1].tolist()
    assert out[0, 0].tolist() == mv("protect", "moonblast", "haze", "")       # the first unrevealed slot (Encore)
