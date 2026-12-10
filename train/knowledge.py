"""Game-knowledge features for the policy: what a player computes before choosing (types, stats, damage, KO chances,
speed order), from the observation and the Bo1 belief only (no hidden information, no engine call).

The policy otherwise sees species / moves / items / abilities as learned id embeddings and would have to discover the
type chart, base stats, move power and damage from reward alone. Here they are given:

  descriptors   species: type multi-hot [20] + base stats / 100 [6]; move: type one-hot [20], category [3], base
                power / 100, priority / 5, accuracy / 100, spread, multi-hit average, contact-free flags
  damage        an approximate Lv50 damage calc in floats, checked against PS getDamage
                (tests/unit/test_knowledge_adversarial.py): base formula, STAB / Adaptability, effectiveness with
                Freeze-Dry / Scrappy / grounding (Gravity, Smack Down, Iron Ball, Air Balloon, Levitate, Mold
                Breaker), immunity abilities, Wonder Guard; type changes (Liquid Voice, -ate, Weather Ball, Terrain
                Pulse); variable power (Eruption / Water Spout / Dragon Energy, Last Respects, Low Kick / Grass Knot,
                Heavy Slam / Heat Crash, Hard Press / Crush Grip, Facade, Hex, Acrobatics, Stored Power, Reversal,
                Knock Off except vs Mega Stones) and fixed damage (Seismic Toss / Night Shade, Super Fang); attacking
                abilities (Technician, Tough Claws, Sheer Force, Sharpness, Punk Rock, Strong Jaw, Iron Fist, Mega
                Launcher, Reckless, Huge / Pure Power, Hustle, Gorilla Tactics, Dragon's Maw, Transistor, Steelworker,
                Rocky Payload, Water Bubble, Guts, Toxic Boost, Solar Power, Blaze-likes, Fairy Aura, Sniper); terrain
                (x1.3, Grassy halving Earthquake, Misty vs Dragon, Expanding Force, Rising Voltage); sun / rain, Sand
                SpD / Snow Def, Cloud Nine / Air Lock; Unaware; always-crit moves; defensive abilities (Multiscale,
                Thick Fat, Filter / Solid Rock / Prism Armor, Fur Coat, Fluffy, Ice Scales, Heatproof, Purifying Salt,
                Punk Rock); items (Choice Band / Specs, Life Orb, Expert Belt, Assault Vest vs SpD only, resist berries,
                type-boost items); screens, spread 0.75 (allAdjacent counts the ally), burn, multi-hit average, rolls
                0.85..1.00. Not modelled: Rage Fist's hit count, Gyro / Electro Ball, crit rolls.
  KO / order    P(KO) respects Focus Sash / Sturdy at full HP (single hits); move order compares priority (Prankster,
                Gale Wings, Triage, Grassy Glide in Grassy Terrain) before Speed (Choice Scarf, Iron Ball, Unburden,
                Chlorophyll / Swift Swim / Sand Rush / Slush Rush / Surge Surfer, Quick Feet, paralysis, Tailwind,
                Trick Room); priority moves into a grounded target in Psychic Terrain or into an Armor Tail / Queenly
                Majesty side read immune.
  belief        the opponent's attacker / defender is a mixture over the belief skeletons k (item, ability, nature,
                moves, the revealed moves merged in) with p_k and the SP posterior mean (bel=None: the sheet row with a
                neutral nature and 0 SP); their HP is the public percentage; an item seen and now gone counts as none.
                Own mons are exact.

Outputs (KnowledgeObs, per decision, in the observer's frame):
  move [2 slots, 4 moves, 3 targets (foe slot 0, foe slot 1, ally), 5]
        expected damage as a fraction of the target's current HP (clipped at 2), P(KO), immune, P(user moves first)
        (ally column: hits the ally automatically, i.e. an allAdjacent spread move), P(2HKO)
  own  [4 brought mons, 12]   for each foe field slot j: the foe's best expected damage to this mon (fraction of its
        current HP), P(it KOs this mon), P(foe is faster); this mon's best expected damage to foe j, P(KO), P(faster);
        P(foe j 2HKOs this mon) x2; P(both foe actives together KO it this turn)
  opp  [4 opponent rows, 8]   for each own field slot i: this foe's best damage to my active i (fraction), P(KO);
        my active i's best damage to this foe, P(KO); P(my active i 2HKOs it) x2; P(my two actives together KO it);
        the belief probability that it carries redirection / Fake Out / Helping Hand / Wide-Quick Guard /
        Protect-likes / Tailwind-Trick Room
Missing mons / slots give zeros. Everything is differentiable-free (stop_gradient is implicit: no parameters).
"""
from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp
from flax import struct

from vgcjax.core.dex import load_tables_np
from vgcjax.data import ids

F32, I32 = jnp.float32, jnp.int32
NT = ids.NTYPES

# ------------------------------------------------------------------ static tables (host numpy, embedded as constants)
_T = load_tables_np()
N_SPECIES, N_MOVES = _T["species_types"].shape[0], _T["move_type"].shape[0]


def _species_desc():
    t = _T["species_types"].astype(np.int64)
    out = np.zeros((N_SPECIES, NT + 6), np.float32)
    for j in range(2):
        ok = t[:, j] > 0
        out[np.flatnonzero(ok), t[ok, j]] = 1.0
    out[:, NT:] = _T["species_base_stats"] / 100.0
    out[0] = 0.0
    return out


SPREAD_TARGETS = (ids.TARGET_ALLADJACENTFOES, ids.TARGET_ALLADJACENT)
N_TARGET = 1 + max(getattr(ids, x) for x in dir(ids) if x.startswith("TARGET_"))
# targets that can hit the user's ally: chosen single-target (normal / any / adjacentAlly(OrSelf)) or automatically
ALLY_TARGETS = (ids.TARGET_NORMAL, ids.TARGET_ANY, ids.TARGET_ADJACENTALLY, ids.TARGET_ADJACENTALLYORSELF,
                ids.TARGET_ALLADJACENT)


def _move_desc():
    out = np.zeros((N_MOVES, NT + 3 + 6 + N_TARGET), np.float32)
    mt = _T["move_type"].astype(np.int64)
    out[np.arange(N_MOVES), np.clip(mt, 0, NT - 1)] = 1.0
    out[np.arange(N_MOVES), NT + np.clip(_T["move_category"].astype(np.int64), 0, 2)] = 1.0
    acc = _T["move_accuracy"].astype(np.float32)
    out[:, NT + 3] = _T["move_bp"] / 100.0
    out[:, NT + 4] = _T["move_priority"] / 5.0
    out[:, NT + 5] = np.where(acc <= 0, 1.0, acc / 100.0)             # PS accuracy true -> 1
    out[:, NT + 6] = np.isin(_T["move_target"], SPREAD_TARGETS)
    out[:, NT + 7] = _multihit_avg() / 5.0
    out[:, NT + 8] = _T["move_target"] == ids.TARGET_SELF
    out[np.arange(N_MOVES), NT + 9 + np.clip(_T["move_target"].astype(np.int64), 0, N_TARGET - 1)] = 1.0
    out[0] = 0.0
    return out


def _multihit_avg():
    mh = _T["move_multihit"].astype(np.float32)                        # (min, max); 0 = single hit
    lo, hi = mh[:, 0], mh[:, 1]
    avg = np.where((lo == 2) & (hi == 5), 3.1, (lo + hi) / 2.0)        # 2-5 hits: 35/35/15/15 -> 3.1
    return np.where(lo > 0, avg, 1.0).astype(np.float32)


SPECIES_DESC = _species_desc()
MOVE_DESC = _move_desc()
D_SPECIES, D_MOVE = SPECIES_DESC.shape[1], MOVE_DESC.shape[1]
MULTIHIT = _multihit_avg()
SPREAD = np.isin(_T["move_target"], SPREAD_TARGETS)
# effectiveness multiplier table [atk type, def type]: PS damageTaken codes 0 neutral / 1 x2 / 2 x0.5 / 3 x0
_code = _T["type_damage_taken"].astype(np.int64)                       # [def, atk]
EFF = np.choose(_code.T, [1.0, 2.0, 0.5, 0.0]).astype(np.float32)      # [atk, def]
EFF[:, 0] = 1.0                                                        # no type
IMMUNE_ABILITY = {ids.ABILITY_LEVITATE: ids.TYPE_GROUND, ids.ABILITY_EARTHEATER: ids.TYPE_GROUND,
                  ids.ABILITY_FLASHFIRE: ids.TYPE_FIRE, ids.ABILITY_WATERABSORB: ids.TYPE_WATER,
                  ids.ABILITY_STORMDRAIN: ids.TYPE_WATER, ids.ABILITY_DRYSKIN: ids.TYPE_WATER,
                  ids.ABILITY_VOLTABSORB: ids.TYPE_ELECTRIC, ids.ABILITY_LIGHTNINGROD: ids.TYPE_ELECTRIC,
                  ids.ABILITY_MOTORDRIVE: ids.TYPE_ELECTRIC, ids.ABILITY_SAPSIPPER: ids.TYPE_GRASS}
for _nm, _ty in (("WELLBAKEDBODY", ids.TYPE_FIRE),):
    if hasattr(ids, f"ABILITY_{_nm}"):
        IMMUNE_ABILITY[getattr(ids, f"ABILITY_{_nm}")] = _ty
N_AB = len(ids.ABILITIES)
AB_IMMUNE_TYPE = np.zeros(N_AB, np.int32)
for _a, _ty in IMMUNE_ABILITY.items():
    AB_IMMUNE_TYPE[_a] = _ty
RESIST_BERRY = np.zeros(len(ids.ITEMS), np.int32)                         # item -> the type it halves (super effective)
for _b, _ty in (("occaberry", "FIRE"), ("passhoberry", "WATER"), ("wacanberry", "ELECTRIC"), ("rindoberry", "GRASS"),
                ("yacheberry", "ICE"), ("chopleberry", "FIGHTING"), ("kebiaberry", "POISON"), ("shucaberry", "GROUND"),
                ("cobaberry", "FLYING"), ("payapaberry", "PSYCHIC"), ("tangaberry", "BUG"), ("chartiberry", "ROCK"),
                ("kasibberry", "GHOST"), ("habanberry", "DRAGON"), ("colburberry", "DARK"), ("babiriberry", "STEEL"),
                ("roseliberry", "FAIRY"), ("chilanberry", "NORMAL")):
    if _b in ids.ITEMS:
        RESIST_BERRY[ids.ITEMS.index(_b)] = getattr(ids, f"TYPE_{_ty}")
BOOST_ITEM = np.zeros(len(ids.ITEMS), np.int32)                           # item -> the type it boosts x1.2
for _b, _ty in (("charcoal", "FIRE"), ("mysticwater", "WATER"), ("magnet", "ELECTRIC"), ("miracleseed", "GRASS"),
                ("nevermeltice", "ICE"), ("blackbelt", "FIGHTING"), ("poisonbarb", "POISON"), ("softsand", "GROUND"),
                ("sharpbeak", "FLYING"), ("twistedspoon", "PSYCHIC"), ("silverpowder", "BUG"), ("hardstone", "ROCK"),
                ("spelltag", "GHOST"), ("dragonfang", "DRAGON"), ("blackglasses", "DARK"), ("metalcoat", "STEEL"),
                ("fairyfeather", "FAIRY"), ("silkscarf", "NORMAL")):
    if _b in ids.ITEMS:
        BOOST_ITEM[ids.ITEMS.index(_b)] = getattr(ids, f"TYPE_{_ty}")
_ab = lambda n: ids.ABILITIES.index(n) if n in ids.ABILITIES else -1       # noqa: E731
_mv = lambda n: ids.MOVES.index(n) if n in ids.MOVES else -1               # noqa: E731
AB_SLOWSTART, AB_HUSTLE, MV_KNOCKOFF = _ab("slowstart"), _ab("hustle"), _mv("knockoff")
NAT_PLUS, NAT_MINUS = _T["nature_plus"].astype(np.int32), _T["nature_minus"].astype(np.int32)
AB_TELEPATHY = _ab("telepathy")
NAT_NEUTRAL = ids.NATURES.index("serious")
# the opponent mixture keeps only its K_TOP likeliest belief skeletons (renormalised); None keeps all K. The calc cost
# is linear in K (scripts/agent/kn_bench.py).
K_TOP = None
# move classes a doubles player plans around (the opponent's belief probability per class is an opp feature)
MOVE_CLASSES = (("followme", "ragepowder", "spotlight"), ("fakeout",), ("helpinghand",), ("wideguard", "quickguard"),
                ("protect", "detect", "spikyshield", "kingsshield", "banefulbunker", "silktrap", "burningbulwark",
                 "obstruct"), ("tailwind", "trickroom"))
MOVE_CLASS = np.zeros((N_MOVES, len(MOVE_CLASSES)), np.float32)
for _c, _names in enumerate(MOVE_CLASSES):
    for _n in _names:
        if _n in ids.MOVES:
            MOVE_CLASS[ids.MOVES.index(_n), _c] = 1.0
TARGET = _T["move_target"].astype(np.int32)
SIDE = lambda c: 3 + (c - ids.SIDE_BASE)                               # noqa: E731  obs.side column of a side cond


def species_desc(sp):
    return jnp.asarray(SPECIES_DESC)[jnp.clip(jnp.asarray(sp, I32), 0, N_SPECIES - 1)]


def move_desc(mv):
    return jnp.asarray(MOVE_DESC)[jnp.clip(jnp.asarray(mv, I32), 0, N_MOVES - 1)]


@struct.dataclass
class KnowledgeObs:
    move: jax.Array   # f32[2, 4, 3, 5]
    own: jax.Array    # f32[4, 15]
    opp: jax.Array    # f32[4, 17]


N_MV_T = 5
D_MOVE_FEAT, D_OWN, D_OPP = 3 * N_MV_T, 15, 11 + len(MOVE_CLASSES)


# ------------------------------------------------------------------ the approximate calc
def _stats(base6, sp6, nat):
    """(maxhp, stats5 atk def spa spd spe) in floats: Champions statModify (vgcjax/core/stats.py)."""
    base6, sp6 = base6.astype(F32), sp6.astype(F32)
    hp = base6[..., 0] + sp6[..., 0] + 75.0
    x = base6[..., 1:] + sp6[..., 1:] + 20.0
    nat = jnp.clip(nat.astype(I32), 0, NAT_PLUS.shape[0] - 1)
    plus, minus = jnp.asarray(NAT_PLUS)[nat], jnp.asarray(NAT_MINUS)[nat]
    k = jnp.arange(1, 6)
    mul = jnp.where(k == plus[..., None], 1.1, jnp.where(k == minus[..., None], 0.9, 1.0))
    mul = jnp.where((plus == minus)[..., None], 1.0, mul)
    return hp, jnp.floor(x * mul)


def _boost(stage):
    s = stage.astype(F32)
    return jnp.where(s >= 0, (2.0 + s) / 2.0, 2.0 / (2.0 - s))


# ------------------------------------------------------------------ move / ability / item tables for the calc
def _mvset(*names):
    out = np.zeros(N_MOVES, bool)
    for n in names:
        if n in ids.MOVES:
            out[ids.MOVES.index(n)] = True
    return out


def _flag(f):
    w, b = f
    return ((_T["move_flags"][:, w] >> b) & 1).astype(bool)


A = {n: _ab(n) for n in (
    "fairyaura liquidvoice pixilate aerilate refrigerate galvanize dragonsmaw transistor technician toughclaws "
    "sheerforce sharpness punkrock strongjaw ironfist megalauncher reckless steelworker rockypayload waterbubble "
    "gorillatactics solarpower toxicboost sniper scrappy mindseye moldbreaker teravolt turboblaze wonderguard "
    "unaware fluffy icescales heatproof purifyingsalt prismarmor prankster galewings triage armortail queenlymajesty "
    "dazzling chlorophyll swiftswim sandrush slushrush surgesurfer quickfeet unburden cloudnine airlock sturdy "
    "levitate blaze torrent overgrow swarm thickfat furcoat multiscale filter solidrock guts hugepower purepower "
    "hustle slowstart adaptability").split()}
PINCH = np.zeros(N_AB, np.int32)                                          # Blaze / Torrent / Overgrow / Swarm
for _n, _ty in (("blaze", "FIRE"), ("torrent", "WATER"), ("overgrow", "GRASS"), ("swarm", "BUG")):
    if A[_n] >= 0:
        PINCH[A[_n]] = getattr(ids, f"TYPE_{_ty}")
F_SOUND, F_CONTACT, F_PUNCH, F_BITE, F_SLICING, F_PULSE, F_HEAL = (
    _flag(ids.MF_SOUND), _flag(ids.MF_CONTACT), _flag(ids.MF_PUNCH), _flag(ids.MF_BITE), _flag(ids.MF_SLICING),
    _flag(ids.MF_PULSE), _flag(ids.MF_HEAL))
SHEER = (_T["move_has_sheer_force"] > 0) | (_T["move_nsec"] > 0)       # PS: move.secondaries || hasSheerForce
RECOIL = _T["move_recoil"][:, 0] > 0
WILLCRIT = _T["move_will_crit"] > 0
IGNORE_AB = _T["move_ignore_ability"] > 0
HEALMOVE = F_HEAL | (_T["move_drain"][:, 0] > 0)
MULTI = MULTIHIT > 1.0
# variable-power kinds (PS basePowerCallback / onBasePower of the move)
MK_HPSCALE, MK_RESPECTS, MK_WEIGHT, MK_WRATIO, MK_TGTHP100, MK_TGTHP120, MK_LEVEL, MK_HALF, MK_FACADE, MK_HEX, \
    MK_ACRO, MK_WBALL, MK_TPULSE, MK_EXPFORCE, MK_RVOLT, MK_STORED, MK_REVERSAL, MK_GRASSYHALF = range(1, 19)
MOVE_KIND = np.zeros(N_MOVES, np.int32)
for _k, _names in ((MK_HPSCALE, ("eruption", "waterspout", "dragonenergy")), (MK_RESPECTS, ("lastrespects",)),
                   (MK_WEIGHT, ("lowkick", "grassknot")), (MK_WRATIO, ("heavyslam", "heatcrash")),
                   (MK_TGTHP100, ("hardpress",)), (MK_TGTHP120, ("crushgrip", "wringout")),
                   (MK_LEVEL, ("seismictoss", "nightshade")), (MK_HALF, ("superfang", "ruination", "naturesmadness")),
                   (MK_FACADE, ("facade",)), (MK_HEX, ("hex",)), (MK_ACRO, ("acrobatics",)),
                   (MK_WBALL, ("weatherball",)), (MK_TPULSE, ("terrainpulse",)), (MK_EXPFORCE, ("expandingforce",)),
                   (MK_RVOLT, ("risingvoltage",)), (MK_STORED, ("storedpower", "powertrip")),
                   (MK_REVERSAL, ("reversal", "flail")), (MK_GRASSYHALF, ("earthquake", "bulldoze", "magnitude"))):
    MOVE_KIND[_mvset(*_names)] = _k
MV_FREEZEDRY, MV_GRASSYGLIDE = _mv("freezedry"), _mv("grassyglide")
MEGASTONE = (_T["item_flags"].astype(np.int64) & ids.IF_MEGASTONE) > 0
WEIGHT = _T["species_weight_hg"].astype(np.float32)
WBALL_TYPE = {ids.COND_SUNNYDAY: ids.TYPE_FIRE, ids.COND_RAINDANCE: ids.TYPE_WATER, ids.COND_SANDSTORM: ids.TYPE_ROCK,
              ids.COND_SNOWSCAPE: ids.TYPE_ICE}
TERRAIN_TYPE = {ids.COND_ELECTRICTERRAIN: ids.TYPE_ELECTRIC, ids.COND_GRASSYTERRAIN: ids.TYPE_GRASS,
                ids.COND_PSYCHICTERRAIN: ids.TYPE_PSYCHIC, ids.COND_MISTYTERRAIN: ids.TYPE_FAIRY}
PRIORITY_BLOCK_AB = [a for a in (A["armortail"], A["queenlymajesty"], A["dazzling"]) if a >= 0]
MOLDBREAKER_AB = [a for a in (A["moldbreaker"], A["teravolt"], A["turboblaze"]) if a >= 0]
Q = lambda n: n / 4096.0                                                  # noqa: E731  PS 4096-scale modifiers


def _ab_move_tables():
    """[ability, move] tables of everything that depends on the attacker's ability and the move alone: the move's type
    after Liquid Voice / -ate (PS onModifyType) and the product of the base-power / attack modifiers (PS onBasePower,
    onModifyAtk / SpA): Technician, -ate x1.2, Tough Claws, Sheer Force, Sharpness, Punk Rock, Strong Jaw, Iron Fist,
    Mega Launcher, Reckless, Huge / Pure Power, Hustle, Slow Start, Gorilla Tactics, Dragon's Maw, Transistor,
    Steelworker, Rocky Payload, Water Bubble."""
    mt0, bp, cat, kind = (_T["move_type"].astype(np.int32), _T["move_bp"].astype(np.float32),
                          _T["move_category"].astype(np.int32), MOVE_KIND)
    phys, typed = cat == ids.CAT_PHYSICAL, (kind != MK_WBALL) & (kind != MK_TPULSE)
    ty = np.tile(mt0, (N_AB, 1))
    mul = np.ones((N_AB, N_MOVES), np.float32)
    if A["liquidvoice"] >= 0:
        ty[A["liquidvoice"], F_SOUND] = ids.TYPE_WATER
    for n, t in (("pixilate", "FAIRY"), ("aerilate", "FLYING"), ("refrigerate", "ICE"), ("galvanize", "ELECTRIC")):
        if A[n] >= 0:
            on = (mt0 == ids.TYPE_NORMAL) & typed
            ty[A[n], on] = getattr(ids, f"TYPE_{t}")
            mul[A[n], on] *= Q(4915)
    techn_ok = (bp > 0) & (bp <= 60) & np.isin(kind, (0, MK_GRASSYHALF, MK_EXPFORCE))
    for n, cond, x in (("technician", techn_ok, 1.5), ("toughclaws", F_CONTACT, Q(5325)), ("sheerforce", SHEER, Q(5325)),
                       ("sharpness", F_SLICING, 1.5), ("punkrock", F_SOUND, Q(5325)), ("strongjaw", F_BITE, 1.5),
                       ("ironfist", F_PUNCH, Q(4915)), ("megalauncher", F_PULSE, 1.5), ("reckless", RECOIL, Q(4915)),
                       ("hugepower", phys, 2.0), ("purepower", phys, 2.0), ("hustle", phys, 1.5),
                       ("slowstart", phys, 0.5), ("gorillatactics", phys, 1.5)):
        if A[n] >= 0:
            mul[A[n], cond] *= x
    for n, t, x in (("dragonsmaw", "DRAGON", 1.5), ("transistor", "ELECTRIC", Q(5325)), ("steelworker", "STEEL", 1.5),
                    ("rockypayload", "ROCK", 1.5), ("waterbubble", "WATER", 2.0)):
        if A[n] >= 0:
            mul[A[n], ty[A[n]] == getattr(ids, f"TYPE_{t}")] *= x
    return ty.astype(np.int32), mul


def _item_move_table():
    """[item, move] pre-floor multiplier: Choice Band / Specs, type-boost items x1.2 (PS onModifyAtk / onBasePower)."""
    cat, mt0 = _T["move_category"].astype(np.int32), _T["move_type"].astype(np.int32)
    mul = np.ones((len(ids.ITEMS), N_MOVES), np.float32)
    mul[ids.ITEM_CHOICEBAND, cat == ids.CAT_PHYSICAL] = 1.5
    mul[ids.ITEM_CHOICESPECS, cat == ids.CAT_SPECIAL] = 1.5
    for it in range(len(ids.ITEMS)):
        if BOOST_ITEM[it] > 0:
            mul[it, mt0 == BOOST_ITEM[it]] *= Q(4915)
    return mul


def _def_tables():
    """Defender ability tables: [ability, type] final multiplier (Thick Fat, Heatproof, Water Bubble, Purifying Salt,
    Fluffy vs Fire) and immunity (absorb / immunity abilities; Levitate goes through grounded()); [ability, move]
    final multiplier (Fluffy vs contact, Punk Rock vs sound, Ice Scales vs special)."""
    tmul = np.ones((N_AB, NT), np.float32)
    timm = np.zeros((N_AB, NT), bool)
    for a, t in IMMUNE_ABILITY.items():
        if a != A["levitate"]:
            timm[a, t] = True
            tmul[a, t] = 0.0
    for n, t, x in (("thickfat", "FIRE", 0.5), ("thickfat", "ICE", 0.5), ("heatproof", "FIRE", 0.5),
                    ("waterbubble", "FIRE", 0.5), ("purifyingsalt", "GHOST", 0.5), ("fluffy", "FIRE", 2.0)):
        if A[n] >= 0:
            tmul[A[n], getattr(ids, f"TYPE_{t}")] *= x
    mmul = np.ones((N_AB, N_MOVES), np.float32)
    for n, cond in (("fluffy", F_CONTACT), ("punkrock", F_SOUND), ("icescales", _T["move_category"] == ids.CAT_SPECIAL)):
        if A[n] >= 0:
            mmul[A[n], cond] *= 0.5
    return tmul, timm, mmul


ATK_TYPE, ATK_MUL = _ab_move_tables()
ITEM_MUL = _item_move_table()
DEF_TYPE_MUL, DEF_TYPE_IMM, DEF_MOVE_MUL = _def_tables()


def _isin(x, lst):
    return jnp.isin(x, jnp.asarray(lst if lst else [-99], I32))


def _lookup(table_dict, key):
    out = jnp.zeros_like(key)
    for k, v in table_dict.items():
        out = jnp.where(key == k, v, out)
    return out


def grounded(types, ability, item, gravity=False, smackdown=False, magnetrise=False):
    """PS Pokemon.isGrounded (no Roost / Telekinesis / Thousand Arrows): Gravity, Iron Ball and Smack Down ground;
    Flying type, Levitate, Air Balloon and Magnet Rise lift."""
    t = jnp.asarray(types, I32)
    air = (t == ids.TYPE_FLYING).any(-1) | (jnp.asarray(ability, I32) == A["levitate"]) | (
        jnp.asarray(item, I32) == ids.ITEM_AIRBALLOON) | magnetrise
    return (gravity | smackdown | (jnp.asarray(item, I32) == ids.ITEM_IRONBALL)) | ~air


def move_priority(move, ability, hp_frac, terrain, is_grounded):
    """PS priority of a move with the user's ability (Prankster status, Gale Wings Flying at full HP, Triage healing)
    and Grassy Glide (+1 in Grassy Terrain for a grounded user)."""
    mv = jnp.clip(jnp.asarray(move, I32), 0, N_MOVES - 1)
    ab = jnp.asarray(ability, I32)
    pr = jnp.asarray(_T["move_priority"], F32)[mv]
    cat = jnp.asarray(_T["move_category"], I32)[mv]
    mt = jnp.asarray(_T["move_type"], I32)[mv]
    pr = pr + jnp.where((ab == A["prankster"]) & (cat == ids.CAT_STATUS), 1.0, 0.0)
    pr = pr + jnp.where((ab == A["galewings"]) & (mt == ids.TYPE_FLYING) & (hp_frac >= 0.999), 1.0, 0.0)
    pr = pr + jnp.where((ab == A["triage"]) & jnp.asarray(HEALMOVE)[mv], 3.0, 0.0)
    pr = pr + jnp.where((mv == MV_GRASSYGLIDE) & (terrain == ids.COND_GRASSYTERRAIN) & is_grounded, 1.0, 0.0)
    return pr


def _pick(x, k):
    sh = jnp.broadcast_shapes(x.shape[:-1], k.shape)
    return jnp.take_along_axis(jnp.broadcast_to(x, sh + x.shape[-1:]), jnp.broadcast_to(k, sh)[..., None], -1)[..., 0]


def damage(move, a_types, a_stats, a_boosts, a_item, a_ability, a_burn, d_types, d_stats, d_boosts, d_item,
           d_ability, d_maxhp, d_hp_frac, weather, screens_phys, screens_spec, n_targets, *, terrain=0,
           gravity=False, a_hp_frac=1.0, a_fainted=0, a_status=0, d_status=0, a_species=0, d_species=0,
           a_grounded=None, d_grounded=None, fairy_aura=False):
    """Approximate (min, max) damage as a fraction of the defender's max HP, and immune. Broadcasts over leading
    dims. stats5 order atk def spa spd spe; boosts7 atk def spa spd spe acc eva. Keyword inputs default to a neutral
    board (no terrain, full HP, no status). Attacker-side and defender-side terms are computed on their own (small)
    shapes and materialised before the pairwise part (the cost is the pairwise op count).
    PS: sim/battle-actions.ts getDamage / modifyDamage, data/mods/champions/scripts.ts, data/abilities.ts,
    data/moves.ts basePowerCallback / onModifyType, data/conditions.ts (weather / terrain)."""
    weather, terrain = jnp.asarray(weather, I32), jnp.asarray(terrain, I32)
    # ---------------- attacker x move (no defender input)
    mv = jnp.clip(jnp.asarray(move).astype(I32), 0, N_MOVES - 1)
    a_ab, a_it = jnp.asarray(a_ability, I32), jnp.asarray(a_item, I32)
    a_abc, a_itc = jnp.clip(a_ab, 0, N_AB - 1), jnp.clip(a_it, 0, len(ids.ITEMS) - 1)
    a_types = jnp.asarray(a_types, I32)
    a_status = jnp.asarray(a_status, I32)
    a_hp_frac = jnp.asarray(a_hp_frac, F32)
    cat = jnp.asarray(_T["move_category"], I32)[mv]
    kind = jnp.asarray(MOVE_KIND)[mv]
    phys = cat == ids.CAT_PHYSICAL
    a_gr = grounded(a_types, a_ab, a_it, gravity) if a_grounded is None else jnp.asarray(a_grounded)
    mt = jnp.asarray(ATK_TYPE)[a_abc, mv]
    wb_t, tp_t = _lookup(WBALL_TYPE, weather), _lookup(TERRAIN_TYPE, terrain)
    wb_on, tp_on = (kind == MK_WBALL) & (wb_t > 0), (kind == MK_TPULSE) & (tp_t > 0) & a_gr
    mt = jnp.where(wb_on, wb_t, jnp.where(tp_on, tp_t, mt))
    bp = jnp.where(wb_on | tp_on, 100.0, jnp.asarray(_T["move_bp"], F32)[mv])
    statused = a_status > 0
    bp = jnp.where(kind == MK_HPSCALE, jnp.maximum(jnp.floor(bp * a_hp_frac), 1.0), bp)
    bp = jnp.where(kind == MK_RESPECTS, 50.0 + 50.0 * jnp.minimum(jnp.asarray(a_fainted, F32), 100.0), bp)
    bp = jnp.where((kind == MK_FACADE) & statused, bp * 2.0, bp)
    bp = jnp.where((kind == MK_ACRO) & (a_it == 0), bp * 2.0, bp)
    bp = jnp.where(kind == MK_STORED, 20.0 + 20.0 * jnp.maximum(jnp.asarray(a_boosts, F32)[..., :5], 0.0).sum(-1), bp)
    r48 = jnp.floor(48.0 * a_hp_frac)
    bp = jnp.where(kind == MK_REVERSAL, jnp.where(r48 <= 1, 200.0, jnp.where(r48 <= 4, 150.0, jnp.where(
        r48 <= 9, 100.0, jnp.where(r48 <= 16, 80.0, jnp.where(r48 <= 32, 40.0, 20.0))))), bp)
    t_boost = ((terrain == ids.COND_ELECTRICTERRAIN) & (mt == ids.TYPE_ELECTRIC)) | (
        (terrain == ids.COND_GRASSYTERRAIN) & (mt == ids.TYPE_GRASS)) | (
        (terrain == ids.COND_PSYCHICTERRAIN) & (mt == ids.TYPE_PSYCHIC))
    psy_force = (terrain == ids.COND_PSYCHICTERRAIN) & (kind == MK_EXPFORCE) & a_gr
    pinch = jnp.asarray(PINCH)[a_abc]
    pre = jnp.asarray(ATK_MUL)[a_abc, mv] * jnp.asarray(ITEM_MUL)[a_itc, mv] * jnp.where(t_boost & a_gr, Q(5325), 1.0)
    pre = pre * jnp.where(fairy_aura & (mt == ids.TYPE_FAIRY), Q(5448), 1.0) * jnp.where(psy_force, 1.5, 1.0)
    pre = pre * jnp.where((pinch > 0) & (pinch == mt) & (a_hp_frac <= 1.0 / 3.0), 1.5, 1.0)
    pre = pre * jnp.where(phys & (a_ab == A["guts"]) & statused, 1.5, 1.0)
    pre = pre * jnp.where(phys & (a_ab == A["toxicboost"]) & ((a_status == ids.COND_PSN) | (a_status == ids.COND_TOX)),
                          1.5, 1.0)
    pre = pre * jnp.where(~phys & (a_ab == A["solarpower"]) & (weather == ids.COND_SUNNYDAY), 1.5, 1.0)
    crit = jnp.asarray(WILLCRIT)[mv]
    off_ovr = jnp.asarray(_T["move_override_off_stat"], I32)[mv]
    def_ovr = jnp.asarray(_T["move_override_def_stat"], I32)[mv]
    foul = jnp.asarray(_T["move_override_off_pokemon"], I32)[mv] > 0
    a_k = jnp.where(off_ovr > 0, off_ovr - 1, jnp.where(phys, 0, 2))
    d_k = jnp.where(def_ovr > 0, def_ovr - 1, jnp.where(phys, 1, 3))
    a_stage = _pick(jnp.asarray(a_boosts, F32), a_k)
    a_raw = _pick(jnp.asarray(a_stats, F32), a_k)
    atk_b = a_raw * _boost(jnp.where(crit, jnp.maximum(a_stage, 0.0), a_stage))
    sun, rain = weather == ids.COND_SUNNYDAY, weather == ids.COND_RAINDANCE
    wmod = jnp.where(sun & (mt == ids.TYPE_FIRE), 1.5, jnp.where(sun & (mt == ids.TYPE_WATER), 0.5,
                     jnp.where(rain & (mt == ids.TYPE_WATER), 1.5, jnp.where(rain & (mt == ids.TYPE_FIRE), 0.5, 1.0))))
    stab = jnp.where((a_types == mt[..., None]).any(-1), jnp.where(a_ab == A["adaptability"], 2.0, 1.5), 1.0)
    spread_mv = jnp.asarray(SPREAD)[mv] | psy_force
    a_burn = jnp.asarray(a_burn) | (a_status == ids.COND_BRN)
    post = wmod * stab * jnp.where(spread_mv & (n_targets > 1), 0.75, 1.0) * jnp.asarray(MULTIHIT)[mv]
    post = post * jnp.where(a_burn & phys & (a_ab != A["guts"]) & (kind != MK_FACADE), 0.5, 1.0)
    post = post * jnp.where(crit, 1.5 * jnp.where(a_ab == A["sniper"], 1.5, 1.0), 1.0)
    post = post * jnp.where(a_it == ids.ITEM_LIFEORB, Q(5324), 1.0)
    post = post * jnp.where(jnp.where(phys, screens_phys, screens_spec) & ~crit, Q(2732), 1.0)
    breaker = _isin(a_ab, MOLDBREAKER_AB) | jnp.asarray(IGNORE_AB)[mv]
    scrap = ((a_ab == A["scrappy"]) | (a_ab == A["mindseye"])) & ((mt == ids.TYPE_NORMAL) | (mt == ids.TYPE_FIGHTING))
    a_unaware = a_ab == A["unaware"]
    belt = a_it == ids.ITEM_EXPERTBELT
    f_contact, f_sound = jnp.asarray(F_CONTACT)[mv], jnp.asarray(F_SOUND)[mv]
    ok_a = (cat != ids.CAT_STATUS) & ((bp > 0) | (kind == MK_LEVEL) | (kind == MK_HALF) | (kind >= MK_WEIGHT) & (
        kind <= MK_TGTHP120))
    (mv, mt, kind, bp, pre, post, a_k, d_k, a_raw, atk_b, crit, foul, breaker, scrap, a_unaware, belt, ok_a, phys,
     cat, f_contact, f_sound) = jax.lax.optimization_barrier((mv, mt, kind, bp, pre, post, a_k, d_k, a_raw, atk_b,
                                                              crit, foul, breaker, scrap, a_unaware, belt, ok_a,
                                                              phys, cat, f_contact, f_sound))
    # ---------------- defender only
    d_ab, d_it = jnp.asarray(d_ability, I32), jnp.asarray(d_item, I32)
    d_types = jnp.asarray(d_types, I32)
    d_hp_frac = jnp.asarray(d_hp_frac, F32)
    d_maxhp = jnp.maximum(jnp.asarray(d_maxhp, F32), 1.0)
    d_isty = lambda ty: (d_types == ty).any(-1)                             # noqa: E731
    gr_ab = grounded(d_types, d_ab, d_it, gravity) if d_grounded is None else jnp.asarray(d_grounded)
    lev = d_ab == A["levitate"]
    gr_noab = gr_ab | (lev & ~d_isty(ids.TYPE_FLYING) & (d_it != ids.ITEM_AIRBALLOON))   # Mold Breaker vs Levitate
    def_mul = jnp.where((weather == ids.COND_SNOWSCAPE) & d_isty(ids.TYPE_ICE), 1.5, 1.0)
    furcoat = d_ab == A["furcoat"]
    spd_mul = jnp.where((weather == ids.COND_SANDSTORM) & d_isty(ids.TYPE_ROCK), 1.5, 1.0) * jnp.where(
        d_it == ids.ITEM_ASSAULTVEST, 1.5, 1.0)
    dw = jnp.asarray(WEIGHT)[jnp.clip(jnp.asarray(d_species, I32), 0, N_SPECIES - 1)]
    aw = jnp.asarray(WEIGHT)[jnp.clip(jnp.asarray(a_species, I32), 0, N_SPECIES - 1)]
    knock_ok = (d_it > 0) & ~jnp.asarray(MEGASTONE)[jnp.clip(d_it, 0, MEGASTONE.shape[0] - 1)]
    d_statused = jnp.asarray(d_status, I32) > 0
    rb = jnp.asarray(RESIST_BERRY)[jnp.clip(d_it, 0, RESIST_BERRY.shape[0] - 1)]
    full = d_hp_frac >= 0.999
    wbp = jnp.where(dw >= 2000, 120.0, jnp.where(dw >= 1000, 100.0, jnp.where(dw >= 500, 80.0, jnp.where(
        dw >= 250, 60.0, jnp.where(dw >= 100, 40.0, 20.0)))))
    d_stats, d_boosts = jnp.asarray(d_stats, F32), jnp.asarray(d_boosts, F32)
    fatk = d_stats[..., 0] * _boost(d_boosts[..., 0])                           # Foul Play's attack
    dv = {}
    for k, mul in ((1, def_mul * jnp.where(furcoat, 2.0, 1.0)), (3, spd_mul)):    # Def / SpD: boosted, crit, Unaware
        st = d_stats[..., k] * mul
        dv[k] = (st * _boost(d_boosts[..., k]), st * _boost(jnp.minimum(d_boosts[..., k], 0.0)), st)
    (gr_ab, gr_noab, wbp, dw, knock_ok, d_statused, rb, full, fatk, dv, d_ab, d_types, d_hp_frac, d_maxhp) = \
        jax.lax.optimization_barrier((gr_ab, gr_noab, wbp, dw, knock_ok, d_statused, rb, full, fatk, dv, d_ab,
                                      d_types, d_hp_frac, d_maxhp))
    # ---------------- pairwise
    d_abe = jnp.where(breaker, 0, d_ab)
    d_abc = jnp.clip(d_abe, 0, N_AB - 1)
    d_gr = jnp.where(breaker, gr_noab, gr_ab)
    # defender-dependent base power
    ratio = aw / jnp.maximum(dw, 1.0)
    rbp = jnp.where(ratio >= 5, 120.0, jnp.where(ratio >= 4, 100.0, jnp.where(ratio >= 3, 80.0, jnp.where(
        ratio >= 2, 60.0, 40.0))))
    bp = jnp.where(kind == MK_WEIGHT, wbp, jnp.where(kind == MK_WRATIO, rbp, bp))
    bp = jnp.where(kind == MK_TGTHP100, jnp.maximum(jnp.floor(100.0 * d_hp_frac), 1.0), bp)
    bp = jnp.where(kind == MK_TGTHP120, jnp.maximum(jnp.floor(120.0 * d_hp_frac), 1.0), bp)
    bmul = jnp.where(((kind == MK_HEX) & d_statused) | ((kind == MK_RVOLT) & d_gr & (
        terrain == ids.COND_ELECTRICTERRAIN)), 2.0, 1.0)
    bmul = bmul * jnp.where((mv == MV_KNOCKOFF) & knock_ok, 1.5, 1.0)
    bmul = bmul * jnp.where(((terrain == ids.COND_GRASSYTERRAIN) & (kind == MK_GRASSYHALF) | (
        terrain == ids.COND_MISTYTERRAIN) & (mt == ids.TYPE_DRAGON)) & d_gr, 0.5, 1.0)
    # stats (Foul Play: the target's Atk; Unaware ignores boosts; crits ignore the defender's positive boosts)
    atk = jnp.where(foul, fatk, jnp.where(d_abe == A["unaware"], a_raw, atk_b))
    pick_d = lambda k: jnp.where(a_unaware, dv[k][2], jnp.where(crit, dv[k][1], dv[k][0]))   # noqa: E731
    dfn = jnp.where(d_k == 3, pick_d(3), pick_d(1))
    base = jnp.floor(jnp.floor(22.0 * bp * bmul * pre * atk / jnp.maximum(dfn, 1.0)) / 50.0) + 2.0
    # effectiveness with overrides (Freeze-Dry on Water, Scrappy on Ghost, grounded Flying) and immunities
    dt = jnp.clip(d_types, 0, NT - 1)
    ground = mt == ids.TYPE_GROUND
    e1 = jnp.asarray(EFF)[jnp.clip(mt, 0, NT - 1)[..., None], dt]
    e1 = jnp.where(((mv == MV_FREEZEDRY)[..., None] & (dt == ids.TYPE_WATER)), 2.0, jnp.where(
        (scrap[..., None] & (dt == ids.TYPE_GHOST)) | (ground[..., None] & (dt == ids.TYPE_FLYING)), 1.0, e1))
    eff = e1[..., 0] * e1[..., 1]
    tmul = jnp.asarray(DEF_TYPE_MUL)[d_abc, mt]                                    # 0: immunity ability
    immune = (eff == 0.0) | (tmul == 0.0) | (ground & ~d_gr) | ((d_abe == A["wonderguard"]) & (eff <= 1.0))
    se = eff > 1.0
    final = tmul * jnp.where(((d_abe == A["fluffy"]) & f_contact) | ((d_abe == A["punkrock"]) & f_sound) | (
        (d_abe == A["icescales"]) & (cat == ids.CAT_SPECIAL)), 0.5, 1.0)
    final = final * jnp.where((d_abe == A["multiscale"]) & full, 0.5, 1.0) * jnp.where(
        se & ((d_abe == A["filter"]) | (d_abe == A["solidrock"]) | (d_abe == A["prismarmor"])), 0.75, 1.0)
    final = final * jnp.where(se & belt, Q(4915), 1.0) * jnp.where(
        (rb == mt) & (se | (mt == ids.TYPE_NORMAL)) & (rb > 0), 0.5, 1.0)
    dmg = base * post * eff * final
    # fixed damage: level (Seismic Toss / Night Shade), half the target's current HP (Super Fang); no roll
    fixed = (kind == MK_LEVEL) | (kind == MK_HALF)
    fdmg = jnp.where(kind == MK_LEVEL, 50.0, jnp.maximum(jnp.floor(d_hp_frac * d_maxhp / 2.0), 1.0))
    ok = ok_a & ~immune
    hi = jnp.where(ok, jnp.where(fixed, fdmg, dmg) / d_maxhp, 0.0)
    lo = jnp.where(fixed, hi, 0.85 * hi)
    return lo, hi, immune & (cat != ids.CAT_STATUS)



def _p_ko(lo, hi, hp_frac):
    """P(a uniform roll in [lo, hi] >= hp_frac)."""
    return jnp.where(hp_frac <= 0, 0.0, jnp.clip((hi - hp_frac) / jnp.maximum(hi - lo, 1e-6), 0.0, 1.0))


def _p_2hko(lo, hi, hp_frac):
    """P(two hits KO): the sum of two rolls approximated as uniform on [2 lo, 2 hi] (no recovery / chip modelled)."""
    return _p_ko(2.0 * lo, 2.0 * hi, hp_frac)


# ------------------------------------------------------------------ assembling the features from an observation
def knowledge(obs, bel=None) -> KnowledgeObs:
    """obs: one player's Obs (no batch dims); bel: its BeliefObs (None: the opponent's sheet rows are used as the
    only skeleton with a neutral nature and 0 SP beyond the base, e.g. open sheets without a belief)."""
    m = obs.mon                                                                     # [2,4,22]
    present = (m[..., 0] > 0) & (m[..., 3] > 0) & (m[..., 7] == 0)     # shown, alive
    sheet_i = jnp.clip(m[..., 1].astype(I32), 0, 5)
    pos = m[..., 2].astype(I32)
    active = present & (pos >= 0)
    species = m[..., 8].astype(I32)
    boosts = m[..., 13:20].astype(F32)
    status = m[..., 6].astype(I32)
    burn = status == ids.COND_BRN
    par = status == ids.COND_PAR
    types = jnp.asarray(_T["species_types"], I32)[jnp.clip(species, 0, N_SPECIES - 1)]   # [2,4,2]
    side = obs.side.astype(I32)
    scr = lambda s, c: side[s, SIDE(c)] > 0                                         # noqa: E731
    phys_scr = jnp.stack([scr(s, ids.COND_REFLECT) | scr(s, ids.COND_AURORAVEIL) for s in range(2)])
    spec_scr = jnp.stack([scr(s, ids.COND_LIGHTSCREEN) | scr(s, ids.COND_AURORAVEIL) for s in range(2)])
    tailwind = jnp.stack([scr(s, ids.COND_TAILWIND) for s in range(2)])
    n_foes = jnp.stack([jnp.sum(active[s]) for s in range(2)])                     # active count per side
    fainted = side[:, 1].astype(F32)                                                # Last Respects
    terrain = obs.field[2].astype(I32)
    gravity = _pw(obs, ids.COND_GRAVITY)
    row_ab_all = m[..., 10].astype(I32)
    # Cloud Nine / Air Lock on the field suppress the weather; Fairy Aura on the field boosts every Fairy move
    no_weather = jnp.any(active & _isin(row_ab_all, [a for a in (A["cloudnine"], A["airlock"]) if a >= 0]))
    weather = jnp.where(no_weather, 0, obs.field[0].astype(I32))
    fairy_aura = jnp.any(active & (row_ab_all == A["fairyaura"]))
    smack, magnet = _vol(obs, "smackdown"), _vol(obs, "magnetrise")                # [2,4]

    # own mons: exact
    own = obs.own.astype(F32)                                                       # [6,18] by sheet idx
    o_stats = own[sheet_i[0], 0:5]                                                  # [4,5]
    o_maxhp = jnp.maximum(m[0, :, 5].astype(F32), 1.0)
    o_frac = m[0, :, 3].astype(F32) / o_maxhp
    o_item, o_ab = m[0, :, 9].astype(I32), m[0, :, 10].astype(I32)
    o_gone = (obs.sheet[0, sheet_i[0], 1].astype(I32) > 0) & (o_item == 0)          # item used / removed
    o_moves = obs.sheet[0, sheet_i[0], 5:9].astype(I32)                             # [4,4]
    o_gr = grounded(types[0], o_ab, o_item, gravity, smack[0], magnet[0])           # [4]
    o_spe = o_stats[:, 4] * _boost(boosts[0, :, 4]) * _spe_mod(o_item, o_ab, o_gone, status[0], weather, terrain,
                                                               tailwind[0])

    # opponent rows: belief mixture over K skeletons
    osh = sheet_i[1]                                                                # [4]
    rev_moves = obs.sheet[1, osh, 5:9].astype(I32)                                  # [4,4] revealed / sheet moves
    if bel is not None:
        p = bel.p[osh].astype(F32)                                                  # [4,K]
        k_item, k_ab, k_nat = bel.item[osh].astype(I32), bel.ability[osh].astype(I32), bel.nature[osh].astype(I32)
        # the revealed moves join every skeleton's (an off-prior set still shows what it used)
        k_moves = _merge_revealed(bel.moves[osh].astype(I32), rev_moves)            # [4,K,4]
        sp6 = jnp.round(bel.sp_mean[osh] * 32.0)                                    # [4,6]
    else:
        p = jnp.ones((4, 1), F32)
        k_item = obs.sheet[1, osh, 1].astype(I32)[:, None]
        k_ab = obs.sheet[1, osh, 2].astype(I32)[:, None]
        k_nat = jnp.full((4, 1), NAT_NEUTRAL, I32)
        k_moves = rev_moves[:, None, :]
        sp6 = jnp.zeros((4, 6), F32)
    if K_TOP is not None and p.shape[1] > K_TOP:                                   # the K_TOP likeliest skeletons
        _, top = jax.lax.top_k(p, K_TOP)                                            # [4,K_TOP]
        p, k_item, k_ab, k_nat = (jnp.take_along_axis(x, top, 1) for x in (p, k_item, k_ab, k_nat))
        k_moves = jnp.take_along_axis(k_moves, top[..., None], 1)
    K = p.shape[1]
    p = p / jnp.maximum(p.sum(-1, keepdims=True), 1e-9)
    # a public item / ability (the mon row) overrides the skeleton's; an item seen (sheet row) and now gone (row 0:
    # consumed, knocked off) is 0
    row_item, row_ab = m[1, :, 9].astype(I32), m[1, :, 10].astype(I32)
    e_gone = (obs.sheet[1, osh, 1].astype(I32) > 0) & (row_item == 0)
    k_item = jnp.where(row_item[:, None] > 0, row_item[:, None], jnp.where(e_gone[:, None], 0, k_item))
    k_ab = jnp.where(row_ab[:, None] > 0, row_ab[:, None], k_ab)
    base = jnp.asarray(_T["species_base_stats"], I32)[jnp.clip(species[1], 0, N_SPECIES - 1)]   # [4,6]
    e_maxhp, e_stats = _stats(base[:, None, :], jnp.broadcast_to(sp6[:, None, :], (4, K, 6)), k_nat)   # [4,K],[4,K,5]
    e_frac = m[1, :, 3].astype(F32) / 100.0                                         # public HP %
    e_gr = grounded(types[1][:, None, :], k_ab, k_item, gravity, smack[1][:, None], magnet[1][:, None])   # [4,K]
    e_spe = e_stats[..., 4] * _boost(boosts[1, :, 4])[:, None] * _spe_mod(
        k_item, k_ab, e_gone[:, None], status[1][:, None], weather, terrain, tailwind[1])               # [4,K]
    trick_room = _trick_room(obs)

    def faster(sa, sb):
        return jnp.where(trick_room, (sa < sb).astype(F32), (sa > sb).astype(F32)) + 0.5 * (sa == sb)

    def first(pa, sa, pb, sb):
        """P(a acts before b): priority, then speed (Trick Room), ties 1/2."""
        return jnp.where(pa > pb, 1.0, jnp.where(pa < pb, 0.0, faster(sa, sb)))

    tgt = jnp.asarray(TARGET)
    # spread moves hitting the ally too (allAdjacent) count it as a target (0.75 whenever > 1 target)
    nt_out = n_foes[1] + jnp.where(tgt[o_moves] == ids.TARGET_ALLADJACENT, n_foes[0] - 1, 0)          # [4,4]
    nt_in = n_foes[0] + jnp.where(tgt[k_moves] == ids.TARGET_ALLADJACENT, n_foes[1] - 1, 0)           # [4,K,M]
    o_pr = move_priority(o_moves, o_ab[:, None], o_frac[:, None], terrain, o_gr[:, None])             # [4,4]
    e_pr = move_priority(k_moves, k_ab[..., None], e_frac[:, None, None], terrain, e_gr[..., None])   # [4,K,M]
    psy = terrain == ids.COND_PSYCHICTERRAIN
    blk_ab = jnp.asarray(PRIORITY_BLOCK_AB if PRIORITY_BLOCK_AB else [-99], I32)
    # own mon b's move j into opponent row e, skeleton k: [4 own, 4 moves, 4 opp, K]
    lo, hi, imm = damage(o_moves[:, :, None, None], types[0][:, None, None, None, :], o_stats[:, None, None, None, :],
                         boosts[0][:, None, None, None, :], o_item[:, None, None, None], o_ab[:, None, None, None],
                         burn[0][:, None, None, None], types[1][None, None, :, None, :], e_stats[None, None],
                         jnp.broadcast_to(boosts[1][None, None, :, None, :], (1, 1, 4, K, 7)), k_item[None, None],
                         k_ab[None, None], e_maxhp[None, None], e_frac[None, None, :, None], weather,
                         phys_scr[1], spec_scr[1], nt_out[:, :, None, None], terrain=terrain, gravity=gravity,
                         a_hp_frac=o_frac[:, None, None, None], a_fainted=fainted[0],
                         a_status=status[0][:, None, None, None], d_status=status[1][None, None, :, None],
                         a_species=species[0][:, None, None, None], d_species=species[1][None, None, :, None],
                         a_grounded=o_gr[:, None, None, None], d_grounded=e_gr[None, None], fairy_aura=fairy_aura)
    # priority moves fail into a grounded target in Psychic Terrain or one with Armor Tail / Queenly Majesty
    o_prio = (o_pr > 0)[:, :, None, None]
    blocked = o_prio & ((psy & e_gr) | jnp.isin(k_ab, blk_ab))[None, None]
    dmg_mv = (jnp.asarray(_T["move_category"], I32)[jnp.clip(o_moves, 0, N_MOVES - 1)] != ids.CAT_STATUS)
    imm = imm | (blocked & dmg_mv[:, :, None, None])
    w = p[None, None] * ~blocked                                                    # a blocked move does nothing
    # Focus Sash / Sturdy: a single hit from full HP leaves 1 HP
    e_sash = (k_item == ids.ITEM_FOCUSSASH) | (k_ab == A["sturdy"])                                 # [4,K]
    o_multi = jnp.asarray(MULTI)[jnp.clip(o_moves, 0, N_MOVES - 1)]                                  # [4,4]
    out_nosash = ~(e_sash[None, None] & (e_frac >= 0.999)[None, None, :, None] & ~o_multi[:, :, None, None])
    out_dmg = (w * (lo + hi) / 2.0).sum(-1) / jnp.maximum(e_frac, 1e-3)[None, None]   # [4,4,4] frac cur
    out_ko = (w * _p_ko(lo, hi, e_frac[None, None, :, None]) * out_nosash).sum(-1)
    out_2hko = (w * _p_2hko(lo, hi, e_frac[None, None, :, None])).sum(-1)
    out_imm = (p[None, None] * imm).sum(-1)
    lo, hi = lo * ~blocked, hi * ~blocked                                           # (opp features' combined KO)
    # opponent row e's skeleton-k move j into own mon b: [4 opp, K, M moves, 4 own]
    lo2, hi2, _ = damage(k_moves[:, :, :, None], types[1][:, None, None, None, :], e_stats[:, :, None, None, :],
                         boosts[1][:, None, None, None, :], k_item[:, :, None, None], k_ab[:, :, None, None],
                         burn[1][:, None, None, None], types[0][None, None, None, :, :], o_stats[None, None, None],
                         boosts[0][None, None, None], o_item[None, None, None], o_ab[None, None, None],
                         o_maxhp[None, None, None], o_frac[None, None, None], weather, phys_scr[0], spec_scr[0],
                         nt_in[..., None], terrain=terrain, gravity=gravity, a_hp_frac=e_frac[:, None, None, None],
                         a_fainted=fainted[1], a_status=status[1][:, None, None, None],
                         d_status=status[0][None, None, None], a_species=species[1][:, None, None, None],
                         d_species=species[0][None, None, None], a_grounded=e_gr[:, :, None, None],
                         d_grounded=o_gr[None, None, None], fairy_aura=fairy_aura)
    own_blk = jnp.any(active[0] & jnp.isin(o_ab, blk_ab))                           # my side's Armor Tail ...
    blocked2 = (e_pr > 0)[..., None] & ((psy & o_gr)[None, None, None] | own_blk)
    lo2, hi2 = jnp.where(blocked2, 0.0, lo2), jnp.where(blocked2, 0.0, hi2)
    j2 = jnp.argmax(hi2, 2)                                                         # best move per skeleton [4,K,4]
    best_hi2 = hi2.max(2)
    best_lo2 = jnp.take_along_axis(lo2, j2[:, :, None], 2)[:, :, 0]
    sel2 = j2[:, :, None, :] == jnp.arange(hi2.shape[2])[None, None, :, None]       # one-hot best move [4,K,M,4]
    multi2 = (sel2 & jnp.asarray(MULTI)[jnp.clip(k_moves, 0, N_MOVES - 1)][..., None]).any(2)
    o_sash = ((o_item == ids.ITEM_FOCUSSASH) | (o_ab == A["sturdy"])) & (o_frac >= 0.999)            # [4]
    in_nosash = ~(o_sash[None, None] & ~multi2)
    in_dmg = (p[:, :, None] * (best_lo2 + best_hi2) / 2.0).sum(1) / jnp.maximum(o_frac, 1e-3)[None]   # [4 opp,4 own]
    in_ko = (p[:, :, None] * _p_ko(best_lo2, best_hi2, o_frac[None, None]) * in_nosash).sum(1)
    in_2hko = (p[:, :, None] * _p_2hko(best_lo2, best_hi2, o_frac[None, None])).sum(1)
    in_lo, in_hi = (p[:, :, None] * best_lo2).sum(1), (p[:, :, None] * best_hi2).sum(1)  # [4 opp,4 own] max-HP units
    # move order: the foe's best move (per skeleton, into this mon) against my move j / my best move into the foe
    e_pr_best = (sel2 * e_pr[..., None]).sum(2)                                    # [4,K,4]
    own_first = (p[None, None] * first(o_pr[:, :, None, None], o_spe[:, None, None, None],
                                       jnp.transpose(e_pr_best, (2, 0, 1))[:, None], e_spe[None, None])).sum(-1)
    o_pr_best = jnp.take_along_axis(o_pr[:, :, None], jnp.argmax(out_dmg, 1)[:, None], 1)[:, 0]    # [4 own,4 opp]
    opp_faster = (p[:, :, None] * first(e_pr_best, e_spe[:, :, None], o_pr_best.T[:, None], o_spe[None, None])
                  ).sum(1)                                                          # [4 opp,4 own]
    e_blk = (p * jnp.isin(k_ab, blk_ab)).sum(-1)                                    # [4] P(foe row has Armor Tail ..)
    # own mon b's move j into own mon c (the ally): [4 own, 4 moves, 4 own]; Telepathy blocks ally damage
    nt_ally = jnp.where(tgt[o_moves] == ids.TARGET_ALLADJACENT, n_foes[1] + 1, 1)                     # [4,4]
    lo3, hi3, imm3 = damage(o_moves[:, :, None], types[0][:, None, None, :], o_stats[:, None, None, :],
                            boosts[0][:, None, None, :], o_item[:, None, None], o_ab[:, None, None],
                            burn[0][:, None, None], types[0][None, None], o_stats[None, None], boosts[0][None, None],
                            o_item[None, None], o_ab[None, None], o_maxhp[None, None], o_frac[None, None], weather,
                            phys_scr[0], spec_scr[0], nt_ally[:, :, None], terrain=terrain, gravity=gravity,
                            a_hp_frac=o_frac[:, None, None], a_fainted=fainted[0], a_status=status[0][:, None, None],
                            d_status=status[0][None, None], a_species=species[0][:, None, None],
                            d_species=species[0][None, None], a_grounded=o_gr[:, None, None],
                            d_grounded=o_gr[None, None], fairy_aura=fairy_aura)
    can_ally = jnp.isin(tgt[o_moves], jnp.asarray(ALLY_TARGETS))[:, :, None]                         # [4,4,1]
    tele = (o_ab == AB_TELEPATHY)[None, None, :] & (hi3 > 0)
    lo3, hi3 = (jnp.where(can_ally & ~tele, x, 0.0) for x in (lo3, hi3))
    imm3 = can_ally & (imm3 | tele)
    hits_ally = (tgt[o_moves] == ids.TARGET_ALLADJACENT).astype(F32)                                 # [4,4]
    ally_dmg = (lo3 + hi3) / 2.0 / jnp.maximum(o_frac, 1e-3)[None, None]
    ally_ko, ally_2hko = _p_ko(lo3, hi3, o_frac[None, None]), _p_2hko(lo3, hi3, o_frac[None, None])

    # field slots -> rows
    def row_at(s, j):
        sel = present[s] & (pos[s] == j)
        return jnp.argmax(sel), jnp.any(sel)
    foe = [row_at(1, j) for j in range(2)]
    me = [row_at(0, j) for j in range(2)]
    cl = lambda x: jnp.clip(x, 0.0, 2.0)                                            # noqa: E731

    # per own active slot, per move, per target (foe 0, foe 1, ally):
    #   foe: [expected damage / current HP, P(KO), immune, P(user first), P(2HKO)]
    #   ally: [expected damage / current HP, P(KO), immune, hits the ally automatically (spread), P(2HKO)]
    move_f = []
    for i in range(2):
        bi, oki = me[i]
        ci, okc = me[1 - i]
        rows = []
        for j in range(4):
            tg = []
            for t, (e, oke) in enumerate(foe):
                # the target's partner's Armor Tail / Queenly Majesty also blocks a priority move
                e2, ok2 = foe[1 - t]
                q = jnp.where(ok2 & (o_pr[bi, j] > 0), e_blk[e2], 0.0)
                tg.append(jnp.where(oki & oke, jnp.stack([
                    cl(out_dmg[bi, j, e]) * (1 - q), out_ko[bi, j, e] * (1 - q),
                    1.0 - (1.0 - out_imm[bi, j, e]) * (1.0 - q * dmg_mv[bi, j]), own_first[bi, j, e],
                    out_2hko[bi, j, e] * (1 - q)]), 0.0))
            tg.append(jnp.where(oki & okc, jnp.stack([cl(ally_dmg[bi, j, ci]), ally_ko[bi, j, ci],
                                                      imm3[bi, j, ci].astype(F32), hits_ally[bi, j],
                                                      ally_2hko[bi, j, ci]]), 0.0))
            rows.append(jnp.stack(tg))
        move_f.append(jnp.stack(rows))
    move_f = jnp.stack(move_f)                                                      # [2,4,3,5]

    own_f = []
    for b in range(4):
        f = []
        for (e, oke) in foe:
            ok = oke & present[0, b]
            f += [jnp.where(ok, cl(in_dmg[e, b]), 0.0), jnp.where(ok, in_ko[e, b], 0.0),
                  jnp.where(ok, opp_faster[e, b], 0.0)]
        for (e, oke) in foe:
            ok = oke & present[0, b]
            f += [jnp.where(ok, cl(out_dmg[b, :, e].max()), 0.0), jnp.where(ok, out_ko[b, :, e].max(), 0.0),
                  jnp.where(ok, 1.0 - opp_faster[e, b], 0.0)]
        for (e, oke) in foe:
            f.append(jnp.where(oke & present[0, b], in_2hko[e, b], 0.0))
        # both foe actives' best moves into this mon together (expected skeleton rolls)
        clo = sum(jnp.where(oke, in_lo[e, b], 0.0) for (e, oke) in foe)
        chi = sum(jnp.where(oke, in_hi[e, b], 0.0) for (e, oke) in foe)
        f.append(jnp.where(present[0, b], _p_ko(clo, chi, o_frac[b]), 0.0))
        own_f.append(jnp.stack(f))
    own_f = jnp.stack(own_f)                                                        # [4,15]

    # the opponent's belief probability of each planning move class (redirection, Fake Out, Helping Hand, Wide /
    # Quick Guard, Protect-likes, Tailwind / Trick Room)
    k_cls = jnp.asarray(MOVE_CLASS)[jnp.clip(k_moves, 0, N_MOVES - 1)].max(2)       # [4,K,C]
    p_cls = (p[:, :, None] * k_cls).sum(1)                                          # [4,C]
    shown1 = m[1, :, 0] > 0
    opp_f = []
    for e in range(4):
        f = []
        for (bi, oki) in me:
            ok = oki & present[1, e]
            f += [jnp.where(ok, cl(in_dmg[e, bi]), 0.0), jnp.where(ok, in_ko[e, bi], 0.0),
                  jnp.where(ok, cl(out_dmg[bi, :, e].max()), 0.0), jnp.where(ok, out_ko[bi, :, e].max(), 0.0)]
        # my actives' best (expected) move into this foe: 2HKO each; both together, per skeleton
        clo, chi = 0.0, 0.0
        for (bi, oki) in me:
            jb = jnp.argmax(out_dmg[bi, :, e])
            ok = oki & present[1, e]
            f.append(jnp.where(ok, (p[e] * _p_2hko(lo[bi, jb, e], hi[bi, jb, e], e_frac[e])).sum(), 0.0))
            clo = clo + jnp.where(oki, lo[bi, jb, e], 0.0)
            chi = chi + jnp.where(oki, hi[bi, jb, e], 0.0)
        f.append(jnp.where(present[1, e], (p[e] * _p_ko(clo, chi, e_frac[e])).sum(), 0.0))
        f += [jnp.where(shown1[e], p_cls[e, c], 0.0) for c in range(len(MOVE_CLASSES))]
        opp_f.append(jnp.stack(f))
    opp_f = jnp.stack(opp_f)                                                        # [4,17]
    clean = lambda x: jnp.nan_to_num(x.astype(F32), nan=0.0, posinf=0.0, neginf=0.0)   # noqa: E731
    return KnowledgeObs(move=clean(move_f), own=clean(own_f), opp=clean(opp_f))


def _merge_revealed(skel, rev):
    """skel [..., K, 4], rev [..., 4] (0 = none): each revealed move missing from a skeleton takes, in order, one of
    the skeleton's slots whose move was not revealed (a set has 4 moves, so there are always enough): an off-prior
    set still shows what it used."""
    rev = rev[..., None, :]                                                         # [..., 1, 4]
    missing = (rev > 0) & ~(rev[..., :, None] == skel[..., None, :]).any(-1)        # [..., K, 4] per revealed r
    free = ~((skel[..., :, None] == rev[..., None, :]) & (rev[..., None, :] > 0)).any(-1)   # [..., K, 4] per slot s
    rm = jnp.where(missing, jnp.cumsum(missing, -1) - 1, -1)                        # rank among the missing
    rf = jnp.where(free, jnp.cumsum(free, -1) - 1, -2)                              # rank among the free slots
    take = rm[..., None, :] == rf[..., :, None]                                     # [..., K, s, r]
    fill = (take * jnp.broadcast_to(rev, missing.shape)[..., None, :]).sum(-1)
    return jnp.where(take.any(-1), fill, skel)


def _pw(obs, cond):
    """A field pseudo-weather (Gravity, Trick Room ...) is active: obs.field bits after weather / terrain columns."""
    from vgcjax.battle import state as S
    k = cond - ids.PW_BASE
    return obs.field[4 + k] > 0 if 0 <= k < S.NPW else jnp.asarray(False)


def _vol(obs, name):
    """bool[2, 4]: a public volatile of each mon row (obs.vol, vgcjax/env/obs.py VOL_FIELDS)."""
    from vgcjax.env import obs as OB
    if name not in OB.VOL_FIELDS or not hasattr(obs, "vol"):
        return jnp.zeros((2, 4), bool)
    return obs.vol[..., OB.VOL_FIELDS.index(name)] > 0


def _spe_mod(item, ab, gone, status, weather, terrain, tailwind):
    """Speed multiplier (PS getStat('spe') / onModifySpe): Choice Scarf, Iron Ball, Unburden (item gone), weather /
    terrain doublers, Quick Feet, paralysis, Tailwind."""
    st = status > 0
    mul = jnp.where(item == ids.ITEM_CHOICESCARF, 1.5, 1.0) * jnp.where(item == ids.ITEM_IRONBALL, 0.5, 1.0)
    mul = mul * jnp.where((ab == A["unburden"]) & gone & (item == 0), 2.0, 1.0)
    dbl = ((ab == A["chlorophyll"]) & (weather == ids.COND_SUNNYDAY)) | (
        (ab == A["swiftswim"]) & (weather == ids.COND_RAINDANCE)) | (
        (ab == A["sandrush"]) & (weather == ids.COND_SANDSTORM)) | (
        (ab == A["slushrush"]) & (weather == ids.COND_SNOWSCAPE)) | (
        (ab == A["surgesurfer"]) & (terrain == ids.COND_ELECTRICTERRAIN))
    mul = mul * jnp.where(dbl, 2.0, 1.0)
    qf = ab == A["quickfeet"]
    mul = mul * jnp.where(qf & st, 1.5, 1.0) * jnp.where((status == ids.COND_PAR) & ~qf, 0.5, 1.0)
    return mul * jnp.where(tailwind, 2.0, 1.0)


def _trick_room(obs):
    """Trick Room is active (field pseudo-weather bits after weather / terrain columns)."""
    from vgcjax.battle import state as S
    k = ids.COND_TRICKROOM - ids.PW_BASE if hasattr(ids, "PW_BASE") else None
    if k is None or not (0 <= k < S.NPW):
        return jnp.asarray(False)
    return obs.field[4 + k] > 0
