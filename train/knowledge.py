"""Game-knowledge features for the policy: what a player computes before choosing (types, stats, damage, KO chances,
speed order), from the observation and the Bo1 belief only (no hidden information, no engine call).

The policy otherwise sees species / moves / items / abilities as learned id embeddings and would have to discover the
type chart, base stats, move power and damage from reward alone. Here they are given:

  descriptors   species: type multi-hot [20] + base stats / 100 [6]; move: type one-hot [20], category [3], base
                power / 100, priority / 5, accuracy / 100, spread, multi-hit average, contact-free flags
  damage        an approximate Lv50 damage calc in floats (base damage formula, STAB / Adaptability, type
                effectiveness incl. the immunity abilities, spread 0.75, sun / rain, burn, attack / defence boosts,
                Choice Band / Specs / Life Orb / Assault Vest / Expert Belt, Huge / Pure Power, Multiscale, Thick Fat,
                Filter / Solid Rock, Fur Coat, resist berries, type-boost items, Hustle, Slow Start, Guts, Knock Off, Body Press / Psyshock / Foul
                Play stat overrides, screens, multi-hit average, rolls
                0.85..1.00). It is a feature, not the engine: fixed-damage and variable-power moves read 0 / their
                listed power, and rarer modifiers are ignored.
  belief        the opponent's attacker / defender is a mixture over the belief skeletons k (item, ability, nature,
                moves) with p_k and the SP posterior mean; their HP is the public percentage. Own mons are exact.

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


def damage(move, a_types, a_stats, a_boosts, a_item, a_ability, a_burn, d_types, d_stats, d_boosts, d_item,
           d_ability, d_maxhp, d_hp_frac, weather, screens_phys, screens_spec, n_targets):
    """Approximate (min, max) damage as a fraction of the defender's max HP, and immune. Broadcasts over leading
    dims. stats5 order atk def spa spd spe; boosts7 atk def spa spd spe acc eva."""
    mv = jnp.clip(move.astype(I32), 0, N_MOVES - 1)
    bp = jnp.asarray(_T["move_bp"], F32)[mv]
    cat = jnp.asarray(_T["move_category"], I32)[mv]
    mt = jnp.asarray(_T["move_type"], I32)[mv]
    phys = cat == ids.CAT_PHYSICAL
    a_ab, d_ab, a_it, d_it = (jnp.asarray(x, I32) for x in (a_ability, d_ability, a_item, d_item))
    # stat overrides (index hp 0, atk 1, def 2 ...): Body Press attacks with Def, Psyshock / Psystrike hit Def,
    # Foul Play uses the target's Atk and boosts
    off_ovr = jnp.asarray(_T["move_override_off_stat"], I32)[mv]
    def_ovr = jnp.asarray(_T["move_override_def_stat"], I32)[mv]
    foul = jnp.asarray(_T["move_override_off_pokemon"], I32)[mv] > 0
    a_k = jnp.where(off_ovr > 0, off_ovr - 1, jnp.where(phys, 0, 2))
    d_k = jnp.where(def_ovr > 0, def_ovr - 1, jnp.where(phys, 1, 3))
    src_stats = jnp.where(foul[..., None], d_stats, a_stats)
    src_boosts = jnp.where(foul[..., None], d_boosts, a_boosts)
    def pick(x, k):
        sh = jnp.broadcast_shapes(x.shape[:-1], k.shape)
        return jnp.take_along_axis(jnp.broadcast_to(x, sh + x.shape[-1:]), jnp.broadcast_to(k, sh)[..., None], -1)[..., 0]
    atk = pick(src_stats, a_k) * _boost(pick(src_boosts, a_k))
    dfn = pick(d_stats, d_k) * _boost(pick(d_boosts, d_k))
    atk = atk * jnp.where(phys & (a_ab == AB_SLOWSTART), 0.5, 1.0) * jnp.where(
        phys & (a_ab == ids.ABILITY_GUTS) & a_burn, 1.5, 1.0)
    atk = atk * jnp.where(phys & ((a_ab == ids.ABILITY_HUGEPOWER) | (a_ab == ids.ABILITY_PUREPOWER)), 2.0, 1.0)
    atk = atk * jnp.where(phys & (a_it == ids.ITEM_CHOICEBAND), 1.5, 1.0) * jnp.where(
        ~phys & (a_it == ids.ITEM_CHOICESPECS), 1.5, 1.0)
    dfn = dfn * jnp.where(~phys & (d_it == ids.ITEM_ASSAULTVEST), 1.5, 1.0) * jnp.where(
        phys & (d_ab == ids.ABILITY_FURCOAT), 2.0, 1.0)
    bp = bp * jnp.where((mv == MV_KNOCKOFF) & (d_it > 0), 1.5, 1.0) * jnp.where(
        jnp.asarray(BOOST_ITEM)[jnp.clip(a_it, 0, BOOST_ITEM.shape[0] - 1)] == mt, 1.2, 1.0)
    atk = atk * jnp.where(phys & (a_ab == AB_HUSTLE), 1.5, 1.0)
    base = jnp.floor(jnp.floor(22.0 * bp * atk / jnp.maximum(dfn, 1.0)) / 50.0) + 2.0
    eff = jnp.asarray(EFF)[jnp.clip(mt, 0, NT - 1)[..., None], jnp.clip(d_types.astype(I32), 0, NT - 1)].prod(-1)
    immune = (eff == 0.0) | (jnp.asarray(AB_IMMUNE_TYPE)[jnp.clip(d_ab, 0, N_AB - 1)] == mt)
    stab = jnp.where((a_types.astype(I32) == mt[..., None]).any(-1), jnp.where(a_ab == ids.ABILITY_ADAPTABILITY, 2.0,
                                                                                1.5), 1.0)
    sun, rain = weather == ids.COND_SUNNYDAY, weather == ids.COND_RAINDANCE
    wmod = jnp.where(sun & (mt == ids.TYPE_FIRE), 1.5, jnp.where(sun & (mt == ids.TYPE_WATER), 0.5,
                     jnp.where(rain & (mt == ids.TYPE_WATER), 1.5, jnp.where(rain & (mt == ids.TYPE_FIRE), 0.5, 1.0))))
    spread = jnp.where(jnp.asarray(SPREAD)[mv] & (n_targets > 1), 0.75, 1.0)
    burn = jnp.where(a_burn & phys & (a_ab != ids.ABILITY_GUTS), 0.5, 1.0)
    final = jnp.where(a_it == ids.ITEM_LIFEORB, 1.3, 1.0) * jnp.where((a_it == ids.ITEM_EXPERTBELT) & (eff > 1), 1.2, 1.0)
    final = final * jnp.where((d_ab == ids.ABILITY_MULTISCALE) & (d_hp_frac >= 0.999), 0.5, 1.0)
    final = final * jnp.where((d_ab == ids.ABILITY_THICKFAT) & ((mt == ids.TYPE_FIRE) | (mt == ids.TYPE_ICE)), 0.5, 1.0)
    final = final * jnp.where(((d_ab == ids.ABILITY_FILTER) | (d_ab == ids.ABILITY_SOLIDROCK)) & (eff > 1), 0.75, 1.0)
    final = final * jnp.where(jnp.where(phys, screens_phys, screens_spec), 2.0 / 3.0, 1.0)
    rb = jnp.asarray(RESIST_BERRY)[jnp.clip(d_it, 0, RESIST_BERRY.shape[0] - 1)]
    final = final * jnp.where((rb == mt) & ((eff > 1) | (mt == ids.TYPE_NORMAL)) & (rb > 0), 0.5, 1.0)
    dmg = base * spread * wmod * stab * eff * burn * final * jnp.asarray(MULTIHIT)[mv]
    ok = (cat != ids.CAT_STATUS) & (bp > 0) & ~immune
    hi = jnp.where(ok, dmg / jnp.maximum(d_maxhp, 1.0), 0.0)
    return 0.85 * hi, hi, immune & (cat != ids.CAT_STATUS)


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
    species = m[..., 8].astype(I32)
    boosts = m[..., 13:20].astype(F32)
    burn = m[..., 6].astype(I32) == ids.COND_BRN
    par = m[..., 6].astype(I32) == ids.COND_PAR
    types = jnp.asarray(_T["species_types"], I32)[jnp.clip(species, 0, N_SPECIES - 1)]   # [2,4,2]
    weather = obs.field[0].astype(I32)
    side = obs.side.astype(I32)
    scr = lambda s, c: side[s, SIDE(c)] > 0                                         # noqa: E731
    phys_scr = jnp.stack([scr(s, ids.COND_REFLECT) | scr(s, ids.COND_AURORAVEIL) for s in range(2)])
    spec_scr = jnp.stack([scr(s, ids.COND_LIGHTSCREEN) | scr(s, ids.COND_AURORAVEIL) for s in range(2)])
    tailwind = jnp.stack([scr(s, ids.COND_TAILWIND) for s in range(2)])
    n_foes = jnp.stack([jnp.sum(present[s] & (pos[s] >= 0)) for s in range(2)])     # active count per side

    # own mons: exact
    own = obs.own.astype(F32)                                                       # [6,18] by sheet idx
    o_stats = own[sheet_i[0], 0:5]                                                  # [4,5]
    o_maxhp = jnp.maximum(m[0, :, 5].astype(F32), 1.0)
    o_frac = m[0, :, 3].astype(F32) / o_maxhp
    o_item, o_ab = m[0, :, 9].astype(I32), m[0, :, 10].astype(I32)
    o_moves = obs.sheet[0, sheet_i[0], 5:9].astype(I32)                             # [4,4]
    o_spe = o_stats[:, 4] * _boost(boosts[0, :, 4]) * jnp.where(o_item == ids.ITEM_CHOICESCARF, 1.5, 1.0) \
        * jnp.where(tailwind[0], 2.0, 1.0) * jnp.where(par[0], 0.5, 1.0)

    # opponent rows: belief mixture over K skeletons
    osh = sheet_i[1]                                                                # [4]
    if bel is not None:
        p = bel.p[osh].astype(F32)                                                  # [4,K]
        k_item, k_ab, k_nat = bel.item[osh].astype(I32), bel.ability[osh].astype(I32), bel.nature[osh].astype(I32)
        k_moves = bel.moves[osh].astype(I32)                                        # [4,K,4]
        sp6 = jnp.round(bel.sp_mean[osh] * 32.0)                                    # [4,6]
    else:
        p = jnp.ones((4, 1), F32)
        k_item = obs.sheet[1, osh, 1].astype(I32)[:, None]
        k_ab = obs.sheet[1, osh, 2].astype(I32)[:, None]
        k_nat = jnp.zeros((4, 1), I32)
        k_moves = obs.sheet[1, osh, 5:9].astype(I32)[:, None, :]
        sp6 = jnp.zeros((4, 6), F32)
    K = p.shape[1]
    p = p / jnp.maximum(p.sum(-1, keepdims=True), 1e-9)
    # a public item / ability (the mon row) overrides the skeleton's; a consumed item (row 0 after a reveal) stays
    row_item, row_ab = m[1, :, 9].astype(I32), m[1, :, 10].astype(I32)
    k_item = jnp.where(row_item[:, None] > 0, row_item[:, None], k_item)
    k_ab = jnp.where(row_ab[:, None] > 0, row_ab[:, None], k_ab)
    base = jnp.asarray(_T["species_base_stats"], I32)[jnp.clip(species[1], 0, N_SPECIES - 1)]   # [4,6]
    e_maxhp, e_stats = _stats(base[:, None, :], jnp.broadcast_to(sp6[:, None, :], (4, K, 6)), k_nat)   # [4,K],[4,K,5]
    e_frac = m[1, :, 3].astype(F32) / 100.0                                         # public HP %
    e_spe = e_stats[..., 4] * _boost(boosts[1, :, 4])[:, None] * jnp.where(k_item == ids.ITEM_CHOICESCARF, 1.5, 1.0) \
        * jnp.where(tailwind[1], 2.0, 1.0) * jnp.where(par[1], 0.5, 1.0)[:, None]  # [4,K]
    trick_room = _trick_room(obs)

    def faster(sa, sb):
        return jnp.where(trick_room, (sa < sb).astype(F32), (sa > sb).astype(F32)) + 0.5 * (sa == sb)

    tgt = jnp.asarray(TARGET)
    # spread moves hitting the ally too (allAdjacent) count it as a target (0.75 whenever > 1 target)
    nt_out = n_foes[1] + jnp.where(tgt[o_moves] == ids.TARGET_ALLADJACENT, n_foes[0] - 1, 0)          # [4,4]
    nt_in = n_foes[0] + jnp.where(tgt[k_moves] == ids.TARGET_ALLADJACENT, n_foes[1] - 1, 0)           # [4,K,4]
    # own mon b's move j into opponent row e, skeleton k: [4 own, 4 moves, 4 opp, K]
    lo, hi, imm = damage(o_moves[:, :, None, None], types[0][:, None, None, None, :], o_stats[:, None, None, None, :],
                         boosts[0][:, None, None, None, :], o_item[:, None, None, None], o_ab[:, None, None, None],
                         burn[0][:, None, None, None], types[1][None, None, :, None, :], e_stats[None, None],
                         jnp.broadcast_to(boosts[1][None, None, :, None, :], (1, 1, 4, K, 7)), k_item[None, None],
                         k_ab[None, None], e_maxhp[None, None], e_frac[None, None, :, None], weather,
                         phys_scr[1], spec_scr[1], nt_out[:, :, None, None])
    out_dmg = (p[None, None] * (lo + hi) / 2.0).sum(-1) / jnp.maximum(e_frac, 1e-3)[None, None]   # [4,4,4] frac cur
    out_ko = (p[None, None] * _p_ko(lo, hi, e_frac[None, None, :, None])).sum(-1)
    out_2hko = (p[None, None] * _p_2hko(lo, hi, e_frac[None, None, :, None])).sum(-1)
    out_imm = (p[None, None] * imm).sum(-1)
    # opponent row e's skeleton-k move j into own mon b: [4 opp, K, 4 moves, 4 own]
    lo2, hi2, _ = damage(k_moves[:, :, :, None], types[1][:, None, None, None, :], e_stats[:, :, None, None, :],
                         boosts[1][:, None, None, None, :], k_item[:, :, None, None], k_ab[:, :, None, None],
                         burn[1][:, None, None, None], types[0][None, None, None, :, :], o_stats[None, None, None],
                         boosts[0][None, None, None], o_item[None, None, None], o_ab[None, None, None],
                         o_maxhp[None, None, None], o_frac[None, None, None], weather, phys_scr[0], spec_scr[0],
                         nt_in[..., None])
    best_hi2 = hi2.max(2)                                                           # best move per skeleton [4,K,4]
    best_lo2 = jnp.take_along_axis(lo2, jnp.argmax(hi2, 2)[:, :, None], 2)[:, :, 0]
    in_dmg = (p[:, :, None] * (best_lo2 + best_hi2) / 2.0).sum(1) / jnp.maximum(o_frac, 1e-3)[None]   # [4 opp,4 own]
    in_ko = (p[:, :, None] * _p_ko(best_lo2, best_hi2, o_frac[None, None])).sum(1)
    in_2hko = (p[:, :, None] * _p_2hko(best_lo2, best_hi2, o_frac[None, None])).sum(1)
    in_lo, in_hi = (p[:, :, None] * best_lo2).sum(1), (p[:, :, None] * best_hi2).sum(1)  # [4 opp,4 own] max-HP units
    opp_faster = (p[:, :, None] * faster(e_spe[:, :, None], o_spe[None, None])).sum(1)             # [4 opp,4 own]
    # own mon b's move j into own mon c (the ally): [4 own, 4 moves, 4 own]; Telepathy blocks ally damage
    nt_ally = jnp.where(tgt[o_moves] == ids.TARGET_ALLADJACENT, n_foes[1] + 1, 1)                     # [4,4]
    lo3, hi3, imm3 = damage(o_moves[:, :, None], types[0][:, None, None, :], o_stats[:, None, None, :],
                            boosts[0][:, None, None, :], o_item[:, None, None], o_ab[:, None, None],
                            burn[0][:, None, None], types[0][None, None], o_stats[None, None], boosts[0][None, None],
                            o_item[None, None], o_ab[None, None], o_maxhp[None, None], o_frac[None, None], weather,
                            phys_scr[0], spec_scr[0], nt_ally[:, :, None])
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
            for (e, oke) in foe:
                tg.append(jnp.where(oki & oke, jnp.stack([cl(out_dmg[bi, j, e]), out_ko[bi, j, e], out_imm[bi, j, e],
                                                          1.0 - opp_faster[e, bi], out_2hko[bi, j, e]]), 0.0))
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


def _trick_room(obs):
    """Trick Room is active (field pseudo-weather bits after weather / terrain columns)."""
    from vgcjax.battle import state as S
    k = ids.COND_TRICKROOM - ids.PW_BASE if hasattr(ids, "PW_BASE") else None
    if k is None or not (0 <= k < S.NPW):
        return jnp.asarray(False)
    return obs.field[4 + k] > 0
