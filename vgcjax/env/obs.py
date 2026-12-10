"""Observations (08 §4, ADR-022): information-state only, canonical frame (index 0 = observer, 1 = opponent).

Hidden from the observer about the opponent: SP spread and exact stats, exact HP (PS Champions percentage rule only),
unrevealed brought mons and bench order, PP, RNG. Under open team sheets (default) the opponent's six sets are public.
Under EngineConfig.closed_sheets (Bo1) the opponent's sheet rows show species and gender (team preview) and only the
items / abilities / moves revealed by PublicEvents (State.events.rev, vgcjax/battle/revealed.py; moves in reveal
order, never the sheet's slot order); natures stay hidden; a 12th sheet column holds the known bits (1 item, 2
ability, 4 << j move j; own rows 63). The opponent's brought-mon rows then show the revealed sheet item (0 once a
public item loss was seen) and ability instead of the current ones (except after Mega Evolution: the Mega forme's single
ability is public), and can_mega = 0 (a held mega stone is hidden).
Timed effects (weather, terrain, side conditions) show the observer's counter: the true turns left when the observer
knows the source's item (own mon; opponent with open sheets or a revealed item), else the Champions counter counted
from the condition's base duration until that runs out, then the true remainder (shown_duration; a hidden Light Clay
/ weather rock / Terrain Extender never shows before the base count expires). The opponent's mon rows show
the species of the protocol details (apparent_species: Greninja-Bond reads 'Greninja'; closed sheets also in the sheet
rows, as '|poke|' shows it) and, under Illusion, the disguise's identity (see observe). Own rows keep the truth.
External rebuilds of this observation (the arena tracker) follow docs/design/08-rl-interface.md §4.4.
`events` holds the last 16 PublicEvents (03 §4.7, vgcjax/battle/events.py) in the observer's frame: refs become
side_rel * 6 + sheet index (brought order is hidden), [spread] slot bits are side-swapped for player 1.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct

from vgcjax.battle import events as EV
from vgcjax.battle import state as S
from vgcjax.battle.events import hp_public  # noqa: F401  (re-exported)

I16, I32 = jnp.int16, jnp.int32


@struct.dataclass
class Obs:
    meta: jax.Array        # i16[8]: phase, turn, turns_to_cap, mega_available, must_act slot0/1, mid_turn, opp_mega_used
    field: jax.Array       # i16[4 + 2*NPW]: weather, shown turns left, terrain, shown turns left, pw bits/durations
    side: jax.Array        # i16[2, 3 + NSC]: mons left, fainted count, mega used, side-condition shown turns left
    sheet: jax.Array       # i16[2, 6, 11 (+1 known bits if closed_sheets)]: species, item, ability, nature, gender,
                           #   moves[4], brought(0 unk/1 yes/2 no), revealed
    own: jax.Array         # i16[6, 18]: (self only, by sheet idx) stats[5], sp[6], hp, maxhp, pp[4], brought_pos
    mon: jax.Array         # i16[2, 4, 22]: per brought mon of each side (opponent: zeros until revealed)
    events: jax.Array      # i16[16, 8]: last public events [t, kind, actor, target, move, v1, v2, flags]
    masks_slot: jax.Array  # bool[2, 29]
    masks_pair: jax.Array  # bool[29, 29]
    masks_preview: jax.Array  # bool[360]
    vol: jax.Array         # i16[2, 4, NVOL]: public volatiles of each mon row (same row order as `mon`), VOL_FIELDS


MON_FIELDS = ("present", "sheet", "slot", "hp", "hp_colour", "maxhp_known", "status", "fainted", "species", "item",
              "ability", "last_move", "active_turns", "boosts0", "boosts1", "boosts2", "boosts3", "boosts4", "boosts5",
              "boosts6", "can_mega", "is_active")


# Public volatiles (each starts / ends with a '-start' / '-end' / '-activate' protocol line, so both players see
# them): presence 0/1, except perishsong = the perish count PS shows ('-start|perishN'). Then the toxic stage (the
# residual damage multiplier, public: one per shown residual) and stall (a Protect-like succeeded last turn: the
# next one has a 1/3 chance).
VOL_PUBLIC = ("substitute", "taunt", "encore", "disable", "confusion", "leechseed", "yawn", "saltcure", "torment",
              "healblock", "perishsong", "partiallytrapped", "focusenergy", "attract", "curse", "syrupbomb",
              "magnetrise", "smackdown", "aquaring", "ingrain", "charge", "flashfire", "stockpile", "mustrecharge",
              "noretreat", "octolock", "dragoncheer", "glaiverush", "throatchop", "imprison")
VOL_FIELDS = VOL_PUBLIC + ("tox_stage", "stall")
NVOL = len(VOL_FIELDS)


def _vol_index():
    from vgcjax.data import ids
    return [ids.CONDITIONS.index(c) - ids.VOL_BASE if c in ids.CONDITIONS else -1 for c in VOL_PUBLIC]


def public_volatiles(m, s, b):
    """i32[NVOL] VOL_FIELDS of mon (s, b) from the engine state."""
    from vgcjax.data import ids
    from vgcjax.effects import conditions as CO
    out = []
    for c, k in zip(VOL_PUBLIC, _vol_index()):
        if k < 0:
            out.append(jnp.asarray(0, I32))
            continue
        on = ((m.vol_bits[s, b, k // 32] >> (k % 32)) & 1).astype(I32)
        if c == "perishsong":
            on = on * jnp.maximum(m.vol_dur[s, b, k].astype(I32), 1)
        out.append(on)
    tox = (m.status[s, b] == ids.COND_TOX)
    out.append(jnp.where(tox, m.status_state[s, b, CO.slot_of("tox", "stage")].astype(I32), 0))
    k = ids.COND_STALL - ids.VOL_BASE
    out.append(((m.vol_bits[s, b, k // 32] >> (k % 32)) & 1).astype(I32))
    return jnp.stack(out)


# PS: sim/pokemon.ts:557-563 getUpdatedDetails: the details ('|poke|', '|switch|', '|detailschange|' ...) of these
# formes name the base species, so a player never sees them on the opponent's side until the forme changes.
_DETAILS_AS_BASE = (("GRENINJABOND", "GRENINJA"), ("ROCKRUFFDUSK", "ROCKRUFF"))


def _apparent_table():
    import numpy as np
    from vgcjax.data import ids
    t = np.arange(len(ids.SPECIES), dtype=np.int32)
    for a, b in _DETAILS_AS_BASE:
        if hasattr(ids, f"SPECIES_{a}") and hasattr(ids, f"SPECIES_{b}"):
            t[getattr(ids, f"SPECIES_{a}")] = getattr(ids, f"SPECIES_{b}")
    return t


APPARENT_SPECIES = _apparent_table()


def _stat_tables():
    from vgcjax.core.dex import load_tables_np
    t = load_tables_np()
    return t["species_base_stats"], t["nature_plus"], t["nature_minus"]


def _mega_ability_table():
    """i32[n_species]: a Mega forme's (only) ability, 0 for every other species. Mega Evolution is public ('-mega',
    'detailschange') and the Mega forme has a single ability, so the client knows the new ability at once (PS:
    sim/battle-actions.ts:1952-1970 runMegaEvo -> setAbility(species.abilities[0])."""
    import numpy as np
    from vgcjax.core.dex import load_tables_np
    t = load_tables_np()
    out = np.zeros(t["species_abilities"].shape[0], np.int32)
    mg = t["species_mega"][..., 1].reshape(-1)
    mg = mg[mg > 0]
    out[mg] = t["species_abilities"][mg, 0]
    return out


MEGA_ABILITY = _mega_ability_table()


def own_stats(m, p, b):
    """The stats a player's request shows for its own mon (PS: sim/pokemon.ts:1180-1186 getSwitchRequestData reads
    baseStoredStats). setSpecies writes baseStoredStats only when not transforming (sim/pokemon.ts:1429), so it is the
    current species' calculated stats, or the pre-Transform species' while transformed; storedStats changes (Transform,
    Power Split / Guard Split, Speed Swap, Power Trick) never show, which would otherwise leak the opponent's stats."""
    from vgcjax.core import stats as ST
    base_t, plus_t, minus_t = (jnp.asarray(x) for x in _stat_tables())
    sp = jnp.where(m.transformed[p, b], m.base_species[p, b], m.species[p, b]).astype(I32)
    nat = m.nature[p, b].astype(I32)
    _, stats = ST.calc_stats(base_t[sp], m.sp[p, b].astype(I32), plus_t[nat], minus_t[nat])
    return stats


def apparent_species(sp):
    """The species a player sees in the protocol details (Greninja-Bond -> Greninja)."""
    return jnp.asarray(APPARENT_SPECIES)[jnp.asarray(sp, I32)]


def shown_duration(dur, ext):
    """Turns left as Pokemon Champions shows them to a player who does not know the source's item: counted from the condition's
    base duration while that has not run out (elapsed < base, i.e. dur > ext), so a hidden extension (Light Clay,
    the weather rocks, Terrain Extender: ext = durationCallback result - base duration) does not show; once the base
    count has run out with the effect still up, the true remainder. dur = the engine's remaining duration."""
    dur = jnp.asarray(dur, I32)
    ext = jnp.asarray(ext, I32)
    return jnp.where(dur > ext, dur - ext, dur)


def observe(st: S.State, player, cfg, masks) -> Obs:
    """Observation for `player` (0/1). `masks` = requests.legal_masks(st, dex)."""
    p = jnp.asarray(player, I32)
    o = 1 - p
    sides_order = jnp.stack([p, o])
    m = st.mons
    sd = st.sides
    meta = st.meta
    turns_to_cap = jnp.maximum(cfg.max_turns - meta.turn.astype(I32), 0)
    slot_masks = masks["slot"][p]
    must = jnp.stack([jnp.sum(slot_masks[k].astype(I32)) > 1 for k in range(2)])
    mega_av = jnp.any(m.can_mega[p]) & ~sd.mega_used[p]
    meta_v = jnp.stack([meta.phase.astype(I32), meta.turn.astype(I32), turns_to_cap, mega_av.astype(I32),
                        must[0].astype(I32), must[1].astype(I32), meta.mid_turn.astype(I32),
                        sd.mega_used[o].astype(I32)]).astype(I16)
    closed = cfg.closed_sheets
    from vgcjax.battle import revealed as RV
    rv = RV.revealed(st) if closed else None
    known = RV.known_bits(rv) if closed else None    # [2, 6]

    def knows_item(src):
        """Whether `player` knows the item the effect's source (ref, -1 none) held: its own mons always; the
        opponent's with open sheets (the sheet lists it; item changes are public); with closed sheets once the
        sheet slot's item has been revealed (State.events.rev)."""
        src = jnp.asarray(src, I32)
        side, b = jnp.clip(src, 0, 7) // 4, jnp.clip(src, 0, 7) % 4
        opp = jnp.asarray(True)
        if closed:
            sh = jnp.clip(sd.brought_sheet_idx[side, b].astype(I32), 0, 5)
            opp = rv.item[side, sh] != 0
        return (src >= 0) & ((side == p) | opp)

    def counter(dur, ext, src):
        """The observer's counter: the true remainder when it knows whether the effect was extended, else the
        default-duration countdown (shown_duration)."""
        return jnp.where(knows_item(src), jnp.asarray(dur, I32), shown_duration(dur, ext))

    f = st.field
    pw_on = ((f.pw_bits >> jnp.arange(S.NPW, dtype=jnp.uint32)) & 1).astype(I32)
    # pseudo-weathers: every durationCallback is a constant in the format, so the remaining duration is public as is
    field_v = jnp.concatenate([jnp.stack([f.weather.astype(I32), counter(f.weather_state[0], f.dur_ext[0], f.dur_src[0]),
                                          f.terrain.astype(I32),
                                          counter(f.terrain_state[0], f.dur_ext[1], f.dur_src[1])]),
                               pw_on, f.pw_state[:, 0].astype(I32)]).astype(I16)
    side_rows = []
    for s in (p, o):
        on = ((sd.side_cond_bits[s] >> jnp.arange(S.NSC, dtype=jnp.uint32)) & 1) == 1
        side_rows.append(jnp.concatenate([jnp.stack([sd.pokemon_left[s].astype(I32), sd.total_fainted[s].astype(I32),
                                                     sd.mega_used[s].astype(I32)]),
                                          jnp.where(on, jnp.maximum(jax.vmap(counter)(
                                              sd.side_cond_state[s, :, 0], sd.side_cond_ext[s],
                                              sd.side_cond_src[s]), 1), 0)]))
    side_v = jnp.stack(side_rows).astype(I16)
    team = st.team
    revealed = m.previously_switched_in > 0          # has been on the field
    # Illusion (opponent side): a disguised mon (Events.alias >= 0) is shown as its disguise A everywhere: its row
    # takes A's identity (sheet index, species, item, ability, can_mega) and keeps its own battle state (HP%, status,
    # boosts, position ...); A's own row is hidden meanwhile and the disguised mon has no row of its own.
    # PS keeps pokemon.illusion on a Zoroark after it returns to the bench (Events.alias mirrors it): the disguise
    # counts only while the disguised mon is active; a benched disguised mon has no row (showing it would reveal the
    # Zoroark, and the disguise's real owner may be on the field meanwhile).
    alias_all = st.events.alias.astype(I32).reshape(2, 4)[o]                  # [4] refs (-1 = itself)
    act_o = m.is_active[o]
    alias_o = jnp.where(act_o, alias_all, -1)
    ident_b, vis_o = [], []
    for b in range(4):
        a = alias_o[b]
        ident_b.append(jnp.where(a >= 0, a % 4, b))
        shown_as = (alias_o == o * 4 + b) & revealed[o]                        # an active disguised mon shows as b
        vis_o.append(revealed[o, b] & ~jnp.any(shown_as) & ~((alias_all[b] >= 0) & ~act_o[b]))
    ident_b = jnp.stack(ident_b)                                               # [4] brought idx whose identity shows
    vis_o = jnp.stack(vis_o)                                                   # [4] opponent rows shown
    sheet_app_o = sd.brought_sheet_idx[o].astype(I32)[ident_b]                 # [4] apparent sheet index
    sheet_rows = []
    for k, s in enumerate((p, o)):
        brought_sheet = sd.brought_sheet_idx[s].astype(I32)        # [4]
        rows = []
        for i in range(6):
            in_brought = jnp.any(brought_sheet == i)
            b = jnp.argmax(brought_sheet == i)
            rev = in_brought & revealed[s, b] if k == 0 else jnp.any(vis_o & (sheet_app_o == i))
            # self knows the brought set; for the opponent only revealed mons are known to be brought
            brought_code = jnp.where(k == 0, jnp.where(in_brought, 1, 2),
                                     jnp.where(rev, 1, jnp.where(meta.phase == S.PREVIEW, 0, 0)))
            if closed and k == 1:                    # Bo1: only what PublicEvents revealed
                head = jnp.stack([apparent_species(team.species[s, i]), rv.item[s, i].astype(I32),
                                  rv.ability[s, i].astype(I32), jnp.asarray(0, I32), team.gender[s, i].astype(I32)])
                mv = rv.moves[s, i].astype(I32)
            else:
                head = jnp.stack([team.species[s, i], team.item[s, i], team.ability[s, i], team.nature[s, i],
                                  team.gender[s, i]]).astype(I32)
                mv = team.moves[s, i].astype(I32)
            tail = [brought_code, rev.astype(I32)]
            if closed:
                tail.append(known[s, i] if k == 1 else jnp.asarray(63, I32))
            rows.append(jnp.concatenate([head, mv, jnp.stack(tail)]))
        sheet_rows.append(jnp.stack(rows))
    sheet_v = jnp.stack(sheet_rows).astype(I16)
    own_rows = []
    for i in range(6):
        b = jnp.argmax(sd.brought_sheet_idx[p] == i)
        inb = jnp.any(sd.brought_sheet_idx[p] == i)
        pos = jnp.argmax(sd.ps_order[p] == b)
        own_rows.append(jnp.where(inb, jnp.concatenate([own_stats(m, p, b).astype(I32), m.sp[p, b].astype(I32),
                                                        jnp.stack([m.hp[p, b], m.maxhp[p, b]]).astype(I32),
                                                        m.pp[p, b].astype(I32), pos[None].astype(I32)]), 0))
    own_v = jnp.stack(own_rows).astype(I16)
    mon_rows, vol_rows = [], []
    for k, s in enumerate((p, o)):
        rows, vrows = [], []
        for b in range(4):
            vis = (k == 0) | vis_o[b]
            ib = b if k == 0 else ident_b[b]                 # whose identity the row shows (Illusion)
            pos = jnp.where(sd.active[s, 0] == b, 0, jnp.where(sd.active[s, 1] == b, 1, -1))
            pct, colour = hp_public(m.hp[s, b], m.maxhp[s, b])
            hp = jnp.where(k == 0, m.hp[s, b].astype(I32), pct)
            item, ability, can_mega = m.item[s, ib].astype(I32), m.ability[s, ib].astype(I32), m.can_mega[s, ib]
            sheet_b = sd.brought_sheet_idx[s, ib].astype(I32)
            species = m.species[s, b].astype(I32) if k == 0 else apparent_species(m.species[s, ib])
            if closed and k == 1:
                sh = jnp.maximum(sheet_b, 0)
                item = jnp.where((rv.taint[s, sh] & RV.T_GONE) != 0, 0, rv.item[s, sh].astype(I32))
                mab = jnp.asarray(MEGA_ABILITY)[m.species[s, ib].astype(I32)]
                ability = jnp.where(mab > 0, mab, rv.ability[s, sh].astype(I32))   # a Mega's ability is public
                can_mega = jnp.zeros((), bool)
            row = jnp.concatenate([jnp.stack([jnp.asarray(1, I32), sheet_b, pos,
                                              hp, jnp.where(k == 0, 0, colour),
                                              jnp.where(k == 0, m.maxhp[s, b].astype(I32), 100),
                                              m.status[s, b].astype(I32), m.fainted[s, b].astype(I32),
                                              species, item,
                                              ability, m.last_move[s, b].astype(I32),
                                              m.active_turns[s, b].astype(I32)]),
                                   m.boosts[s, b].astype(I32),
                                   jnp.stack([can_mega.astype(I32), m.is_active[s, b].astype(I32)])])
            rows.append(jnp.where(vis, row, 0))
            vrows.append(jnp.where(vis & m.is_active[s, b], public_volatiles(m, s, b), 0))
        rows, vrows = jnp.stack(rows), jnp.stack(vrows)
        if k == 1:
            # opponent: canonical order by sheet index, unrevealed last (brought / bench order is hidden)
            key = jnp.where(vis_o, sheet_app_o, 99)
            order = jnp.argsort(key, stable=True)
            rows, vrows = rows[order], vrows[order]
        mon_rows.append(rows)
        vol_rows.append(vrows)
    mon_v = jnp.stack(mon_rows).astype(I16)
    vol_v = jnp.stack(vol_rows).astype(I16)
    return Obs(meta=meta_v, field=field_v, side=side_v, sheet=sheet_v, own=own_v, mon=mon_v,
               events=observe_events(st, p), masks_slot=masks["slot"][p], masks_pair=masks["pair_ok"][p],
               masks_preview=masks["preview"][p], vol=vol_v)


def observe_events(st: S.State, p, k: int = 16):
    """Last k PublicEvents in player p's frame (see module docstring)."""
    ev = EV.last_k(st, k).astype(I32)

    def conv(r):
        side = jnp.clip(r // 4, 0, 1)
        sheet = st.sides.brought_sheet_idx[side, jnp.clip(r % 4, 0, 3)].astype(I32)
        return jnp.where(r >= 0, (side ^ p) * 6 + sheet, -1)
    slots = ev[:, 5]
    swapped = ((slots & 3) << 2) | ((slots >> 2) & 3)
    v1 = jnp.where((ev[:, 1] == EV.EV_MOVE) & (p == 1), swapped, slots)
    ev = ev.at[:, 2].set(conv(ev[:, 2])).at[:, 3].set(conv(ev[:, 3])).at[:, 5].set(v1)
    return jnp.where(ev[:, 1:2] == EV.EV_NONE, 0, ev).astype(I16)
