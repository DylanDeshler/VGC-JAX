"""Entity-token transformer policy for doubles (flax.linen). Input: one player's Obs (vgcjax/env/obs.py), or a BObs
(train/belief_obs.py: Obs + the Bo1 belief about the opponent's sheet). Output: preview logits, factorised doubles
action, value.

Tokens (41 + nothing else, fixed order):
  0      CLS (learned): read by the value head and every action query
  1      meta    phase embedding + symlog(meta)
  2      field   weather / terrain embeddings (condition ids) + symlog(rest)
  3-4    side    own, opponent (symlog side conditions)
  5-16   sheet   own 6 then opponent 6: species / item / ability / nature / gender / move (sum of 4) embeddings, brought
                 code, revealed, a sheet-slot embedding (side*6 + i, shared with mon / event refs); own sheets add
                 symlog(own[6,18]) (exact stats, SPs, HP, PP). use_belief: opponent sheets add the belief-weighted
                 embedding sum_k p_k (item + ability + nature + sum of 4 moves of skeleton k), with the same tables as
                 the revealed ids, plus Dense(SP posterior mean / std, flags) (train/belief_obs.py BeliefObs)
  17-24  mon     own 4 (brought order b) then opponent 4: species / item / ability / last-move / status embeddings,
                 field-slot embedding, sheet-slot embedding, HP fraction, symlog(boosts and the rest)
  25-40  events  last 16 public events: kind / move / actor-ref / target-ref embeddings, symlog(age, v1, v2, flags)
Embedding vocabularies are vgcjax.data.ids sizes x `vocab_headroom`, rounded up to 64, so new content (ids appended
by datagen) needs no architecture change, only a fine-tune of the new rows.

Encoder: depth x pre-RMSNorm blocks (bias-free multi-head self-attention, SwiGLU MLP), final RMSNorm.
Heads:
  value     MLP(h_CLS) -> scalar
  preview   360 ordered (lead-left, lead-right, back, back) choices of sheet indices: logit(o) = sum_p s[o_p, p]
            + <u_o0, v_o1> + <w_o0 + w_o1, z_o2 + z_o3>, all from own sheet tokens; masked by masks_preview
  slot A    query q_A = MLP([h_CLS, h_active-mon(slot 0), slot embedding]); move logits from MLP([q, move embedding,
            h_sheet(active)]) -> 6 (3 targets x Mega) per move slot (action 6m + 2t + mega), switch logits by pointer
            <q, h_own-mon_b> (action 24 + b), pass from Dense(q). Masked by slot[0] & (exists b: slot[1][b] & pair_ok)
  slot B    the same head on q_B + Embed29(a) (conditioned on A's sampled action), masked by slot[1] & pair_ok[a, :]
"""
from __future__ import annotations

import math

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from train import belief_obs as BO
from train import knowledge as KN
from vgcjax.data import ids
from vgcjax.env import actions as A

NA = A.NA
PREV = np.asarray(A.PREVIEW_ORDERS, np.int32)        # [360, 4]
NEG = -1e9


def vocab(n, headroom):
    return int(math.ceil(n * headroom / 64.0) * 64)


def symlog(x):
    x = x.astype(jnp.float32)
    return jnp.sign(x) * jnp.log1p(jnp.abs(x))


class RMSNorm(nn.Module):
    eps: float = 1e-6

    @nn.compact
    def __call__(self, x):
        g = self.param("scale", nn.initializers.ones, (x.shape[-1],))
        x32 = x.astype(jnp.float32)
        return (x32 * jax.lax.rsqrt(jnp.mean(x32 ** 2, -1, keepdims=True) + self.eps) * g).astype(x.dtype)


class Block(nn.Module):
    d: int
    heads: int
    mlp_ratio: float
    dtype: jnp.dtype

    @nn.compact
    def __call__(self, x):
        T, d = x.shape[-2], self.d
        hd = d // self.heads
        h = RMSNorm()(x)
        qkv = nn.Dense(3 * d, use_bias=False, dtype=self.dtype, name="qkv")(h)
        q, k, v = jnp.split(qkv.reshape(x.shape[:-1] + (3, self.heads, hd)), 3, axis=-3)
        q, k, v = q[..., 0, :, :], k[..., 0, :, :], v[..., 0, :, :]               # [..., T, H, hd]
        att = jnp.einsum("...qhd,...khd->...hqk", q, k).astype(jnp.float32) / math.sqrt(hd)
        att = jax.nn.softmax(att, axis=-1).astype(self.dtype)
        o = jnp.einsum("...hqk,...khd->...qhd", att, v).reshape(x.shape[:-1] + (d,))
        x = x + nn.Dense(d, use_bias=False, dtype=self.dtype, name="proj")(o)
        h = RMSNorm()(x)
        hid = int(self.mlp_ratio * d * 2 / 3 / 8) * 8
        ab = nn.Dense(2 * hid, use_bias=False, dtype=self.dtype, name="w12")(h)
        a, b = jnp.split(ab, 2, axis=-1)
        x = x + nn.Dense(d, use_bias=False, dtype=self.dtype, name="w3")(nn.silu(a) * b)
        return x


class SafeEmbed(nn.Module):
    """nn.Embed with every id clamped into [0, num_embeddings - 1]: JAX's out-of-bounds gather fills NaN, so an
    unexpected id (a sentinel, an effect id from another space) would silently poison the forward pass."""
    num_embeddings: int
    features: int

    @nn.compact
    def __call__(self, idx):
        table = self.param("embedding", nn.initializers.normal(0.02), (self.num_embeddings, self.features))
        return jnp.take(table, jnp.clip(jnp.asarray(idx, jnp.int32), 0, self.num_embeddings - 1), axis=0)


# HL-Gauss value head (Farebrother et al. 2024, "Stop Regressing"): the value is a categorical distribution over
# value_bins equal bins on [VMIN, VMAX] (returns are in [-1, 1]: win / loss / draw, gamma 1, no shaping; the margin
# keeps targets at +-1 from being truncated), trained with cross-entropy against a Gaussian of std
# HL_SIGMA_FRAC x bin width centred on the target, integrated over the bins.
VMIN, VMAX = -1.2, 1.2
HL_SIGMA_FRAC = 0.75


def value_centers(n):
    w = (VMAX - VMIN) / n
    return VMIN + w * (jnp.arange(n, dtype=jnp.float32) + 0.5)


def hl_gauss_target(g, n):
    """f32[..., n] HL-Gauss target distribution of scalar targets g [...]."""
    w = (VMAX - VMIN) / n
    sigma = HL_SIGMA_FRAC * w
    edges = VMIN + w * jnp.arange(n + 1, dtype=jnp.float32)
    g = jnp.clip(g, VMIN, VMAX)[..., None].astype(jnp.float32)
    cdf = jax.scipy.special.ndtr((edges - g) / sigma)
    p = cdf[..., 1:] - cdf[..., :-1]
    return p / jnp.maximum(cdf[..., -1:] - cdf[..., :1], 1e-8)


class Policy(nn.Module):
    d_model: int = 256
    depth: int = 6
    n_heads: int = 8
    mlp_ratio: float = 4.0
    use_belief: bool = False
    vocab_headroom: float = 1.5
    dtype: str = "float32"
    value_bins: int = 0          # > 0: HL-Gauss categorical value head over [VMIN, VMAX] (value = its mean); 0: scalar
    use_knowledge: bool = False  # game-knowledge inputs (train/knowledge.py): species / move descriptors, damage / KO /
                                 # speed features on the mon tokens and the move logits

    def setup(self):
        dt = jnp.dtype(self.dtype)
        d = self.d_model
        hr = self.vocab_headroom
        E = lambda n, name: SafeEmbed(vocab(n, hr), d, name=name)  # noqa
        self.e_species = E(len(ids.SPECIES), "e_species")
        self.e_move = E(len(ids.MOVES), "e_move")
        self.e_item = E(len(ids.ITEMS), "e_item")
        self.e_ability = E(len(ids.ABILITIES), "e_ability")
        self.e_cond = E(len(ids.CONDITIONS), "e_cond")          # status / weather / terrain ids
        self.e_effect = E(ids.NEFFECT, "e_effect")              # PublicEvent effect ids (moves, abilities, items,
                                                                # conditions: the record's `move` field)
        self.e_nature = SafeEmbed(64, d)
        self.e_small = SafeEmbed(64, d)  # gender/brought/revealed/phase
        self.e_ref = SafeEmbed(16, d)    # sheet slot side*6+i (+1 = none)
        self.e_tok = SafeEmbed(8, d)     # token type
        self.e_evkind = SafeEmbed(64, d)
        self.e_fslot = SafeEmbed(4, d)   # field position -1/0/1
        self.cls = self.param("cls", nn.initializers.normal(0.02), (d,))
        self.l_meta = nn.Dense(d, dtype=dt)
        self.l_field = nn.Dense(d, dtype=dt)
        self.l_side = nn.Dense(d, dtype=dt)
        self.l_sheet = nn.Dense(d, dtype=dt)
        self.l_own = nn.Dense(d, dtype=dt)
        self.l_belief = nn.Dense(d, dtype=dt) if self.use_belief else None
        self.g_belief = self.param("g_belief", nn.initializers.ones, (d,)) if self.use_belief else None
        self.l_mon = nn.Dense(d, dtype=dt)
        self.l_event = nn.Dense(d, dtype=dt)
        self.blocks = [Block(d, self.n_heads, self.mlp_ratio, dt, name=f"block{i}") for i in range(self.depth)]
        self.norm = RMSNorm()
        # heads
        self.v1 = nn.Dense(d, dtype=dt)
        self.v2 = nn.Dense(max(self.value_bins, 1), kernel_init=nn.initializers.zeros)
        self.q1 = nn.Dense(d, dtype=dt)
        self.q2 = nn.Dense(d, dtype=dt)
        self.e_slot = SafeEmbed(2, d)
        self.e_act = SafeEmbed(NA, d)
        self.mv1 = nn.Dense(d, dtype=dt)
        self.mv2 = nn.Dense(6, kernel_init=nn.initializers.zeros)
        self.sw_q = nn.Dense(d, use_bias=False, dtype=dt)
        self.sw_k = nn.Dense(d, use_bias=False, dtype=dt)
        self.pass_l = nn.Dense(1, kernel_init=nn.initializers.zeros)
        self.pv_s = nn.Dense(4, kernel_init=nn.initializers.zeros)
        self.pv_uv = nn.Dense(4 * 32, kernel_init=nn.initializers.normal(0.01))
        if self.use_knowledge:   # zero-initialised: a fresh layer starts as a no-op (old checkpoints resume exactly)
            Z = lambda name: nn.Dense(d, use_bias=False, kernel_init=nn.initializers.zeros, dtype=dt, name=name)  # noqa
            self.l_spd, self.l_mvd = Z("l_spd"), Z("l_mvd")
            self.l_kn_own, self.l_kn_opp, self.l_kn_mv = Z("l_kn_own"), Z("l_kn_opp"), Z("l_kn_mv")
            self.l_vol = Z("l_vol")                                     # public volatiles per mon (obs.vol)

    # ---------------------------------------------------------------- encoder
    def sp_emb(self, sp):
        e = self.e_species(sp)
        return e + self.l_spd(KN.species_desc(sp)).astype(e.dtype) if self.use_knowledge else e

    def mv_emb(self, mv):
        e = self.e_move(mv)
        return e + self.l_mvd(KN.move_desc(mv)).astype(e.dtype) if self.use_knowledge else e

    def knowledge(self, obs, belief=None):
        """KnowledgeObs (train/knowledge.py) or None."""
        if not self.use_knowledge:
            return None
        obs, belief = BO.unwrap(obs, belief)
        return KN.knowledge(obs, belief)

    def encode(self, obs, belief=None, kn=None):
        """obs: one player's Obs or BObs (no batch dims; vmap outside). Returns tokens [41, d]."""
        if kn is None:
            kn = self.knowledge(obs, belief)
        obs, belief = BO.unwrap(obs, belief)
        i32 = lambda x: x.astype(jnp.int32)  # noqa: E731
        d = self.d_model
        meta = obs.meta
        t_meta = self.e_small(jnp.clip(i32(meta[0]), 0, 7) + 16) + self.l_meta(symlog(meta))
        f = obs.field
        t_field = self.e_cond(jnp.clip(i32(f[0]), 0, None)) + self.e_cond(jnp.clip(i32(f[2]), 0, None)) \
            + self.l_field(symlog(f))
        t_side = self.l_side(symlog(obs.side))                                                      # [2,d]
        sh = obs.sheet                                                                              # [2,6,11]
        ref = jnp.arange(12).reshape(2, 6)
        t_sheet = (self.sp_emb(i32(sh[..., 0])) + self.e_item(i32(sh[..., 1])) + self.e_ability(i32(sh[..., 2]))
                   + self.e_nature(jnp.clip(i32(sh[..., 3]), 0, 63)) + self.e_small(jnp.clip(i32(sh[..., 4]), 0, 3))
                   + jnp.sum(self.mv_emb(i32(sh[..., 5:9])), axis=-2)
                   + self.e_small(jnp.clip(i32(sh[..., 9]), 0, 3) + 4) + self.e_small(jnp.clip(i32(sh[..., 10]), 0, 1) + 8)
                   + self.e_ref(ref + 1) + self.l_sheet(symlog(sh[..., 9:])))
        own = obs.own.astype(jnp.float32)
        hpf = own[:, 11] / jnp.maximum(own[:, 12], 1.0)
        t_sheet = t_sheet.at[0].add(self.l_own(jnp.concatenate([symlog(own), hpf[:, None]], -1)))
        if self.l_belief is not None and belief is not None:
            t_sheet = t_sheet.at[1].add(self.belief_tokens(belief))
        mon = obs.mon                                                                               # [2,4,22]
        side_idx = jnp.arange(2)[:, None]
        present = mon[..., 0] > 0
        mref = jnp.where(present, side_idx * 6 + jnp.clip(i32(mon[..., 1]), 0, 5) + 1, 0)
        mf = mon.astype(jnp.float32)
        mhp = mf[..., 3] / jnp.maximum(mf[..., 5], 1.0)
        t_mon = (self.sp_emb(i32(mon[..., 8])) + self.e_item(i32(mon[..., 9])) + self.e_ability(i32(mon[..., 10]))
                 + self.mv_emb(jnp.clip(i32(mon[..., 11]), 0, None)) + self.e_cond(jnp.clip(i32(mon[..., 6]), 0, None))
                 + self.e_fslot(jnp.clip(i32(mon[..., 2]) + 1, 0, 3)) + self.e_ref(mref)
                 + self.l_mon(jnp.concatenate([symlog(mon), mhp[..., None], mf[..., 13:20] / 6.0], -1)))
        if kn is not None:
            t_mon = t_mon + jnp.stack([self.l_kn_own(kn.own), self.l_kn_opp(kn.opp)]).astype(t_mon.dtype)
        if self.use_knowledge:
            t_mon = t_mon + self.l_vol(symlog(obs.vol)).astype(t_mon.dtype)
        t_mon = t_mon * present[..., None]
        ev = obs.events                                                                             # [16,8]
        age = jnp.where(ev[:, 1] > 0, meta[1].astype(jnp.float32) - ev[:, 0], 0.0)
        t_ev = (self.e_evkind(jnp.clip(i32(ev[:, 1]), 0, 63)) + self.e_effect(i32(ev[:, 4]))
                + self.e_ref(jnp.clip(i32(ev[:, 2]) + 1, 0, 15)) + 0.5 * self.e_ref(jnp.clip(i32(ev[:, 3]) + 1, 0, 15))
                + self.l_event(jnp.concatenate([symlog(age)[:, None], symlog(ev[:, 5:8])], -1)))
        toks = jnp.concatenate([self.cls[None], t_meta[None], t_field[None], t_side, t_sheet.reshape(12, d),
                                t_mon.reshape(8, d), t_ev], 0)
        types = np.array([0, 1, 2, 3, 3] + [4] * 12 + [5] * 8 + [6] * 16)
        x = (toks + self.e_tok(jnp.asarray(types))).astype(jnp.dtype(self.dtype))
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x).astype(jnp.float32)

    def belief_tokens(self, bel):
        """[6, d] additive belief features for the opponent's sheet tokens."""
        i32 = lambda x: jnp.clip(x.astype(jnp.int32), 0, None)  # noqa: E731
        ek = (self.e_item(i32(bel.item)) + self.e_ability(i32(bel.ability))
              + self.e_nature(jnp.clip(i32(bel.nature), 0, 63)) + jnp.sum(self.mv_emb(i32(bel.moves)), axis=-2))
        mix = jnp.einsum("sk,skd->sd", bel.p.astype(jnp.float32), ek.astype(jnp.float32))       # [6,d]
        num = jnp.concatenate([bel.sp_mean, bel.sp_std, bel.flags], -1).astype(jnp.float32)    # [6,14]
        return self.g_belief * mix + self.l_belief(num)

    # ---------------------------------------------------------------- heads
    def value_logits(self, h):
        """f32[value_bins] (or [1]: the scalar value)."""
        return self.v2(nn.gelu(self.v1(h[0]))).astype(jnp.float32)

    def value(self, h):
        z = self.value_logits(h)
        if self.value_bins:
            return jnp.sum(jax.nn.softmax(z) * value_centers(self.value_bins))
        return z[0]

    def preview_logits(self, h, obs):
        hs = h[5:11]                                                                                # own sheets [6,d]
        s = self.pv_s(hs)                                                                           # [6,4]
        u, v, w, z = jnp.split(self.pv_uv(hs), 4, axis=-1)                                          # [6,32] each
        o = jnp.asarray(PREV)
        lg = (s[o[:, 0], 0] + s[o[:, 1], 1] + s[o[:, 2], 2] + s[o[:, 3], 3]
              + jnp.sum(u[o[:, 0]] * v[o[:, 1]], -1) + jnp.sum((w[o[:, 0]] + w[o[:, 1]]) * (z[o[:, 2]] + z[o[:, 3]]), -1))
        return lg

    def slot_queries(self, h, obs, kn=None):
        """q[2, d] for field slots 0 / 1, the per-slot active mon's move ids [2,4], its sheet token [2,d] and the
        knowledge move features [2, 4, 12] (zeros without knowledge)."""
        mon = obs.mon[0]                                                                            # own [4,22]
        pos = mon[:, 2].astype(jnp.int32)
        own_mon_h = h[17:21]
        qs, mids, shs = [], [], []
        for k in range(2):
            sel = ((pos == k) & (mon[:, 0] > 0)).astype(jnp.float32)                                # [4]
            hm = sel @ own_mon_h
            sheet_i = jnp.clip(jnp.sum(sel * mon[:, 1].astype(jnp.float32)).astype(jnp.int32), 0, 5)
            qs.append(self.q2(nn.gelu(self.q1(jnp.concatenate([h[0], hm, self.e_slot(jnp.asarray(k))])))))
            mids.append(obs.sheet[0, sheet_i, 5:9].astype(jnp.int32))
            shs.append(h[5 + sheet_i] * jnp.any(sel > 0))
        kmv = kn.move.reshape(2, 4, -1) if kn is not None else jnp.zeros((2, 4, KN.D_MOVE_FEAT), jnp.float32)
        return jnp.stack(qs), jnp.stack(mids), jnp.stack(shs), kmv

    def slot_logits(self, q, mids, hsheet, h, kmv=None):
        """29 logits for one slot from query q [d]; kmv [4, 12] knowledge features of the slot's 4 moves."""
        me = self.mv_emb(mids)                                                                      # [4,d]
        pre = self.mv1(jnp.concatenate([jnp.broadcast_to(q, (4, q.shape[-1])), me,
                                        jnp.broadcast_to(hsheet, (4, q.shape[-1]))], -1))
        if self.use_knowledge and kmv is not None:
            pre = pre + self.l_kn_mv(kmv).astype(pre.dtype)
        f = nn.gelu(pre)
        lm = self.mv2(f).reshape(24)                                                                # 6m + 2t + mega
        sw = self.sw_k(h[17:21]) @ self.sw_q(q) / math.sqrt(self.d_model)                          # [4]
        return jnp.concatenate([lm, sw, self.pass_l(q)])

    def __call__(self, obs, belief=None):
        """Init helper: all heads on one obs."""
        kn = self.knowledge(obs, belief)
        h = self.encode(obs, belief, kn)
        q, mids, hs, kmv = self.slot_queries(h, obs, kn)
        return (self.value(h), self.preview_logits(h, obs), self.slot_logits(q[0], mids[0], hs[0], h, kmv[0]),
                self.slot_logits(q[1] + self.e_act(jnp.asarray(0)), mids[1], hs[1], h, kmv[1]))

    def heads(self, obs, belief=None):
        """(h, value, preview logits [360], slot-A logits [29], (q, mids, hs) for slot B)."""
        kn = self.knowledge(obs, belief)
        h = self.encode(obs, belief, kn)
        qmh = self.slot_queries(h, obs, kn)
        q, mids, hs, kmv = qmh
        return h, self.value(h), self.preview_logits(h, obs), self.slot_logits(q[0], mids[0], hs[0], h, kmv[0]), qmh

    def slot_b_logits(self, h, qmh, a):
        q, mids, hs, kmv = qmh
        return self.slot_logits(q[1] + self.e_act(a), mids[1], hs[1], h, kmv[1])


# -------------------------------------------------------------------------------------------------------------------
# distribution helpers (single obs; vmap outside)

def _masked_logp(logits, mask):
    mask = jnp.where(jnp.any(mask), mask, True)            # no legal action (CONT / DONE): uniform, env ignores it
    lg = jnp.where(mask, logits, NEG)
    return jax.nn.log_softmax(lg), mask


def _entropy(logp, mask):
    p = jnp.exp(logp)
    return -jnp.sum(jnp.where(mask, p * logp, 0.0))


def _kl_uniform(logp, mask):
    """Forward KL(U || pi) over legal actions = -mean_legal log pi - log n (zero-avoiding)."""
    n = jnp.maximum(jnp.sum(mask), 1)
    return -jnp.sum(jnp.where(mask, logp, 0.0)) / n - jnp.log(n.astype(jnp.float32))


def slot_a_mask(obs):
    return obs.masks_slot[0] & jnp.any(obs.masks_slot[1][None, :] & obs.masks_pair, axis=1)


def act(model, params, obs, key, belief=None, greedy=False):
    """Sample one player's action. Returns (env action i32, logp, value)."""
    h, v, lp_prev, la, qmh = model.apply(params, obs, belief, method=Policy.heads)
    k1, k2, k3 = jax.random.split(key, 3)
    is_prev = obs.meta[0] == 0
    lpp, _ = _masked_logp(lp_prev, obs.masks_preview)
    lpa, _ = _masked_logp(la, slot_a_mask(obs))
    pick = (lambda k, lp: jnp.argmax(lp)) if greedy else (lambda k, lp: jax.random.categorical(k, lp))
    p_idx = pick(k1, lpp)
    a = pick(k2, lpa)
    lb = model.apply(params, h, qmh, a, method=Policy.slot_b_logits)
    lpb, _ = _masked_logp(lb, obs.masks_slot[1] & obs.masks_pair[a])
    b = pick(k3, lpb)
    action = jnp.where(is_prev, p_idx, a * NA + b).astype(jnp.int32)
    logp = jnp.where(is_prev, lpp[p_idx], lpa[a] + lpb[b])
    return action, logp, v


def evaluate(model, params, obs, action, belief=None, with_stats=False):
    """(logp, entropy, kl_to_uniform, value) of a stored env action. with_stats: also (is_preview, log_n_legal), the
    log of the legal-choice count the entropy is bounded by (preview: log #orders; battle: log #slot-A actions +
    log #slot-B actions given the stored A), for the normalised-entropy diagnostic."""
    h, v, lp_prev, la, qmh = model.apply(params, obs, belief, method=Policy.heads)
    is_prev = obs.meta[0] == 0
    lpp, mp = _masked_logp(lp_prev, obs.masks_preview)
    lpa, ma = _masked_logp(la, slot_a_mask(obs))
    a = jnp.clip(action // NA, 0, NA - 1)
    b = jnp.clip(action % NA, 0, NA - 1)
    lb = model.apply(params, h, qmh, a, method=Policy.slot_b_logits)
    lpb, mb = _masked_logp(lb, obs.masks_slot[1] & obs.masks_pair[a])
    p_idx = jnp.clip(action, 0, 359)
    logp = jnp.where(is_prev, lpp[p_idx], lpa[a] + lpb[b])
    ent = jnp.where(is_prev, _entropy(lpp, mp), _entropy(lpa, ma) + _entropy(lpb, mb))
    klu = jnp.where(is_prev, _kl_uniform(lpp, mp), _kl_uniform(lpa, ma) + _kl_uniform(lpb, mb))
    if with_stats:
        ln = lambda m: jnp.log(jnp.maximum(jnp.sum(m), 1).astype(jnp.float32))  # noqa: E731
        vlog = model.apply(params, h, method=Policy.value_logits)
        return logp, ent, klu, v, is_prev, jnp.where(is_prev, ln(mp), ln(ma) + ln(mb)), vlog
    return logp, ent, klu, v


INTRO_PREVIEW_K = 5     # preview orders kept by introspect
INTRO_A_K = 3           # slot-A actions whose slot-B distributions introspect evaluates (joint top-k)
INTRO_JOINT_K = 5


def introspect(model, params, obs, action, belief=None):
    """Policy introspection of one player's decision (replay capture; single obs, vmap outside): the distributions
    `act` samples from, at the stored env action. Returns a dict:
      value, is_preview
      preview_top / preview_top_logp   [5] best preview orders (index into PREVIEW_ORDERS) and log-probs
      entropy_preview, log_n_preview   entropy of the masked preview distribution and log #legal orders
      logp_a [29]                      slot-A log-probs (illegal: -inf-like NEG-softmax mass ~ -1e9)
      logp_b [29]                      slot-B log-probs given the sampled A (action // 29)
      top_a [3], logp_b_top [3, 29]    the 3 most likely A's and slot B given each (joint top-k)
      joint_a / joint_b / joint_logp [5]  joint top-5 over (A in top_a) x B
      entropy, log_n                   the decision's entropy (preview, or slot A + slot B | sampled A) and its bound
    """
    h, v, lp_prev, la, qmh = model.apply(params, obs, belief, method=Policy.heads)
    is_prev = obs.meta[0] == 0
    lpp, mp = _masked_logp(lp_prev, obs.masks_preview)
    lpa, ma = _masked_logp(la, slot_a_mask(obs))
    a = jnp.clip(action // NA, 0, NA - 1)
    b_mask = lambda aa: obs.masks_slot[1] & obs.masks_pair[aa]  # noqa: E731
    lpb, mb = _masked_logp(model.apply(params, h, qmh, a, method=Policy.slot_b_logits), b_mask(a))
    pv_logp, pv_top = jax.lax.top_k(lpp, INTRO_PREVIEW_K)
    la_top, top_a = jax.lax.top_k(lpa, INTRO_A_K)
    lpb_top = jax.vmap(lambda aa: _masked_logp(model.apply(params, h, qmh, aa, method=Policy.slot_b_logits),
                                               b_mask(aa))[0])(top_a)                            # [3, 29]
    joint = (la_top[:, None] + lpb_top).reshape(-1)
    j_logp, j_idx = jax.lax.top_k(joint, INTRO_JOINT_K)
    ln = lambda m: jnp.log(jnp.maximum(jnp.sum(m), 1).astype(jnp.float32))  # noqa: E731
    ent_p = _entropy(lpp, mp)
    return dict(value=v, is_preview=is_prev, preview_top=pv_top.astype(jnp.int16), preview_top_logp=pv_logp,
                entropy_preview=ent_p, log_n_preview=ln(mp), logp_a=lpa, logp_b=lpb, top_a=top_a.astype(jnp.int16),
                logp_b_top=lpb_top, joint_a=top_a[j_idx // NA].astype(jnp.int16), joint_b=(j_idx % NA).astype(jnp.int16),
                joint_logp=j_logp, entropy=jnp.where(is_prev, ent_p, _entropy(lpa, ma) + _entropy(lpb, mb)),
                log_n=jnp.where(is_prev, ln(mp), ln(ma) + ln(mb)))


def value_only(model, params, obs, belief=None):
    return model.apply(params, obs, belief, method=lambda m, o, b: m.value(m.encode(o, b)))


def count_params(params):
    return int(sum(np.prod(x.shape) for x in jax.tree_util.tree_leaves(params)))
