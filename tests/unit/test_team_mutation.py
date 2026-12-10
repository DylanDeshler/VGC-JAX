"""train/teams.py mutate_team: one usage-weighted edit keeps a meta team a plausible, legal M-D team."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from train import teams as TM

N = 400


@pytest.fixture(scope="module")
def mix():
    return TM.build_mix("impl", "data/teams/real_sheets_md_v1.jsonl", "", verbose=False)


def _team(mix, i):
    return {k: getattr(mix.bank, k)[i] for k in ("species", "item", "ability", "nature", "gender", "moves")}


def test_one_edit_from_species_usage(mix):
    valid = np.flatnonzero(np.asarray(mix.bank.valid) & (np.asarray(mix.source) == TM.SRC_META))
    rng = np.random.default_rng(0)
    idx = rng.choice(valid, N, replace=False)
    mut = jax.jit(lambda k, t: TM.mutate_team(k, t, mix, 1))   # exactly one edit
    mu, iu = np.asarray(mix.move_use), np.asarray(mix.item_use)
    swappable, fixed = np.asarray(mix.item_swappable), np.asarray(mix.species_fixed_item)
    n_item = n_move = n_skip = 0
    for n, i in enumerate(idx):
        t0 = {k: np.asarray(v) for k, v in _team(mix, i).items()}
        t1 = {k: np.asarray(v) for k, v in mut(jax.random.PRNGKey(n), {k: jnp.asarray(v) for k, v in t0.items()}).items()}
        for k in ("species", "ability", "nature", "gender"):
            assert (t0[k] == t1[k]).all(), k
        d_item = np.flatnonzero(t0["item"] != t1["item"])
        d_move = np.argwhere(t0["moves"] != t1["moves"])
        assert len(d_item) + len(d_move) <= 1, (d_item, d_move)
        if len(d_item):
            n_item += 1
            j = d_item[0]
            sp, old, new = t0["species"][j], t0["item"][j], t1["item"][j]
            assert iu[sp, new] > 0, "the new item is one the species holds in the corpus"
            assert swappable[old] and not fixed[sp], "never edits a Mega Stone / itemUser / requiredItem holder"
            held = [x for x in t1["item"] if x]
            assert len(held) == len(set(held)) or len([x for x in t0["item"] if x]) != len(set(x for x in t0["item"] if x)), \
                "Item Clause kept"
        elif len(d_move):
            n_move += 1
            j, m = d_move[0]
            sp, new = t0["species"][j], t1["moves"][j, m]
            assert mu[sp, new] > 0, "the new move is one the species runs in the corpus"
            assert len(set(t1["moves"][j][t1["moves"][j] > 0])) == int((t1["moves"][j] > 0).sum()), "no duplicate move"
        else:
            n_skip += 1
    # both kinds happen, and edits are rarely skipped on real sheets
    assert n_item > N // 5 and n_move > N // 5, (n_item, n_move, n_skip)
    assert n_skip < N // 4, (n_item, n_move, n_skip)


def test_generated_teams_off_by_default():
    import inspect
    assert inspect.signature(TM.sample_pair).parameters["weights"].default[2] == 0.0


def test_one_to_three_edits(mix):
    valid = np.flatnonzero(np.asarray(mix.bank.valid) & (np.asarray(mix.source) == TM.SRC_META))
    idx = np.random.default_rng(1).choice(valid, 300, replace=False)
    mut = jax.jit(lambda k, t: TM.mutate_team(k, t, mix, 3))
    counts = []
    for n, i in enumerate(idx):
        t0 = {k: np.asarray(v) for k, v in _team(mix, i).items()}
        t1 = {k: np.asarray(v) for k, v in mut(jax.random.PRNGKey(n), {k: jnp.asarray(v) for k, v in t0.items()}).items()}
        counts.append(int((t0["item"] != t1["item"]).sum() + (t0["moves"] != t1["moves"]).sum()))
    c = np.bincount(counts, minlength=4)
    assert c[4:].sum() == 0 if len(c) > 4 else True
    assert c[1] > 0 and c[2] > 0 and c[3] > 0, c     # 1..3 edits (an edit can rarely undo / skip: 0 allowed)


def test_usage_weighted_sheet_draws(mix):
    """Within the meta source a sheet is drawn ~ n_appearances ** 0.5 (build_mix default)."""
    app = TM.load_appearances("data/teams/real_sheets_md_v1.jsonl")
    ok = np.asarray(mix.bank.valid) & (np.asarray(mix.source) == TM.SRC_META)
    p = np.where(ok, np.sqrt(app), 0.0)
    p = p / p.sum()
    np.testing.assert_allclose(np.asarray(mix.team_logit)[ok], 0.5 * np.log(app[ok]), rtol=1e-6)
    draw = jax.jit(jax.vmap(lambda k: TM.sample_pair(k, mix, (1.0, 0.0, 0.0), 0)[1]))
    ids = np.concatenate([np.asarray(draw(jax.random.split(jax.random.PRNGKey(c), 250))).reshape(-1)
                          for c in range(8)])                                  # 2,000 pairs in chunks (memory)
    top = int(np.argmax(p))
    exp = p[top] * len(ids)
    assert abs((ids == top).sum() - exp) < 5 * np.sqrt(exp), ((ids == top).sum(), exp)
    singles = ok & (app == 1)
    share = np.isin(ids, np.flatnonzero(singles)).mean()
    assert abs(share - p[singles].sum()) < 0.04, (share, p[singles].sum())
