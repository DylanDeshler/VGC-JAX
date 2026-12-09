"""Own-mon stats in the observation are the request's baseStoredStats (PS: sim/pokemon.ts:1180-1186, 1429), not
storedStats: Transform / Power Split / Speed Swap must not leak the opponent's stats. Eager, no engine compile."""
import jax.numpy as jnp
import numpy as np

from vgcjax.battle import state as S
from vgcjax.core import stats as ST
from vgcjax.core.dex import load_tables_np
from vgcjax.data import ids
from vgcjax.env.obs import own_stats


def _calc(sp, sp6, nat):
    t = load_tables_np()
    return np.asarray(ST.calc_stats(t["species_base_stats"][sp], sp6, t["nature_plus"][nat], t["nature_minus"][nat])[1])


def _mons(species, base_species, transformed, stats):
    m = S.empty_mons()
    sp6 = jnp.array([2, 32, 0, 0, 0, 32], jnp.int8)
    return m.replace(species=m.species.at[0, 1].set(species), base_species=m.base_species.at[0, 1].set(base_species),
                     transformed=m.transformed.at[0, 1].set(transformed), sp=m.sp.at[0, 1].set(sp6),
                     nature=m.nature.at[0, 1].set(3), stats=m.stats.at[0, 1].set(jnp.array(stats, jnp.int16)))


def test_transformed_shows_pre_transform_stats():
    ditto, target = ids.SPECIES_DITTO, ids.SPECIES_GARCHOMP
    m = _mons(target, ditto, True, [999, 999, 999, 999, 999])        # storedStats = the target's
    np.testing.assert_array_equal(np.asarray(own_stats(m, 0, 1)), _calc(ditto, np.array([2, 32, 0, 0, 0, 32]), 3))


def test_untransformed_ignores_stored_stat_swaps():
    sp = ids.SPECIES_GARCHOMP
    want = _calc(sp, np.array([2, 32, 0, 0, 0, 32]), 3)
    m = _mons(sp, sp, False, list(want[:4]) + [1])                   # e.g. after Speed Swap
    np.testing.assert_array_equal(np.asarray(own_stats(m, 0, 1)), want)
