"""
Hyperparameter search for the pilot PPO setup without recompiling: every coefficient in TrainState.hp (learning rate,
AdamW-group lr multiplier, warm-up, entropy / value / KL-to-uniform coefficients, clip range, target KL, GAE lambda)
is a traced value, so all trials share one compiled train_step / evaluate (the batch shape: --num_envs, --num_steps,
--minibatch_size, model size, is fixed for a sweep; sweep those by separate runs).

Each trial starts from a fresh initialisation (--same_init: the same one for every trial, so differences are the
hyperparameters'), draws hyperparameters from the search space below (log-uniform where marked) and trains for
--trial_updates updates. Then every trial's final policy plays every other one and the random / heuristic bots
(--match_envs battles per pair, seats alternating) and all are rated together (train/elo.py Bradley-Terry fit,
random bot = 0), so trials are ranked on one scale rather than by a noisy single metric. Results: {out_dir}/
trials.jsonl (hyperparameters, training metrics, final evals), elo/ (games + ratings), best.json (the winner's
flags for train/pilot_ppo.py). Short trials favour fast early learners: confirm the top few with longer runs.

$ uv run python train/sweep.py --recipe=smoke --trials=12 --trial_updates=300        # GPU
$ MEM_CAP_GB=8 bash scripts/memguard.sh uv run python train/sweep.py --recipe=mock --trials=4 --trial_updates=40
"""

import os
import sys
import json
import math
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(line_buffering=True)

# -----------------------------------------------------------------------------
recipe = 'smoke' # batch / model / league sizes from train/pilot_ppo.py's recipes: 'smoke' / 'ppo' / 'mock'
out_dir = 'runs/sweep'
trials = 12
trial_updates = 300
match_envs = 256
seed = 0
same_init = True
bo1 = True
# search space: (low, high, log-uniform)
space = {
    'lr': (1e-4, 1e-3, True),
    'aux_lr_mult': (0.3, 3.0, True),
    'ent_coef': (1e-3, 3e-2, True),
    'vf_coef': (0.25, 1.0, True),
    'clip_eps': (0.1, 0.3, False),
    'target_kl': (0.01, 0.05, True),
    'gae_lambda': (0.9, 0.98, False),
}
fixed = dict(warmup_updates=20.0, lr_decay_updates=0.0, lr_min_frac=0.1, klu_coef=0.0)
# -----------------------------------------------------------------------------
config_keys = [k for k, v in globals().items() if not k.startswith('_') and isinstance(v, (int, float, bool, str))]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'configurator.py')).read())
# -----------------------------------------------------------------------------

import numpy as np
import jax
import jax.numpy as jnp

from train import ckpt as CK, elo as ELO, envs as E, policy as P, ppo as PPO, teams as TM

tmap = jax.tree_util.tree_map
SIZES = {
    'smoke': dict(env='real', num_envs=256, num_steps=32, max_epochs=4, minibatch_size=4096, d_model=256, depth=6,
                  n_heads=8, num_opp_groups=8, hof_size=16, hof_every=10),
    'ppo': dict(env='real', num_envs=2048, num_steps=32, max_epochs=4, minibatch_size=8192, d_model=256, depth=6,
                n_heads=8, num_opp_groups=32, hof_size=64, hof_every=25),
    'mock': dict(env='mock', num_envs=64, num_steps=32, max_epochs=4, minibatch_size=1024, d_model=64, depth=2,
                 n_heads=4, num_opp_groups=4, hof_size=16, hof_every=10),
}
S = SIZES[recipe]
os.makedirs(out_dir, exist_ok=True)
mix = TM.build_mix('impl', 'data/teams/real_sheets_md_v1.jsonl', 'data/teams/bank_core.npz')
pri = None
if bo1:
    from vgcjax.agent import belief as BL
    pri = BL.load_priors('data/priors/set_priors_bo1.npz')
if S['env'] == 'real':
    from vgcjax.config import EngineConfig
    from vgcjax.core.dex import load_dex
    ecfg = EngineConfig(stage='impl', max_turns=40, events=True, micro_steps=2, closed_sheets=bo1,
                        turn_cap_outcome='truncate')
    env = E.RealEnv(ecfg, load_dex('impl'), mix, pri=pri)
    eval_steps = 160
else:
    env = E.MockEnv(mix, pri=pri)
    eval_steps = 80
model = P.Policy(d_model=S['d_model'], depth=S['depth'], n_heads=S['n_heads'], use_belief=bo1)
pcfg = PPO.PPOConfig(num_envs=S['num_envs'], num_steps=S['num_steps'], max_epochs=S['max_epochs'],
                     minibatch_size=S['minibatch_size'], num_opp_groups=S['num_opp_groups'], hof_size=S['hof_size'],
                     hof_every=S['hof_every'])
trainer = PPO.Trainer(pcfg, env, model)
_, shp = jax.eval_shape(env.reset, jax.random.PRNGKey(0))
sample_obs = tmap(lambda s: jnp.zeros(s.shape[1:], s.dtype), shp.obs)
rng = np.random.default_rng(seed)


def draw():
    hp = {}
    for k, (lo, hi, log) in space.items():
        hp[k] = float(np.exp(rng.uniform(np.log(lo), np.log(hi)))) if log else float(rng.uniform(lo, hi))
    return dict(fixed, **hp)


book = ELO.EloBook(out_dir)
finals = {}
for t in range(trials):
    hpd = draw()
    k_init = jax.random.PRNGKey(seed if same_init else seed + 1000 * t)
    ts = trainer.init_state(k_init, sample_obs, PPO.default_hp(**hpd))
    carry = trainer.init_carry(jax.random.PRNGKey(seed + 7 + t), ts)
    t0 = time.time()
    hist = []
    for u in range(trial_updates):
        ts, carry, m = trainer.train_step(ts, carry)
        if (u + 1) % max(trial_updates // 10, 1) == 0:
            m = {k: float(v) for k, v in jax.device_get(m).items() if np.ndim(v) == 0}
            if not math.isfinite(m['pg_loss'] + m['v_loss']):
                print(f"trial {t}: non-finite loss at update {u + 1}, stopped")
                break
            hist.append(dict(update=u + 1, **{k: m[k] for k in ('pg_loss', 'v_loss', 'entropy', 'approx_kl',
                                                                 'epochs_used', 'explained_var', 'win_rate_vs_hof')}))
    name = f't{t}'
    path = os.path.join(out_dir, f'params_{name}.msgpack')
    CK.save(path, ts.params)
    finals[name] = path
    ev = {}
    for kind, opp in ((0, 'random'), (1, 'heuristic')):
        r = jax.device_get(trainer.evaluate(ts.params, ts.params, jax.random.PRNGKey(99 + kind), jnp.asarray(kind),
                                            match_envs, eval_steps))
        n = float(r['finished']) * match_envs
        book.record(name, opp, float(r['win']) * n, float(r['draw']) * n, n)
        ev[opp] = float(r['win'])
    rec = dict(trial=t, hp=hpd, minutes=(time.time() - t0) / 60, history=hist, win_vs=ev)
    with open(os.path.join(out_dir, 'trials.jsonl'), 'a') as f:
        f.write(json.dumps(rec) + '\n')
    print(f"trial {t}: {', '.join(f'{k} {v:.3g}' for k, v in hpd.items() if k in space)} | vs random "
          f"{ev['random']:.2f} heuristic {ev['heuristic']:.2f} | {rec['minutes']:.1f} min")

# round robin among the trials' final policies
names = sorted(finals)
template = ts.params
for i, a in enumerate(names):
    pa = tmap(jnp.asarray, CK.load(finals[a], template))
    for b in names[i + 1:]:
        pb = tmap(jnp.asarray, CK.load(finals[b], template))
        r = jax.device_get(trainer.evaluate(pa, pb, jax.random.PRNGKey(hash((a, b)) % (2 ** 31)), jnp.asarray(2),
                                            match_envs, eval_steps))
        n = float(r['finished']) * match_envs
        book.record(a, b, float(r['win']) * n, float(r['draw']) * n, n)
ratings = book.fit()
with open(os.path.join(out_dir, 'elo', 'ratings.json'), 'w') as f:
    json.dump(ratings, f, indent=1)
recs = [json.loads(line) for line in open(os.path.join(out_dir, 'trials.jsonl'))]
recs = sorted(recs, key=lambda r: -ratings.get(f"t{r['trial']}", -1e9))
print("\nranking (Elo, random bot = 0; heuristic {:.0f}):".format(ratings.get('heuristic', float('nan'))))
for r in recs:
    print(f"  t{r['trial']:<3} {ratings.get('t%d' % r['trial'], float('nan')):7.0f}  " +
          ', '.join(f"{k} {r['hp'][k]:.3g}" for k in space))
best = recs[0]
with open(os.path.join(out_dir, 'best.json'), 'w') as f:
    json.dump(dict(elo=ratings.get(f"t{best['trial']}"), flags={k: best['hp'][k] for k in space}), f, indent=2)
print("best flags: " + ' '.join(f"--{k}={best['hp'][k]:.4g}" for k in space))
