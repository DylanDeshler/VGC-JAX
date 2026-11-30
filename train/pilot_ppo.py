"""
Pilot PPO self-play for [Gen 9 Champions] VGC 2026 Reg M-C doubles on the pure-JAX engine (vgcjax), everything on
device: env steps, policy sampling, league opponents, GAE and the minibatch epochs run in one jitted train_step
(train/ppo.py) with no host round-trip per env step; the host only logs, evaluates and checkpoints.

Policy (train/policy.py, ~5.9M params at the default size): an entity-token transformer over one player's Obs: CLS,
meta, field, 2 side tokens, 12 team-sheet tokens (own + opponent; learned species / move / item / ability / nature
embeddings sized from vgcjax.data.ids with headroom, own exact stats / SPs / HP / PP), 8 brought-mon tokens and the
last 16 public events.
Bo1 (--bo1, default on): closed team sheets (EngineConfig.closed_sheets: the opponent's item / ability / moves appear
only once revealed) and a per-player belief about the opponent's sheet (vgcjax/agent/belief.py: K skeletons x
per-stat SP marginals, set priors --priors), updated every decision from the public events (agent/tracker.py;
static budgets --belief_taken / --belief_dealt / --belief_speed exact-engine damage / speed likelihoods per decision
via agent/fastcalc.py). The policy adds the belief-weighted embeddings of each skeleton's item / ability / nature /
moves (same tables as revealed ids) and the SP posterior mean / std to the opponent's sheet tokens. --bo1=False:
open team sheets, no belief. Pre-RMSNorm encoder (SwiGLU, depth --depth, width --d_model, --n_heads heads).
Heads: team preview over the 360 ordered bring-4 choices (structured low-rank logits, masked to the engine's
canonical subset); factorised doubles action: slot A over 29 actions (masked, and to actions with a legal partner),
then slot B conditioned on A's sampled action (embedding added to its query; masked by pair_ok[a, :]); value.
Algorithm (train/ppo.py): PPO with GAE over each player's own decisions (has_decision masks; non-decision steps
carry the recursion), clipped surrogate, value MSE (optional clipping), entropy bonus, optional forward KL to
uniform over legal actions (Jaxcalibur's zero-avoiding regulariser), global-norm clipping, AdamW with warm-up and
linear / cosine decay. Zero-sum terminal reward (StepOut.reward); optional potential-based HP shaping
(--shaping_coef, off by default). Auto-reset envs; truncation bootstraps from V(final_obs) with
--bootstrap_truncation (the engine's default turn cap is a tiebreak terminal, so it is off).
League: each env has a fixed learner seat (alternating 0 / 1); per rollout each of --num_opp_groups env groups plays
the current policy (prob --latest_frac, both seats train) or a hall-of-fame snapshot (stacked params on device,
ring of --hof_size, a snapshot every --hof_every updates, sampled uniformly or by PFSP on the learner's EMA win rate
against each slot; only the learner seat trains). Opponents are re-drawn every update (mid-episode changes allowed).
Teams (train/teams.py): per seat a draw from meta (real Reg M-C sheets) / mutated (meta + in-jit item / move swaps
from the format learnset) / generated banks with --team_weights; content the engine stage lacks is filtered out.
Envs (train/envs.py): 'real' = the engine (GPU only: its step needs ~44 GB to XLA-compile on CPU), 'mock' = a cheap
stand-in with identical Obs / StepOut / mask shapes for laptop tests. train/check_real_shapes.py traces the real env
+ this rollout with jax.eval_shape (no compile).
Recipes (--recipe; any setting can still be overridden; settings left at their sentinel take the recipe's value):
  ppo         the baseline: lr 3e-4, entropy 0.01, no KL-to-uniform, 4096 envs x 32 steps, 2 epochs x 8 minibatches,
              d_model 256, depth 6, 8 heads, real env
  jaxcalibur  ppo + Jaxcalibur's regularisers: entropy 0.003 and KL(U || pi) 0.01 (coefficients are my guess; the
              blog gives none), gamma 1, lambda 0.95
  smoke       a short real-engine run for a GPU: 256 envs, small league, evals every 50 updates
  cpu_smoke   real engine with a tiny batch / model for a big-memory CPU box (compile + end-to-end correctness)
  mock        laptop smoke test on the mock env: 64 envs x 32 steps, d_model 64, depth 2, 4 heads, lr 1e-3, small league
Evaluation every --eval_every updates (first-episode results of --eval_envs battles, seats alternating, learner
samples): win rate vs a random-legal bot, vs a highest-base-power heuristic bot, vs the oldest and the newest
hall-of-fame snapshots and vs any --eval_ckpts params files. Writes {out_dir}/config.json, {out_dir}/train_log.jsonl
(one line per --log_interval updates and one per eval), {out_dir}/diagnostics/diag_{update}.json (all metrics, evals,
league table) and {out_dir}/ckpt.msgpack (full train state; --init_from=resume continues it, envs are re-reset), plus
{out_dir}/params_{update}.msgpack every --keep_ckpt_every updates (for --eval_ckpts).

$ MEM_CAP_GB=6 bash scripts/memguard.sh uv run python train/pilot_ppo.py --recipe=mock --total_updates=300   # laptop
$ uv run python train/pilot_ppo.py --recipe=ppo --total_updates=20000                    # GPU, real engine
$ uv run python train/pilot_ppo.py --recipe=jaxcalibur --num_envs=8192 --total_updates=50000
$ uv run python train/pilot_ppo.py --recipe=ppo --init_from=resume --out_dir=runs/pilot/ppo
"""

import os
import sys
import json
import math
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(line_buffering=True) # logs redirected to a file show each line as it's printed

# -----------------------------------------------------------------------------
recipe = 'ppo' # 'ppo' / 'jaxcalibur' / 'mock' (see above)
env = '' # 'real' or 'mock' ('' = recipe)
runs_root = 'runs'
out_dir = '' # default: {runs_root}/pilot/{recipe}{_changes}
init_from = 'scratch' # 'scratch' or 'resume' (from {out_dir}/ckpt.msgpack)
total_updates = 20000
seed = 0
# engine (real env)
stage = 'impl' # dex stage (vgcjax.core.dex.STAGES): teams with unsupported content are dropped
max_turns = 40 # turn cap (tiebreak terminal)
events = True # PublicEvents in obs (the policy reads them)
micro_steps = 2 # EngineConfig.micro_steps
# Bo1 closed team sheets + belief
bo1 = True # closed sheets + belief input (False: open team sheets, no belief)
priors = 'data/priors/set_priors_bo1.npz'
belief_taken = 1 # per-decision budget of damage-taken updates (0 = off)
belief_dealt = 1 # damage-dealt updates
belief_speed = 1 # speed-order updates
# teams
meta_teams = 'data/teams/real_sheets_mc_v1.jsonl'
gen_teams = 'data/teams/bank_core.npz'
team_weights = '0.5,0.25,0.25' # meta, mutated, generated
mut_ops = 2 # edits per mutated team
max_meta_teams = 0 # 0 = all
# rollout / PPO (-1 = recipe)
num_envs = -1
num_steps = -1 # env steps per env per update
update_epochs = -1
num_minibatches = -1
lr = -1.0
warmup_updates = 100
lr_decay = 'linear' # 'linear' / 'cosine' / 'constant' (to lr_min_frac x lr at total_updates)
lr_min_frac = 0.1
beta1 = 0.9
beta2 = 0.999
weight_decay = 0.0
max_grad_norm = 1.0
gamma = 1.0
gae_lambda = 0.95
clip_eps = 0.2
vf_coef = 0.5
vf_clip = 0.0
ent_coef = -1.0
klu_coef = -1.0 # forward KL(uniform || pi) over legal actions
shaping_coef = 0.0 # potential-based HP-difference shaping (0 = off)
bootstrap_truncation = False
# league
num_opp_groups = -1
latest_frac = 0.8
hof_size = -1
hof_every = -1
league_sampling = 'pfsp' # 'pfsp' / 'uniform'
pfsp_power = 1.0
league_decay = 0.99
train_both_seats = True
seat_random = True
# model
d_model = -1
depth = -1
n_heads = -1
mlp_ratio = 4.0
vocab_headroom = 1.5
dtype = 'float32' # 'bfloat16' for the encoder on GPU
# evaluation / logging / checkpoints
eval_every = -1
eval_envs = -1
eval_steps = 0 # 0 = 4 x max_turns (real) / 80 (mock)
eval_vs = 'random,heuristic,hof_oldest,hof_newest'
eval_ckpts = '' # comma-separated params_*.msgpack files to evaluate against
log_interval = -1
save_every = -1
keep_ckpt_every = -1
# -----------------------------------------------------------------------------
config_keys = [k for k, v in globals().items() if not k.startswith('_') and isinstance(v, (int, float, bool, str))]
_defaults = {k: globals()[k] for k in config_keys}
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'configurator.py')).read())
# -----------------------------------------------------------------------------

_BIG = dict(env='real', num_envs=4096, num_steps=32, update_epochs=2, num_minibatches=8, lr=3e-4, d_model=256, depth=6,
            n_heads=8, num_opp_groups=16, hof_size=16, hof_every=100, eval_every=250, eval_envs=1024, log_interval=10,
            save_every=250, keep_ckpt_every=1000)
RECIPES = {
    'ppo': dict(_BIG, ent_coef=0.01, klu_coef=0.0),
    'jaxcalibur': dict(_BIG, ent_coef=0.003, klu_coef=0.01),
    # short real-engine check: compiles everything (train_step + evaluate) and runs a few hundred updates
    'smoke': dict(_BIG, num_envs=256, num_opp_groups=4, hof_size=4, hof_every=20, eval_every=50, eval_envs=128,
                  log_interval=5, save_every=50, keep_ckpt_every=100, ent_coef=0.01, klu_coef=0.0),
    # the same on a CPU box (tiny batch: the point is the compile and a correct end-to-end run, not learning)
    'cpu_smoke': dict(_BIG, num_envs=16, num_steps=8, num_minibatches=2, d_model=64, depth=2, n_heads=4,
                      num_opp_groups=2, hof_size=2, hof_every=2, eval_every=3, eval_envs=16, log_interval=1,
                      save_every=3, keep_ckpt_every=3, ent_coef=0.01, klu_coef=0.0),
    'mock': dict(env='mock', num_envs=64, num_steps=32, update_epochs=2, num_minibatches=4, lr=1e-3, d_model=64, depth=2,
                 n_heads=4, num_opp_groups=4, hof_size=4, hof_every=20, eval_every=50, eval_envs=128, log_interval=10,
                 save_every=50, keep_ckpt_every=100, ent_coef=0.01, klu_coef=0.0),
}
assert recipe in RECIPES, f"recipe must be one of {list(RECIPES)}, got {recipe}"
for k, v in RECIPES[recipe].items(): # the recipe fills what wasn't set explicitly
    if globals()[k] in ('', -1, -1.0):
        globals()[k] = v
config = {k: globals()[k] for k in config_keys}
assert env in ('real', 'mock') and lr_decay in ('linear', 'cosine', 'constant') and init_from in ('scratch', 'resume')
if not out_dir:
    _skip = ('runs_root', 'out_dir', 'init_from', 'recipe', 'total_updates', 'eval_every', 'eval_envs', 'eval_steps', 'eval_vs',
             'eval_ckpts', 'log_interval', 'save_every', 'keep_ckpt_every', 'seed')
    changed = [f"{k}{v}" for k, v in config.items() if k not in _skip and v != dict(_defaults, **RECIPES[recipe])[k]]
    out_dir = os.path.join(runs_root, 'pilot', '_'.join([recipe] + changed)[:200])
os.makedirs(os.path.join(out_dir, 'diagnostics'), exist_ok=True)
print(f"run: {out_dir}")

import numpy as np
import jax
import jax.numpy as jnp
import optax

from train import ckpt as CK, envs as E, policy as P, ppo as PPO, teams as TM

tmap = jax.tree_util.tree_map

# env + teams
weights = tuple(float(x) for x in team_weights.split(','))
mix = TM.build_mix(stage, meta_teams, gen_teams, max_meta=max_meta_teams)
pri = None
if bo1:
    from vgcjax.agent import belief as BL
    pri = BL.load_priors(priors)
if env == 'real':
    from vgcjax.config import EngineConfig
    from vgcjax.core.dex import load_dex
    ecfg = EngineConfig(stage=stage, max_turns=max_turns, events=events or bo1, micro_steps=micro_steps,
                        closed_sheets=bo1)
    the_env = E.RealEnv(ecfg, load_dex(stage), mix, weights, mut_ops, pri=pri, n_taken=belief_taken,
                        n_dealt=belief_dealt, n_speed=belief_speed)
else:
    the_env = E.MockEnv(mix, weights, mut_ops, pri=pri)
if not eval_steps:
    eval_steps = 4 * max_turns if env == 'real' else 80

model = P.Policy(d_model=d_model, depth=depth, n_heads=n_heads, mlp_ratio=mlp_ratio, use_belief=bo1,
                 vocab_headroom=vocab_headroom, dtype=dtype)
pcfg = PPO.PPOConfig(num_envs=num_envs, num_steps=num_steps, update_epochs=update_epochs, num_minibatches=num_minibatches,
                     gamma=gamma, gae_lambda=gae_lambda, clip_eps=clip_eps, vf_coef=vf_coef, vf_clip=vf_clip,
                     ent_coef=ent_coef, klu_coef=klu_coef, max_grad_norm=max_grad_norm, shaping_coef=shaping_coef,
                     bootstrap_truncation=bootstrap_truncation, num_opp_groups=num_opp_groups, latest_frac=latest_frac,
                     hof_size=hof_size, hof_every=hof_every, league_sampling=league_sampling, pfsp_power=pfsp_power,
                     league_decay=league_decay, train_both_seats=train_both_seats, seat_random=seat_random)
opt_steps_per_update = update_epochs * num_minibatches


def lr_at(step): # per optimizer step; warm-up and decay are in updates
    u = step / opt_steps_per_update
    warm = jnp.minimum(1.0, (u + 1) / max(warmup_updates, 1))
    frac = jnp.clip(u / total_updates, 0.0, 1.0)
    if lr_decay == 'linear':
        dec = 1.0 - (1.0 - lr_min_frac) * frac
    elif lr_decay == 'cosine':
        dec = lr_min_frac + (1.0 - lr_min_frac) * 0.5 * (1 + jnp.cos(jnp.pi * frac))
    else:
        dec = 1.0
    return lr * warm * dec


trainer = PPO.Trainer(pcfg, the_env, model, PPO.make_optimizer(lr_at, max_grad_norm, beta1, beta2, weight_decay))
_, _out_shape = jax.eval_shape(the_env.reset, jax.random.PRNGKey(0)) # init from shapes: no env compile here
sample_obs = tmap(lambda s: jnp.zeros(s.shape[1:], s.dtype), _out_shape.obs)
ts = trainer.init_state(jax.random.PRNGKey(seed), sample_obs)
n_params = P.count_params(ts.params)
config['resolved'] = dict(n_params=n_params, env_steps_per_update=num_envs * num_steps,
                          teams_valid=int(np.asarray(mix.bank.valid).sum()), out_dir=out_dir)
print(f"recipe {recipe}: env {env}, {n_params / 1e6:.2f}M params (d {d_model}, depth {depth}, heads {n_heads}), "
      f"{num_envs} envs x {num_steps} steps, lr {lr:.1e}, ent {ent_coef}, klu {klu_coef}, league H={hof_size} every {hof_every}")
with open(os.path.join(out_dir, 'config.json'), 'w') as f:
    json.dump(config, f, indent=2)

train_seconds = 0.0
ckpt_path = os.path.join(out_dir, 'ckpt.msgpack')
if init_from == 'resume':
    st = CK.load(ckpt_path, {'ts': ts, 'train_seconds': 0.0})
    ts, train_seconds = tmap(jnp.asarray, st['ts']), float(st['train_seconds'])
    print(f"resumed from {ckpt_path} at update {int(ts.update)}")


def save_checkpoint():
    CK.save(ckpt_path, {'ts': ts, 'train_seconds': train_seconds})
    u = int(ts.update)
    if keep_ckpt_every and u % keep_ckpt_every == 0:
        CK.save(os.path.join(out_dir, f'params_{u}.msgpack'), ts.params)


def log_line(d):
    with open(os.path.join(out_dir, 'train_log.jsonl'), 'a') as f:
        f.write(json.dumps(d) + '\n')


def evaluate(update):
    k = jax.random.PRNGKey(seed * 1000003 + update)
    res = {}
    hu = np.asarray(ts.hof_update)
    filled = np.where(hu >= 0)[0]
    opps = []
    for name in [x for x in eval_vs.split(',') if x]:
        if name == 'random':
            opps.append((name, 0, ts.params, None))
        elif name == 'heuristic':
            opps.append((name, 1, ts.params, None))
        elif name in ('hof_oldest', 'hof_newest') and len(filled):
            s = filled[np.argmin(hu[filled])] if name == 'hof_oldest' else filled[np.argmax(hu[filled])]
            opps.append((name, 2, tmap(lambda h: h[s], ts.hof), int(hu[s])))
    for path in [x for x in eval_ckpts.split(',') if x]:
        opps.append((os.path.basename(path), 2, tmap(jnp.asarray, CK.load(path, ts.params)), path))
    for i, (name, kind, p_opp, tag) in enumerate(opps):
        r = jax.device_get(trainer.evaluate(ts.params, p_opp, jax.random.fold_in(k, i), jnp.asarray(kind, jnp.int32),
                                            eval_envs, eval_steps))
        for kk, v in r.items():
            res[f'eval/{name}/{kk}'] = float(v)
        if tag is not None:
            res[f'eval/{name}/opponent'] = tag
    return res


def fmt(x):
    return float(x) if np.ndim(x) == 0 else np.asarray(x).tolist()


key = jax.random.PRNGKey(seed + 1 + int(ts.update))
carry = trainer.init_carry(key, ts)
start = int(ts.update)
t_last = time.time()
last_metrics = None
print(f"compiling train_step (first update) ...")
t_c = time.time()
for it in range(start, total_updates):
    ts, carry, metrics = trainer.train_step(ts, carry)
    u = it + 1
    if u == start + 1:
        jax.block_until_ready(metrics)
        print(f"first update done in {time.time() - t_c:.1f}s (compile + run)")
        t_last = time.time()
        n_since = 0
        continue
    n_since += 1
    if u % log_interval == 0 or u == total_updates:
        m = {k: fmt(v) for k, v in jax.device_get(metrics).items()}
        now = time.time()
        dt = (now - t_last) / max(n_since, 1)
        train_seconds += now - t_last
        t_last, n_since = now, 0
        sps = num_envs * num_steps / dt
        if not math.isfinite(m['pg_loss'] + m['v_loss']):
            raise RuntimeError(f"non-finite loss at update {u}: {m}")
        print(f"upd {u}: pg {m['pg_loss']:+.4f} v {m['v_loss']:.4f} ent {m['entropy']:.3f} kl {m['approx_kl']:.4f} "
              f"clip {m['clipfrac']:.3f} ev {m['explained_var']:.2f} | eps {m['episodes']:.0f} win {m['win_rate']:.3f} "
              f"(hof {m['win_rate_vs_hof']:.3f}) turns {m['ep_turns']:.1f} | {dt * 1000:.0f}ms/upd {sps:.0f} env-steps/s")
        log_line({'update': u, 'env_steps': u * num_envs * num_steps, 'env_steps_per_sec': sps,
                  'train_hours': train_seconds / 3600, 'lr': float(lr_at(u * opt_steps_per_update)), **m})
        last_metrics = m
    if u % eval_every == 0 or u == total_updates:
        t_e = time.time()
        ev = evaluate(u)
        print(f"eval {u}: " + ', '.join(f"{k[5:]} {v:.3f}" for k, v in ev.items() if k.endswith('/win'))
              + f" ({time.time() - t_e:.1f}s)")
        log_line({'update': u, **ev})
        diag = {'update': u, 'metrics': last_metrics, 'eval': ev,
                'league': {'hof_update': np.asarray(ts.hof_update).tolist(), 'hof_wins': np.asarray(ts.hof_wins).tolist(),
                           'hof_games': np.asarray(ts.hof_games).tolist(), 'opp_slot': np.asarray(carry.opp_slot).tolist()}}
        with open(os.path.join(out_dir, 'diagnostics', f'diag_{u}.json'), 'w') as f:
            json.dump(diag, f, indent=1)
        t_last += time.time() - t_e # eval time is not training time
    if u % save_every == 0 or u == total_updates:
        save_checkpoint()
print(f"done at update {total_updates}: {train_seconds / 3600:.2f} train hours")
