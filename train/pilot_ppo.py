"""
Pilot PPO self-play for [Gen 9 Champions] VGC 2026 Reg M-C doubles on the pure-JAX engine (vgcjax), everything on
device: env steps, Bo1 belief updates, policy sampling, league opponents, GAE and the minibatch epochs run in one jitted
train_step (train/ppo.py) with no host round-trip per env step; the host only logs, evaluates (Elo) and checkpoints.

Policy (train/policy.py, 6.07M params at the default size): an entity-token transformer over one player's observation:
CLS, meta, field, 2 side tokens, 12 team-sheet tokens (own + opponent; learned species / move / item / ability /
nature embeddings sized from vgcjax.data.ids with headroom, own exact stats / SPs / HP / PP), 8 brought-mon tokens and
the last 16 public events. Pre-RMSNorm encoder (SwiGLU, depth --depth, width --d_model, --n_heads heads).
Heads: team preview over the 360 ordered bring-4 choices (structured low-rank logits, masked to the engine's
canonical subset); factorised doubles action: slot A over 29 actions (masked, and to actions with a legal partner),
then slot B conditioned on A's sampled action (embedding added to its query; masked by pair_ok[a, :]); value.
Bo1 (--bo1, default on): closed team sheets (EngineConfig.closed_sheets: the opponent's item / ability / moves appear
only once revealed) and a per-player belief about the opponent's sheet (vgcjax/agent/belief.py: K skeletons x
per-stat SP marginals, set priors --priors), updated every decision from the public events (agent/tracker.py;
every usable damage / speed observation of the decision, exact-engine likelihoods via agent/fastcalc.py, pooled across
the batch: tracker.pooled_update; --belief_taken / --belief_dealt / --belief_speed per-decision capacities,
--belief_pool shared pool sizes). The policy adds the belief-weighted embeddings of each skeleton's item / ability / nature /
moves (same tables as revealed ids) and the SP posterior mean / std to the opponent's sheet tokens. --bo1=False:
open team sheets, no belief.
Algorithm (train/ppo.py): PPO with GAE over each player's own decisions (has_decision masks; non-decision steps
carry the recursion), clipped surrogate, value MSE (optional clipping), entropy bonus, optional forward KL to
uniform over legal actions (Jaxcalibur's zero-avoiding regulariser). Each update makes --max_epochs passes of
--minibatch_size-sample minibatches over the rollout batch, with target-KL early stopping (as in Spinning Up /
Stable-Baselines3 / CleanRL): the remaining minibatches are skipped once approx KL exceeds --target_kl. Battles span
rollouts (env state carried across updates; the rollout end bootstraps from V). The turn cap (--max_turns) is a time
limit, not part of the game: --turn_cap_outcome=truncate with --bootstrap_truncation bootstraps V(final_obs).
Optimizer (train/muon.py): Muon on the transformer blocks' matrices (Moonshot RMS matching, fused qkv / SwiGLU
orthogonalized per component), AdamW for embeddings / projections / heads / norms (lr x --aux_lr_mult); or
--optimizer=adamw. Learning rate: warm-up for --warmup_updates, then constant (open-ended training: --total_updates=0
runs until stopped), or cosine to --lr_min_frac over --lr_decay_updates when > 0. All loss / schedule coefficients are
traced (TrainState.hp): a resumed run takes the current flags' values, and train/sweep.py tunes them without
recompiling.
League: each env has a fixed learner seat (alternating 0 / 1); each of --num_opp_groups env groups plays the current
policy (prob --latest_frac, both seats train) or a hall-of-fame snapshot (stacked params on device, ring of
--hof_size, a snapshot every --hof_every updates, sampled by PFSP on the learner's EMA win rate against each slot or
uniformly; only the learner seat trains). Opponents are held for a whole battle: a group re-draws every --swap_every
updates and its running battles keep their opponent until they end.
Teams (train/teams.py): per seat a draw from meta (real Reg M-C sheets) / mutated (meta + in-jit item / move swaps
from the format learnset) / generated banks with --team_weights; content the engine stage lacks is filtered out.
Envs (train/envs.py): 'real' = the engine, 'mock' = a cheap stand-in with identical shapes for laptop tests.
train/check_real_shapes.py traces the real env + this rollout with jax.eval_shape (no compile).
Evaluation and Elo (train/elo.py), every --eval_every updates: the current parameters are saved as a rated snapshot and
play --eval_envs battles (seats alternating, learner samples) against the random-legal bot (anchored at Elo 0), the
highest-base-power heuristic bot and a spread of earlier snapshots (recent + log-spaced older); every game is kept in
{out_dir}/elo/games.jsonl and all ratings are refit (Bradley-Terry ML) after each evaluation -> {out_dir}/elo.csv and
{out_dir}/elo.png (Elo vs update), plus eval/elo in train_log.jsonl.
Arena (--arena_every > 0, train/arena_hook.py): every --arena_every evals, the eval snapshot is also rated on the arena's
reference ladder (external anchor bots + frozen checkpoints on a local Showdown server, arena/README.md) by a background
CPU subprocess (one at a time, never blocking training); its result lands in train_log.jsonl and diag_<u>.json as
eval/anchored_elo, eval/anchored_elo_se, eval/anchored_ladder, eval/anchored_vs/<player>/score, ...
Recipes (--recipe; any setting can still be overridden; settings left at their sentinel take the recipe's value):
  ppo         2048 envs x 32 steps, minibatches of 8192, <= 4 epochs (target KL 0.02), Muon lr 3e-4, entropy 0.01,
              d_model 256, depth 6, 8 heads, 32 opponent groups, hall of fame 64 (a snapshot every 25 updates)
  jaxcalibur  ppo + Jaxcalibur's regularisers: entropy 0.003 and KL(U || pi) 0.01
  smoke       a short real-engine run for a GPU: 256 envs, hall of fame 16, evals every 50 updates
  cpu_smoke   real engine with a tiny batch / model for a big-memory CPU box (compile + end-to-end correctness)
  mock        laptop smoke test on the mock env
Replays (--replay_n, default 10): each evaluation captures that many of its battles, drawn at random among all of
them (every opponent's num_envs), with both seats' observations, the step's public events and the learner's (and a
snapshot opponent's) policy introspection, into {out_dir}/replays/ (train/replays.py; viewer: train/dash). Kept: the
best snapshot by Elo (latest fit) and the 3 most recent evaluations. Split mode (the default) only.
Writes {out_dir}/config.json, train_log.jsonl (every --log_interval updates and every eval), diagnostics/diag_<u>.json
(all metrics, evals, league table, Elo ratings), ckpt.msgpack (full train state; --init_from=resume continues it, envs
are re-reset) and params_<u>.msgpack every --keep_ckpt_every updates.

$ MEM_CAP_GB=8 bash scripts/memguard.sh uv run python train/pilot_ppo.py --recipe=mock --total_updates=300   # laptop
$ uv run python train/pilot_ppo.py --recipe=smoke --total_updates=200                     # GPU, first check
$ uv run python train/pilot_ppo.py --recipe=ppo                                           # GPU, open-ended
$ uv run python train/pilot_ppo.py --recipe=ppo --init_from=resume --out_dir=runs/pilot/ppo --lr=2e-4
"""

import os
import sys
import json
import math
import time

SESSION = f"{int(time.time())}-{os.getpid()}"   # one per process start (resume = new session)
T_START = time.time()

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(line_buffering=True) # logs redirected to a file show each line as it's printed

# -----------------------------------------------------------------------------
recipe = 'ppo' # 'ppo' / 'jaxcalibur' / 'mock' (see above)
env = '' # 'real' or 'mock' ('' = recipe)
runs_root = 'runs'
out_dir = '' # default: {runs_root}/pilot/{recipe}{_changes}
init_from = 'scratch' # 'scratch' or 'resume' (from {out_dir}/ckpt.msgpack)
total_updates = 0 # 0 = run until stopped (open-ended training)
seed = 0
# engine (real env)
stage = 'impl' # dex stage (vgcjax.core.dex.STAGES): teams with unsupported content are dropped
max_turns = 40 # turn cap (a time limit: see turn_cap_outcome)
turn_cap_outcome = 'truncate' # 'truncate' (bootstrapped time limit) / 'tiebreak' / 'draw' (EngineConfig)
events = True # PublicEvents in obs (the policy reads them)
micro_steps = 2 # EngineConfig.micro_steps
# Bo1 closed team sheets + belief
bo1 = True # closed sheets + belief input (False: open team sheets, no belief)
priors = 'data/priors/set_priors_bo1.npz'
belief_taken = 4 # per-decision capacity of damage-taken observations (a doubles turn has at most 4 opponent hits on us)
belief_dealt = 4 # damage-dealt observations
belief_speed = 4 # speed-order pairs
belief_pool = '1.2,0.8,1.2' # taken,dealt,speed pool sizes per belief (x num_envs x 2): grids computed per env step (>= the measured max need 1.07 / 0.77 / 1.20; mean 0.28 / 0.22 / 0.29)
# teams
meta_teams = 'data/teams/real_sheets_md_v1.jsonl' # Reg M-D open team sheets (real_sheets_mc_v1: the frozen M-C corpus)
gen_teams = 'data/teams/bank_core.npz'
team_weights = '0.95,0.05,0' # meta, mutated, generated (generated bank: random sets without items -- off)
team_usage_alpha = 0.5 # within the meta corpus a sheet is drawn ~ n_appearances ** alpha (0 = uniform, 1 = proportional)
mut_ops = 3 # a mutated team gets 1..mut_ops (uniform) usage-weighted item / move edits (train/teams.py mutate_team)
max_meta_teams = 0 # 0 = all
# rollout / PPO (-1 = recipe)
num_envs = -1
num_steps = -1 # env steps per env per update
max_epochs = -1 # passes (epochs) over each rollout batch per update (upper bound: target_kl stops earlier)
minibatch_size = -1 # player-steps per minibatch
target_kl = 0.02 # target-KL early stopping: skip the update's remaining minibatches once approx KL exceeds it (0 = off)
lr = -1.0
optimizer = 'muon' # 'muon' (block matrices; AdamW elsewhere) / 'adamw'
aux_lr_mult = 1.0 # lr multiplier of the AdamW group under Muon
muon_momentum = 0.95
warmup_updates = 100
lr_decay_updates = 0 # 0 = constant after warm-up (open-ended); > 0: cosine to lr_min_frac x lr over this many updates
lr_min_frac = 0.1
beta1 = 0.9
beta2 = 0.95
weight_decay = 0.0
max_grad_norm = 1.0
gamma = 1.0
gae_lambda = 0.95
clip_eps = 0.2
vf_coef = 0.5
vf_clip = 0.0
ent_coef = -1.0 # base entropy coefficient (the entropy floor's lower bound)
ent_floor_preview = 0.35 # entropy floor: normalised team-preview entropy below which its coefficient rises (0 = off)
ent_floor_battle = 0.35 # normalised battle entropy floor
ent_adapt = 1.0 # floor controller rate: coef *= exp(ent_adapt * (floor - H) / floor) per update
ent_coef_max = 0.2 # floor controller ceiling
klu_coef = -1.0 # forward KL(uniform || pi) over legal actions
magnet_coef = 0.05 # magnet KL: coefficient of KL(pi || pi_magnet) (train/ppo.py HP_KEYS note); 0 = off
magnet_every = 50 # the magnet is reset to the current policy every N updates (0 = no magnet: no extra rollout pass)
shaping_coef = 0.0 # potential-based HP-difference shaping (0 = off)
bootstrap_truncation = True # V(final_obs) at truncated (turn-cap) battle ends
# league
num_opp_groups = -1
latest_frac = 0.5
hof_size = -1
hof_every = -1
swap_every = 4 # a group's opponent is re-drawn every this many updates (battles keep theirs until they end)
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
use_knowledge = True # game-knowledge inputs: species / move descriptors, damage / KO / speed features (train/knowledge.py)
value_bins = 51 # HL-Gauss categorical value head bins over [-1.2, 1.2] (train/policy.py); 0 = scalar MSE head
dtype = 'bfloat16' # encoder compute dtype ('float32' for exact CPU debugging); params and optimizer state stay float32
profile_updates = 0 # >0: time this many updates per executable (act / env step / record / PPO update), print, exit; no
                    # checkpoints or logs are written. Same shapes as the run, so a warm compile cache is reused.
profile_trace = '' # with profile_updates: also write a jax.profiler trace of the last timed update to this directory
# evaluation / logging / checkpoints
eval_every = -1
eval_envs = -1
eval_steps = 0 # 0 = 4 x max_turns (real) / 80 (mock)
elo_recent = 4 # earlier snapshots played per eval: the most recent ...
elo_old = 4 # ... plus this many log-spaced older ones
eval_ckpts = '' # comma-separated params_*.msgpack files to evaluate against
kn_referee_every = 0 # every N updates: knowledge features vs the engine's exact damage on 256 rollout states (train/kn_referee.py; kn/err_* metrics; 0 = off)
arena_every = 0 # rate the eval snapshot on the arena ladder every this many evals (background CPU job; 0 = off)
arena_games = 60 # game budget per arena rating (adaptive opponents; stops earlier at SE 40)
arena_ladder = '' # ladder file ('' = arena/ladder.json)
arena_port = 8791 # local PS server of the arena
replay_n = 10 # battles captured per evaluation for the dashboard's replay viewer, drawn among all of the evaluation's battles (0 = off; split mode only)
log_interval = -1
save_every = -1
keep_ckpt_every = -1
# -----------------------------------------------------------------------------
config_keys = [k for k, v in globals().items() if not k.startswith('_') and isinstance(v, (int, float, bool, str))]
_defaults = {k: globals()[k] for k in config_keys}
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'configurator.py')).read())
# -----------------------------------------------------------------------------

_BIG = dict(env='real', num_envs=2048, num_steps=32, max_epochs=4, minibatch_size=8192, lr=3e-4, d_model=256, depth=6,
            n_heads=8, num_opp_groups=32, hof_size=64, hof_every=25, eval_every=250, eval_envs=512, log_interval=10,
            save_every=250, keep_ckpt_every=1000)
RECIPES = {
    'ppo': dict(_BIG, ent_coef=0.01, klu_coef=0.0),
    'jaxcalibur': dict(_BIG, ent_coef=0.003, klu_coef=0.01),
    # short real-engine check: compiles everything (train_step + evaluate) and runs a few hundred updates
    'smoke': dict(_BIG, num_envs=256, minibatch_size=4096, num_opp_groups=8, hof_size=16, hof_every=10, eval_every=50,
                  eval_envs=128, log_interval=5, save_every=50, keep_ckpt_every=100, ent_coef=0.01, klu_coef=0.0),
    # the same on a CPU box (tiny batch: the point is the compile and a correct end-to-end run, not learning)
    'cpu_smoke': dict(_BIG, num_envs=16, num_steps=8, minibatch_size=128, max_epochs=2, d_model=64, depth=2, n_heads=4,
                      num_opp_groups=2, hof_size=4, hof_every=2, eval_every=3, eval_envs=16, log_interval=1,
                      save_every=3, keep_ckpt_every=3, ent_coef=0.01, klu_coef=0.0),
    'mock': dict(env='mock', num_envs=64, num_steps=32, max_epochs=4, minibatch_size=1024, lr=1e-3, d_model=64, depth=2,
                 n_heads=4, num_opp_groups=4, hof_size=16, hof_every=10, eval_every=50, eval_envs=128, log_interval=10,
                 save_every=50, keep_ckpt_every=100, ent_coef=0.01, klu_coef=0.0),
}
assert recipe in RECIPES, f"recipe must be one of {list(RECIPES)}, got {recipe}"
for k, v in RECIPES[recipe].items(): # the recipe fills what wasn't set explicitly
    if globals()[k] in ('', -1, -1.0):
        globals()[k] = v
config = {k: globals()[k] for k in config_keys}
assert env in ('real', 'mock') and optimizer in ('muon', 'adamw') and init_from in ('scratch', 'resume')
if not out_dir:
    _skip = ('runs_root', 'out_dir', 'init_from', 'recipe', 'total_updates', 'eval_every', 'eval_envs', 'eval_steps', 'elo_recent', 'elo_old',
             'eval_ckpts', 'log_interval', 'save_every', 'keep_ckpt_every', 'seed', 'arena_every', 'arena_games',
             'arena_ladder', 'arena_port', 'replay_n')
    changed = [f"{k}{v}" for k, v in config.items() if k not in _skip and v != dict(_defaults, **RECIPES[recipe])[k]]
    out_dir = os.path.join(runs_root, 'pilot', '_'.join([recipe] + changed)[:200])
os.makedirs(os.path.join(out_dir, 'diagnostics'), exist_ok=True)
print(f"run: {out_dir}")

import numpy as np
import jax
import jax.numpy as jnp
import optax

from train import ckpt as CK, elo as ELO, envs as E, policy as P, ppo as PPO, replays as RP, teams as TM

tmap = jax.tree_util.tree_map

# env + teams
weights = tuple(float(x) for x in team_weights.split(','))
mix = TM.build_mix(stage, meta_teams, gen_teams, max_meta=max_meta_teams, usage_alpha=team_usage_alpha)
pri = None
if bo1:
    from vgcjax.agent import belief as BL
    pri = BL.load_priors(priors)
if env == 'real':
    from vgcjax.config import EngineConfig
    from vgcjax.core.dex import load_dex
    ecfg = EngineConfig(stage=stage, max_turns=max_turns, events=events or bo1, micro_steps=micro_steps,
                        closed_sheets=bo1, turn_cap_outcome=turn_cap_outcome)
    the_env = E.RealEnv(ecfg, load_dex(stage), mix, weights, mut_ops, pri=pri, n_taken=belief_taken,
                        n_dealt=belief_dealt, n_speed=belief_speed,
                        pools=tuple(float(x) for x in belief_pool.split(',')))
else:
    the_env = E.MockEnv(mix, weights, mut_ops, pri=pri)
if not eval_steps:
    eval_steps = 4 * max_turns if env == 'real' else 80

model = P.Policy(d_model=d_model, depth=depth, n_heads=n_heads, mlp_ratio=mlp_ratio, use_belief=bo1,
                 vocab_headroom=vocab_headroom, dtype=dtype, value_bins=value_bins,
                 use_knowledge=use_knowledge)
pcfg = PPO.PPOConfig(num_envs=num_envs, num_steps=num_steps, max_epochs=max_epochs, minibatch_size=minibatch_size,
                     gamma=gamma, vf_clip=vf_clip, shaping_coef=shaping_coef, bootstrap_truncation=bootstrap_truncation,
                     num_opp_groups=num_opp_groups, latest_frac=latest_frac, hof_size=hof_size, hof_every=hof_every,
                     swap_every=swap_every, league_sampling=league_sampling, pfsp_power=pfsp_power,
                     league_decay=league_decay, train_both_seats=train_both_seats, seat_random=seat_random,
                     magnet_every=magnet_every if magnet_coef > 0 else 0)
hp = PPO.default_hp(lr=lr, aux_lr_mult=aux_lr_mult, warmup_updates=warmup_updates, lr_decay_updates=lr_decay_updates,
                    lr_min_frac=lr_min_frac, ent_coef=ent_coef, vf_coef=vf_coef, clip_eps=clip_eps, klu_coef=klu_coef,
                    target_kl=target_kl, gae_lambda=gae_lambda, ent_floor_preview=ent_floor_preview,
                    ent_floor_battle=ent_floor_battle, ent_adapt=ent_adapt, ent_coef_max=ent_coef_max,
                    magnet_coef=magnet_coef)
trainer = PPO.Trainer(pcfg, the_env, model, optimizer_kind=optimizer, max_grad_norm=max_grad_norm,
                      muon_momentum=muon_momentum, beta1=beta1, beta2=beta2, weight_decay=weight_decay)
_, _out_shape = jax.eval_shape(the_env.reset, jax.random.PRNGKey(0)) # init from shapes: no env compile here
sample_obs = tmap(lambda s: jnp.zeros(s.shape[1:], s.dtype), _out_shape.obs)
ts = trainer.init_state(jax.random.PRNGKey(seed), sample_obs, hp)
n_params = P.count_params(ts.params)
config['resolved'] = dict(n_params=n_params, env_steps_per_update=num_envs * num_steps, minibatches=trainer.n_mb,
                          minibatch_samples=trainer.mbs, teams_valid=int(np.asarray(mix.bank.valid).sum()),
                          out_dir=out_dir)
print(f"recipe {recipe}: env {env}, bo1 {bo1}, {n_params / 1e6:.2f}M params (d {d_model}, depth {depth}, heads {n_heads}), "
      f"{num_envs} envs x {num_steps} steps, {trainer.n_mb} minibatches x {trainer.mbs} x <= {max_epochs} epochs "
      f"(target KL {target_kl}), {optimizer} lr {lr:.1e}, ent {ent_coef}, klu {klu_coef}, league H={hof_size} every "
      f"{hof_every}, {num_opp_groups} groups, swap every {swap_every}")
with open(os.path.join(out_dir, 'config.json'), 'w') as f:
    json.dump(config, f, indent=2)

train_seconds = 0.0
ckpt_path = os.path.join(out_dir, 'ckpt.msgpack')
if init_from == 'resume':
    st = CK.load(ckpt_path, {'ts': ts, 'train_seconds': 0.0}, fill_missing=True)  # older ckpts: fewer hp keys
    ts, train_seconds = tmap(jnp.asarray, st['ts']), float(st['train_seconds'])
    # the current flags' coefficients (e.g. a lowered lr) take effect on resume; the entropy floor's controller state
    # (ent_coef_preview / _battle) carries over when the checkpoint has it
    saved = CK.saved_keys(ckpt_path, ('ts', 'hp'))
    ts = ts.replace(hp=dict(hp, **{k: ts.hp[k] for k in ('ent_coef_preview', 'ent_coef_battle') if k in saved}))
    if 'magnet' not in CK.saved_keys(ckpt_path, ('ts',)):   # a checkpoint from before the magnet: start it here
        ts = ts.replace(magnet=tmap(jnp.copy, ts.params))
    print(f"resumed from {ckpt_path} at update {int(ts.update)}")
book = ELO.EloBook(out_dir)
arena = None
if arena_every:
    from train.arena_hook import ArenaHook
    arena = ArenaHook(out_dir, arena_every, arena_games, lambda d: log_line(d), ladder=arena_ladder, port=arena_port)


def _git_hash():
    try:
        import subprocess
        return subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True,
                              cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip()
    except OSError:
        return ''


# one line per process start: config.json is overwritten on resume, this keeps every session's flags (dashboard)
with open(os.path.join(out_dir, 'sessions.jsonl'), 'a') as f:
    f.write(json.dumps({'session': SESSION, 'ts': time.time(), 'argv': sys.argv, 'config': config,
                        'resumed_from_update': int(ts.update) if init_from == 'resume' else None,
                        'devices': [str(d) for d in jax.devices()], 'git': _git_hash()}) + '\n')


def save_checkpoint():
    CK.save(ckpt_path, {'ts': ts, 'train_seconds': train_seconds})
    u = int(ts.update)
    if keep_ckpt_every and u % keep_ckpt_every == 0:
        CK.save(os.path.join(out_dir, f'params_{u}.msgpack'), ts.params)


def log_line(d):
    d = {'ts': time.time(), 'session': SESSION, 'wall_hours': (time.time() - T_START) / 3600, **d}
    with open(os.path.join(out_dir, 'train_log.jsonl'), 'a') as f:
        f.write(json.dumps(d) + '\n')


def host_rss_gb():
    try:
        with open('/proc/self/status') as f:
            return {k: int(v.split()[0]) / 2 ** 20 for k, v in (l.split(':', 1) for l in f) if k in ('VmRSS', 'VmHWM')}
    except OSError:
        return {}


def host_mem_log():
    """host/{rss_gb, hwm_gb, mem_available_gb, mem_total_gb} for the training log (Linux; {} elsewhere)."""
    out = {}
    r = host_rss_gb()
    if r:
        out = {'host/rss_gb': r.get('VmRSS', float('nan')), 'host/hwm_gb': r.get('VmHWM', float('nan'))}
    try:
        with open('/proc/meminfo') as f:
            mi = {k: int(v.split()[0]) / 2 ** 20 for k, v in (l.split(':', 1) for l in f)}
        out.update({'host/mem_available_gb': mi.get('MemAvailable', float('nan')),
                    'host/mem_total_gb': mi.get('MemTotal', float('nan'))})
    except OSError:
        pass
    return out


def heartbeat(update, phase):
    """{out_dir}/heartbeat.json: the dashboard's live / compiling / evaluating / stalled signal (rewritten each update)."""
    tmp = os.path.join(out_dir, 'heartbeat.json.tmp')
    with open(tmp, 'w') as f:
        json.dump({'update': int(update), 'ts': time.time(), 'phase': phase, 'session': SESSION}, f)
    os.replace(tmp, os.path.join(out_dir, 'heartbeat.json'))


def trim_host_memory():
    """glibc keeps freed compile-time memory in its arenas, so RSS stays at the XLA compile peak; malloc_trim(0) hands
    it back to the OS (no-op off glibc)."""
    try:
        import ctypes
        ctypes.CDLL('libc.so.6').malloc_trim(0)
    except (OSError, AttributeError):
        pass


def gpu_mem_gb():
    try:
        s = jax.local_devices()[0].memory_stats() or {}
        return {k: s[k] / 2 ** 30 for k in ('peak_bytes_in_use', 'bytes_in_use', 'bytes_limit') if k in s}
    except Exception:
        return {}


def evaluate(update):
    """Rated games of the current snapshot vs the bots and earlier snapshots; refit Elo; returns log entries."""
    k = jax.random.PRNGKey(seed * 1000003 + update)
    me = f'u{update}'
    CK.save(book.snapshot_path(update), ts.params)
    opps = [('random', 0, ts.params), ('heuristic', 1, ts.params)]
    for u_old in book.opponents(update, elo_recent, elo_old):
        opps.append((f'u{u_old}', 2, tmap(jnp.asarray, CK.load(book.snapshot_path(u_old), ts.params))))
    for path in [x for x in eval_ckpts.split(',') if x]:
        opps.append((os.path.basename(path), 2, tmap(jnp.asarray, CK.load(path, ts.params))))
    res = {}
    # replay capture: replay_n battles drawn among all of this evaluation's battles (opponents x num_envs)
    cap_pick = RP.pick(np.random.default_rng([seed, update]), len(opps), trainer.B, replay_n) \
        if replay_n > 0 and trainer.split else {}
    n_rep = 0
    for i, (name, kind, p_opp) in enumerate(opps):
        args = (ts.params, p_opp, jax.random.fold_in(k, i), jnp.asarray(kind, jnp.int32), eval_envs, eval_steps)
        if i in cap_pick:
            r, cap = trainer.evaluate_capture(*args, RP.pad_idx(cap_pick[i], replay_n))
            r = jax.device_get(r)
            try:
                n_rep += len(RP.write_capture(out_dir, update, name, kind, cap, cap_pick[i]))
            except Exception as e:  # noqa: BLE001 -- a replay is never worth a crashed run
                print(f"replay capture vs {name} failed: {type(e).__name__}: {e}")
        else:
            r = jax.device_get(trainer.evaluate(*args))
        n = float(r['finished']) * (trainer.B if trainer.split else eval_envs)   # split: num_envs battles
        res[f'eval/{name}/n'] = n
        if n > 0:
            book.record(me, name, float(r['win']) * n, float(r['draw']) * n, n)
        for kk, v in r.items():
            res[f'eval/{name}/{kk}'] = float(v)
    ratings = book.fit()
    book.write(ratings)
    if cap_pick:
        kept = RP.retain(out_dir, ratings)
        res['replays/captured'] = n_rep
        res['replays/kept_updates'] = len(kept['kept'])
    res['eval/elo'] = ratings.get(me, float('nan'))
    res['eval/elo_heuristic'] = ratings.get('heuristic', float('nan'))
    return res, ratings


LEAD_TOPK = 30


def usage_diag(u, since, until):
    """diag 'usage' (L11): the learner's species usage over the battles finished in updates (since, until]."""
    if u is None:
        return None
    from vgcjax.data import ids
    vocab, S = trainer.sp_vocab, len(trainer.sp_vocab)
    name = lambda i: ids.SPECIES[i] if 0 <= i < len(ids.SPECIES) else str(i)  # noqa: E731
    species = [dict(id=int(vocab[i]), name=name(int(vocab[i])), team=float(u['team'][i]),
                    brought=float(u['brought'][i]), wins=float(u['wins'][i]))
               for i in range(S) if vocab[i] != 0 and u['team'][i] > 0]
    pn, pw = u['pair_n'], u['pair_wins']
    top = [i for i in np.argsort(-pn, kind='stable')[:LEAD_TOPK] if pn[i] > 0]
    leads = [dict(a=name(int(vocab[i // S])), b=name(int(vocab[i % S])), n=float(pn[i]), wins=float(pw[i])) for i in top]
    return dict(since_update=since, until_update=until, episodes=float(u['episodes']), species=species,
                lead_pairs=leads, lead_pairs_distinct=int((pn > 0).sum()))


def fmt(x):
    return float(x) if np.ndim(x) == 0 else np.asarray(x).tolist()


key = jax.random.PRNGKey(seed + 1 + int(ts.update))
carry = trainer.init_carry(key, ts)
if profile_updates:
    # Per-executable wall time of the split train step: each jitted call is wrapped to block on its result, so the
    # times add up to the update (minus Python dispatch). Opt-in; the normal loop below never runs these wrappers.
    import collections
    assert getattr(trainer, 'split', False), "profile_updates needs the split trainer"
    acc, cnt = collections.defaultdict(float), collections.Counter()

    def _timed(name, fn):
        def f(*a, **k):
            t0 = time.perf_counter()
            r = jax.block_until_ready(fn(*a, **k))
            acc[name] += time.perf_counter() - t0
            cnt[name] += 1
            return r
        return f
    for nm in ('_keys', '_act', '_env_step', '_post', '_update'):
        setattr(trainer, nm, _timed(nm, getattr(trainer, nm)))
    print("profile: warm-up update (compile or cache load) ...", flush=True)
    t0 = time.time()
    ts, carry, metrics = trainer.train_step(ts, carry)
    jax.block_until_ready(metrics)
    print(f"profile: warm-up {time.time() - t0:.1f}s", flush=True)
    acc.clear(); cnt.clear()
    t0 = time.time()
    for i in range(profile_updates):
        if profile_trace and i == profile_updates - 1:
            jax.profiler.start_trace(profile_trace)
        ts, carry, metrics = trainer.train_step(ts, carry)
        jax.block_until_ready(metrics)
        if profile_trace and i == profile_updates - 1:
            jax.profiler.stop_trace()
    wall = (time.time() - t0) / profile_updates
    print(f"profile: {profile_updates} updates, {wall:.2f} s/update, {num_envs} envs x {num_steps} steps")
    for nm in sorted(acc, key=lambda n: -acc[n]):
        per = acc[nm] / profile_updates
        print(f"profile:   {nm:10s} {per:7.2f} s/update ({100 * per / wall:5.1f}%)  {cnt[nm] // profile_updates:3d} calls, "
              f"{1e3 * acc[nm] / cnt[nm]:8.1f} ms/call")
    ms = jax.local_devices()[0].memory_stats() or {}
    print(f"profile: device memory peak {ms.get('peak_bytes_in_use', 0) / 2**30:.1f} GiB of "
          f"{ms.get('bytes_limit', 0) / 2**30:.1f} GiB")
    sys.exit(0)
start = int(ts.update)
t_last = time.time()
last_metrics = None
usage_since = start
print(f"compiling train_step (first update) ...")
heartbeat(start, 'compiling')
t_c = time.time()
u = start
while not total_updates or u < total_updates:
    ts, carry, metrics = trainer.train_step(ts, carry)
    u += 1
    last = bool(total_updates) and u == total_updates
    heartbeat(u, 'train')
    if arena is not None:
        arena.poll(u) # non-blocking: logs a finished background rating
    if u == start + 1:
        jax.block_until_ready(metrics)
        r0 = host_rss_gb()
        trim_host_memory()
        print(f"first update done in {time.time() - t_c:.1f}s (compile + run); gpu memory {gpu_mem_gb()}; host "
              f"{r0} -> after malloc_trim {host_rss_gb()}")
        t_last = time.time()
        n_since = 0
        continue
    n_since += 1
    if u % log_interval == 0 or last:
        m = {k: fmt(v) for k, v in jax.device_get(metrics).items()}
        now = time.time()
        dt = (now - t_last) / max(n_since, 1)
        train_seconds += now - t_last
        t_last, n_since = now, 0
        sps = num_envs * num_steps / dt
        if not math.isfinite(m['pg_loss'] + m['v_loss']):
            raise RuntimeError(f"non-finite loss at update {u}: {m}")
        mem = gpu_mem_gb()
        print(f"upd {u}: pg {m['pg_loss']:+.4f} v {m['v_loss']:.4f} ent {m['entropy']:.3f} kl {m['approx_kl']:.4f} "
              f"clip {m['clipfrac']:.3f} ep {m['epochs_used']:.2f} ev {m['explained_var']:.2f} | eps {m['episodes']:.0f} "
              f"win {m['win_rate']:.3f} (hof {m['win_rate_vs_hof']:.3f}) turns {m['ep_turns']:.1f} trunc "
              f"{m['trunc_rate']:.2f} | {dt * 1000:.0f}ms/upd {sps:.0f} env-steps/s"
              + (f" | gpu peak {mem['peak_bytes_in_use']:.1f}G" if 'peak_bytes_in_use' in mem else ""))
        log_line({'update': u, 'env_steps': u * num_envs * num_steps, 'env_steps_per_sec': sps,
                  'sec_per_update': dt, 'battles_per_sec': m['episodes'] / dt,
                  'decisions_per_sec': m['decision_frac'] * num_envs * num_steps * 2 / dt,
                  'train_hours': train_seconds / 3600, **{f'gpu/{k}': v for k, v in mem.items()}, **host_mem_log(),
                  **m})
        last_metrics = m
    if kn_referee_every > 0 and env == 'real' and u % kn_referee_every == 0:
        from train import kn_referee as KR
        t_r = time.time()
        kr = KR.from_carry(carry, the_env.cfg, the_env.dex)
        if kr:
            log_line({'update': u, **kr, 'kn/referee_seconds': time.time() - t_r})
    if u % eval_every == 0 or last:
        t_e = time.time()
        heartbeat(u, 'eval')
        ev, ratings = evaluate(u)
        ev['eval_seconds'] = time.time() - t_e
        print(f"eval {u}: Elo {ev['eval/elo']:.0f} (heuristic {ev['eval/elo_heuristic']:.0f}) | "
              + ', '.join(f"{k[5:-4]} {v:.2f}" for k, v in ev.items() if k.endswith('/win'))
              + f" ({time.time() - t_e:.1f}s)")
        trim_host_memory()
        log_line({'update': u, **ev, **host_mem_log()})
        print(f"host memory after eval: {host_rss_gb()}")
        usage, carry = trainer.take_usage(carry)
        hw, hg, hu = (np.asarray(x, np.float64) for x in (ts.hof_wins, ts.hof_games, ts.hof_update))
        diag = {'update': u, 'metrics': last_metrics, 'eval': ev, 'elo': ratings,
                'league': {'hof_update': np.asarray(ts.hof_update).tolist(), 'hof_wins': np.asarray(ts.hof_wins).tolist(),
                           'hof_games': np.asarray(ts.hof_games).tolist(), 'opp_cur': np.asarray(carry.opp_cur).tolist(),
                           'pfsp_p': PPO.pfsp_probs(pcfg, hw, hg, hu, xp=np).tolist(), 'latest_frac': latest_frac,
                           'sampling': league_sampling},
                'usage': usage_diag(usage, usage_since, u)}
        usage_since = u
        with open(os.path.join(out_dir, 'diagnostics', f'diag_{u}.json'), 'w') as f:
            json.dump(diag, f, indent=1)
        if arena is not None:
            arena.on_eval(u) # background: python -m arena rate run:{out_dir}@{u}
        t_last += time.time() - t_e # eval time is not training time
    if u % save_every == 0 or last:
        heartbeat(u, 'ckpt')
        save_checkpoint()
heartbeat(u, 'done')
if arena is not None:
    arena.close(u) # training is over: wait for a running rating so its line lands in train_log.jsonl
print(f"done at update {u}: {train_seconds / 3600:.2f} train hours")
