"""Replay capture on disk (design 13, Playback): the trainer's side of the battle viewer. numpy only (no JAX), so the
dashboard and the tests import it freely.

Per evaluation, train/pilot_ppo.py picks `replay_n` battles at random among all of the evaluation's battles (every
opponent x num_envs envs; not per opponent: `pick`), captures them during the evaluation (train/ppo.py
Trainer.evaluate_capture) and writes them here:

  {out_dir}/replays/index.jsonl          one row per battle (`index_row`: update, opponent, opp_kind, env, learner seat,
                                         outcome, turns, end reason, error flags, events overflow, species of both
                                         teams + brought 4, megas used, learner mean normalised entropy, min value, max
                                         |value swing|, the learner's value per decision, file)
  {out_dir}/replays/u<update>/<id>.npz   the battle (`battle_arrays`): its first battle only (an env auto-resets and
                                         keeps playing; the evaluation also scores only the first battle)

npz keys. Per env step t < T ([T, ...]): action [T,2] (env actions of seats 0 / 1), has_dec [T,2], reward [T,2], done,
trunc, turn, end_reason, winner, err (u32 error flags), remaining [T,2], hp_frac [T,2] (HP-fraction sums), team_ids
[T,2], ev_rec [T,NE,8] + ev_n [T] (the PublicEvents each step wrote; ev_n > NE: the ring overflowed and the oldest
ev_n - NE records are lost; absent for envs without step events). Per decision step (dec_step [D]: steps where either
seat had a decision, the obs both seats acted on): obs/<field> [D,2,...] (both seats' Obs; Bo1 runs add
obs/bel/<field>: each seat's belief about the other's sheet), intro_l/<key> [D,...] (P.introspect of the learner seat)
and, against a policy opponent, intro_o/<key>. fin_obs/<field> [2,...]: both seats' obs at the battle's end (absent
when unfinished). meta (a JSON string): update, opponent, opp_kind, env, learner_seat, num_envs, n_steps, id, plus the
RNG keys for deterministic re-simulation (key: the evaluation call key; reset_key; step_keys [T,2]: step t's key k_t,
from which the trainer derives (learner, opponent, env) = split(k_t, 3) and env e's step key = split(env key, B)[e];
env e's reset key = split(reset_key, B)[e]).

Retention (`retain`, after every evaluation): keep the replays of the current best snapshot by Elo (latest fit) and of
the 3 most recent evaluations; delete the rest (directories and index rows). Best is recomputed each time.
"""
from __future__ import annotations

import json
import os
import re
import shutil

import numpy as np

REPLAYS = "replays"
INDEX = "index.jsonl"
NE = 64                                                        # == vgcjax.battle.state.NE (tests/unit/test_replays.py)
END_REASONS = ("none", "ko", "turn_cap", "tie", "error")      # == train.ppo.END_REASONS
KEEP_RECENT = 3


# ------------------------------------------------------------------------------------------------------------ picking
def pick(rng: np.random.Generator, n_opps: int, num_envs: int, n: int) -> dict[int, list[int]]:
    """n battles drawn uniformly without replacement among n_opps x num_envs -> {opponent index: sorted env indices}."""
    total = n_opps * num_envs
    flat = rng.choice(total, size=min(n, total), replace=False)
    out: dict[int, list[int]] = {}
    for f in sorted(int(x) for x in flat):
        out.setdefault(f // num_envs, []).append(f % num_envs)
    return out


def pad_idx(envs: list[int], k: int) -> np.ndarray:
    """Fixed-size [k] env index vector (one compiled capture program): envs padded by repeating the first."""
    assert 0 < len(envs) <= k
    return np.asarray(list(envs) + [envs[0]] * (k - len(envs)), np.int32)


# ------------------------------------------------------------------------------------------------------------ battles
def _flatten(prefix: str, tree, out: dict):
    """Obs / BObs / dict pytree (numpy leaves) -> flat npz keys."""
    if isinstance(tree, dict):
        for k, v in tree.items():
            _flatten(f"{prefix}/{k}", v, out)
    elif hasattr(tree, "__dataclass_fields__"):
        for k in tree.__dataclass_fields__:
            _flatten(f"{prefix}/{k}", getattr(tree, k), out)
    elif tree is not None:
        out[prefix] = np.asarray(tree)


def _obs_fields(tree) -> dict:
    """Obs or BObs -> {field: array}; BObs's belief under 'bel/<field>'."""
    out: dict = {}
    if hasattr(tree, "bel") and hasattr(tree, "obs"):
        _flatten("", tree.obs, out)
        _flatten("bel", tree.bel, out)
    else:
        _flatten("", tree, out)
    return {k.lstrip("/"): v for k, v in out.items()}


def battle_arrays(cap: dict, j: int, meta: dict) -> dict:
    """The npz arrays of captured slot j (its first battle). cap: Trainer.evaluate_capture's capture."""
    st = cap["steps"]
    n = int(cap["n_steps"])
    ds = int(cap["done_step"][j])
    T = ds + 1 if ds >= 0 else n
    arr: dict = {}
    for k in ("action", "has_dec", "reward", "done", "trunc", "turn", "end_reason", "winner", "err", "remaining",
              "hp_frac", "team_ids", "ev_rec", "ev_n"):
        if k in st:
            arr[k] = np.asarray(st[k][:T, j])
    hd = arr["has_dec"]
    dec = np.flatnonzero(hd.any(axis=1) | (np.arange(T) == 0))
    arr["dec_step"] = dec.astype(np.int32)
    for f, v in _obs_fields(st["obs"]).items():
        arr[f"obs/{f}"] = np.asarray(v[:T, j][dec])
    for who in ("intro_l", "intro_o"):
        if who in st:
            for f, v in st[who].items():
                arr[f"{who}/{f}"] = np.asarray(v[:T, j][dec])
    if ds >= 0:
        for f, v in _obs_fields(cap["fin_obs"]).items():
            arr[f"fin_obs/{f}"] = np.asarray(v[j])
    meta = dict(meta, n_steps=T, finished=ds >= 0, key=np.asarray(cap["key"]).tolist(),
                reset_key=np.asarray(cap["reset_key"]).tolist())
    arr["step_keys"] = np.asarray(cap["step_keys"][:T])
    arr["meta"] = np.asarray(json.dumps(meta))
    return arr


def _species_names():
    from vgcjax.data import ids
    return ids.SPECIES


def _err_names(flags: int) -> list[str]:
    from vgcjax.battle import errors
    return errors.describe(int(flags))


def index_row(arr: dict, meta: dict) -> dict:
    """The index.jsonl row of one battle (arrays as written by battle_arrays)."""
    sp = _species_names()
    name = lambda i: sp[i] if 0 < i < len(sp) else ""  # noqa: E731
    seat = int(meta["learner_seat"])
    T = len(arr["turn"])
    done = bool(arr["done"][-1])
    r = float(arr["reward"][-1, seat])
    outcome = ("win" if r > 0 else "loss" if r < 0 else "draw") if done else "unfinished"
    sheet = arr["obs/sheet"]                                   # [D, 2(seat), 2(own/opp), 6, F]
    mon = arr["obs/mon"]                                       # [D, 2, 2, 4, 22]
    teams, brought = [], []
    last = {k[8:]: v for k, v in arr.items() if k.startswith("fin_obs/")}
    for s in (seat, 1 - seat):
        sh = sheet[0, s, 0, :, 0].astype(int)
        teams.append([name(i) for i in sh])
        # brought order from the seat's own mon rows after team preview (the first obs past preview, or the end)
        rows = None
        for d in range(sheet.shape[0]):
            if arr["obs/meta"][d, s, 0] != 0:
                rows = mon[d, s, 0]
                break
        if rows is None and last:
            rows = last["mon"][s, 0]
        brought.append([name(int(sh[int(x[1])])) for x in rows if x[0] > 0] if rows is not None else [])
    side_last = last["side"] if last else arr["obs/side"][-1]
    megas = [int(side_last[seat, 0, 2]), int(side_last[1 - seat, 0, 2])]
    errs = int(np.bitwise_or.reduce(arr["err"].astype(np.uint64))) if len(arr["err"]) else 0
    ent = val = None
    swing = None
    values = []
    if "intro_l/entropy" in arr:
        dm = arr["has_dec"][arr["dec_step"], seat]
        e, ln, v = arr["intro_l/entropy"][dm], arr["intro_l/log_n"][dm], arr["intro_l/value"][dm]
        ok = ln > 1e-6
        ent = float(np.mean(e[ok] / ln[ok])) if ok.any() else None
        val = float(v.min()) if len(v) else None
        swing = float(np.max(np.abs(np.diff(v)))) if len(v) > 1 else 0.0
        values = [round(float(x), 3) for x in v]
    ov = int((arr["ev_n"] > NE).sum()) if "ev_n" in arr else None
    end = int(arr["end_reason"][-1]) if done else 0
    return dict(id=meta["id"], update=int(meta["update"]), opponent=meta["opponent"], opp_kind=int(meta["opp_kind"]),
                env=int(meta["env"]), learner_seat=seat, outcome=outcome, turns=int(arr["turn"][-1]), steps=T,
                end_reason=END_REASONS[end] if 0 <= end < len(END_REASONS) else str(end), err_flags=errs,
                errors=[e for e in _err_names(errs) if e != "ERR_TURN_CAP"], events_overflow=ov,
                team_l=teams[0], team_o=teams[1], brought_l=brought[0], brought_o=brought[1], megas=megas,
                entropy_norm=ent, min_value=val, max_value_swing=swing, values=values,
                file=f"u{int(meta['update'])}/{meta['id']}.npz")


def write_capture(out_dir: str, update: int, opponent: str, opp_kind: int, cap: dict, envs: list[int]) -> list[dict]:
    """Write the battles of `envs` (the first len(envs) capture slots) and append their index rows."""
    d = os.path.join(out_dir, REPLAYS, f"u{update}")
    os.makedirs(d, exist_ok=True)
    rows = []
    for j, e in enumerate(envs):
        bid = f"u{update}-{re.sub(r'[^A-Za-z0-9_.-]', '_', opponent)}-e{e}"
        meta = dict(id=bid, update=int(update), opponent=opponent, opp_kind=int(opp_kind), env=int(e),
                    learner_seat=int(e) % 2, num_envs=int(cap["num_envs"]), opp_policy=bool(cap["opp_policy"]))
        arr = battle_arrays(cap, j, meta)
        tmp = os.path.join(d, f"{bid}.tmp.npz")
        np.savez_compressed(tmp, **arr)
        os.replace(tmp, os.path.join(d, f"{bid}.npz"))
        rows.append(index_row(arr, meta))
    with open(os.path.join(out_dir, REPLAYS, INDEX), "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return rows


# ------------------------------------------------------------------------------------------------------------ index
def read_index(out_dir: str) -> list[dict]:
    p = os.path.join(out_dir, REPLAYS, INDEX)
    rows = []
    try:
        with open(p) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass                                   # a line being written
    except OSError:
        pass
    return rows


def best_snapshot(ratings: dict) -> int | None:
    """The update of the best rated snapshot ('u<update>' keys) in an Elo fit, or None."""
    best = None
    for k, v in (ratings or {}).items():
        m = re.fullmatch(r"u(\d+)", str(k))
        if m and v is not None and np.isfinite(v) and (best is None or v > best[0]):
            best = (float(v), int(m.group(1)))
    return best[1] if best else None


def kept_updates(updates, best: int | None, keep_recent: int = KEEP_RECENT) -> set[int]:
    ups = sorted(set(int(u) for u in updates))
    keep = set(ups[-keep_recent:]) if keep_recent > 0 else set()
    if best is not None and best in ups:
        keep.add(best)
    return keep


def retain(out_dir: str, ratings: dict, keep_recent: int = KEEP_RECENT) -> dict:
    """Prune replays to the best snapshot by Elo + the keep_recent most recent evaluations. Returns
    {kept: [updates], removed: [updates], best}."""
    root = os.path.join(out_dir, REPLAYS)
    if not os.path.isdir(root):
        return dict(kept=[], removed=[], best=None)
    rows = read_index(out_dir)
    dirs = {int(m.group(1)) for x in os.listdir(root) if (m := re.fullmatch(r"u(\d+)", x))}
    best = best_snapshot(ratings)
    keep = kept_updates({r["update"] for r in rows} | dirs, best, keep_recent)
    removed = sorted(u for u in dirs | {r["update"] for r in rows} if u not in keep)
    for u in removed:
        shutil.rmtree(os.path.join(root, f"u{u}"), ignore_errors=True)
    if any(r["update"] not in keep for r in rows):
        tmp = os.path.join(root, INDEX + ".tmp")
        with open(tmp, "w") as f:
            for r in rows:
                if r["update"] in keep:
                    f.write(json.dumps(r) + "\n")
        os.replace(tmp, os.path.join(root, INDEX))
    return dict(kept=sorted(keep), removed=removed, best=best)
