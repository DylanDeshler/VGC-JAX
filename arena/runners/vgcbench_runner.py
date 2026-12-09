"""VGC-Bench behaviour-cloning anchor runner (runs in arena-venvs/vgcbench; setup: arena/setup_vgcbench.sh).

Contract: see common.py. Plays the VGC-Bench BC checkpoint (github.com/cameronangliss/vgc-bench, MIT; weights
HF cameronangliss/vgc-bench-models results/saves_bc/seed1/100.zip, MIT) on the local server with VGC-Bench's own
PolicyPlayer (observation embedding, poke-env fork action mask / action -> order, policy-chosen team preview),
imported from the pinned source clone. Policies:

- ``sample`` (the anchor ``vgcbench-bc``): samples from the masked policy distribution, as VGC-Bench's play.py does
  (PolicyPlayer's default deterministic=False). Seeded per process (torch.manual_seed(--seed)).
- ``argmax``: the most likely action (deterministic=True), for comparison only.

Adaptations (all here, the clone is never modified):

- Loading: the policy is built from its class with the checkpoint's kwargs (d_model 256, choose_on_teampreview) and
  ``policy.pth`` is loaded with ``torch.load(weights_only=True)``: SB3's ``PPO.load`` would unpickle the zip's
  cloudpickled ``data`` entries, which we never do. The zip's sha256 is checked against the pin first.
- Vocabulary: VGC-Bench indexes abilities / items / moves with ``list.index`` over data/*.json (scraped 2026-06,
  Reg M-B era) and raises on an unknown id. The lists are replaced by ``_Vocab`` lists whose ``index`` maps an unknown
  id to the list's unknown entry ("null" for abilities, "unknown_item" for items, "no move" for moves: the entries
  VGC-Bench itself uses for an unrevealed / missing value) and counts it (game event ``vocab_unknown``). Audit
  against the M-D legal pool of the pinned PS (arena/README.md): only the abilities Aura Guard (Mega Lucario-Z) and
  Special Order (the three Mega Tatsugiri) are missing; every legal item and move is in the vocabulary.
- Commander: a choice for a commanding Tatsugiri overflows on PS; the order is passed through the poke-env runner's
  ``_drop_commanding`` (the fork's action mask gives such a slot only "pass", which PS rejects for slot a).
- Open team sheets: play.py accepts them, but in a Bo1 the fork then waits for a ``|showteam|`` that never comes when
  the opponent declines (every other anchor does; sheets need both players), so the runner declines (no sheets).
- Fallbacks: if the policy code raises (an assertion in the embedding, an order not in the fork's valid orders), a
  random legal order is sent and counted in ``fallbacks``, as in the poke-env runner.

``VGCBENCH_THREADS`` (default 1) sets torch's intra-op threads; per-decision latency is reported on stderr at the end
and in each game event (``decision_ms``: mean, ``decision_ms_first``: the first decision of the process).
"""
from __future__ import annotations

import asyncio
import collections
import hashlib
import io
import json
import logging
import os
import sys
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402

WORKSPACE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
THIRD_PARTY = os.environ.get("VGCBENCH_THIRD_PARTY", os.path.join(WORKSPACE, "third_party"))
VGCBENCH_DIR = os.environ.get("VGCBENCH_DIR", os.path.join(THIRD_PARTY, "vgc-bench"))
MODEL = os.environ.get("VGCBENCH_MODEL", os.path.join(THIRD_PARTY, "vgcbench-models", "100.zip"))
#: pins, mirrored in arena/setup_vgcbench.sh and arena/anchors.py
VGCBENCH_COMMIT = "d79f9532947ac114dce1dda2456a590afcd375b2"
MODEL_SHA256 = "57f5edcab415cf6ccc1b6231923c8b66d3b1b7249b6b2562b97531471e4ca60b"
POLICY_KWARGS = {"d_model": 256, "choose_on_teampreview": True}   # the checkpoint's data["policy_kwargs"]
POLICIES = ("sample", "argmax")
UNKNOWN = {"abilities": "null", "items": "unknown_item", "moves": "no move"}


class _Vocab(list):
    """A VGC-Bench vocabulary whose ``index`` maps an unknown id to the unknown entry and counts it."""

    def __init__(self, entries, name: str):
        super().__init__(entries)
        self.name = name
        self.unk = list.index(self, UNKNOWN[name])
        self._pos = {e: i for i, e in reversed(list(enumerate(entries)))}   # first occurrence, as list.index
        self.misses: collections.Counter = collections.Counter()

    def index(self, x, *args):  # noqa: D401 - list API
        i = self._pos.get(x)
        if i is None:
            self.misses[x] += 1
            return self.unk
        return i


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_vgcbench(model_path: str = MODEL, threads: int = 1):
    """Import VGC-Bench from the clone (cwd = clone: its utils read data/*.json relatively), patch the vocabularies,
    build the policy and load the weights. Returns (PolicyPlayer class, policy, vocabs)."""
    if sha256_file(model_path) != MODEL_SHA256:
        raise SystemExit(f"{model_path}: sha256 does not match the pinned {MODEL_SHA256} (arena/setup_vgcbench.sh)")
    head = os.path.join(VGCBENCH_DIR, ".git", "HEAD")
    if os.path.exists(head) and open(head).read().strip() != VGCBENCH_COMMIT:
        raise SystemExit(f"{VGCBENCH_DIR}: not at the pinned commit {VGCBENCH_COMMIT} (arena/setup_vgcbench.sh)")
    import torch
    torch.set_num_threads(threads)
    os.chdir(VGCBENCH_DIR)
    sys.path.insert(0, VGCBENCH_DIR)
    import numpy as np
    from gymnasium.spaces import Box, Dict, MultiDiscrete
    from vgc_bench.src import policy_player as pp
    from vgc_bench.src import utils as vu
    from vgc_bench.src.policy import MaskedActorCriticPolicy
    vocabs = {}
    for name in ("abilities", "items", "moves"):
        v = _Vocab(getattr(vu, name), name)
        vocabs[name] = v
        setattr(pp, name, v)          # embed_pokemon reads the policy_player module globals
    obs_space = Dict({"observation": Box(-1, len(vu.moves), shape=(12 * vu.chunk_obs_len,), dtype=np.float32),
                      "action_mask": Box(0, 1, shape=(2 * vu.act_len,), dtype=np.int64)})
    policy = MaskedActorCriticPolicy(obs_space, MultiDiscrete([vu.act_len, vu.act_len]), lambda _: 0.0,
                                     **POLICY_KWARGS)
    with zipfile.ZipFile(model_path) as zf:
        state = torch.load(io.BytesIO(zf.read("policy.pth")), map_location="cpu", weights_only=True)
    policy.load_state_dict(state, strict=True)
    policy.set_training_mode(False)
    return pp.PolicyPlayer, policy, vocabs


def make_player(base, a, schedule, vocabs, deterministic: bool):
    from poke_env.player.battle_order import DefaultBattleOrder
    from pokeenv_runner import _drop_commanding

    class Anchor(base):
        def __init__(self, *args, **kw):
            super().__init__(*args, deterministic=deterministic, **kw)
            self.errors = collections.defaultdict(collections.Counter)
            self.n_done = 0
            self.lat: list[float] = []
            self.lat_game = collections.defaultdict(list)
            self.miss0 = {}

        async def _handle_battle_message(self, split_messages):
            tag = split_messages[0][0].lstrip(">") if split_messages and split_messages[0] else ""
            for m in split_messages[1:]:
                if len(m) > 2 and m[1] == "error":
                    kind = "invalid" if m[2].startswith("[Invalid choice]") else (
                        "unavailable" if m[2].startswith("[Unavailable choice]") else "other_error")
                    self.errors[tag][kind] += 1
            if a.log_dir and tag:
                with open(os.path.join(a.log_dir, f"{tag}.{a.username}.log"), "a") as f:
                    for m in split_messages[1:]:
                        f.write("|".join(m) + "\n")
            await super()._handle_battle_message(split_messages)

        def _timed(self, battle, fn):
            t = time.perf_counter()
            out = fn()
            dt = (time.perf_counter() - t) * 1000
            self.lat.append(dt)
            self.lat_game[battle.battle_tag].append(dt)
            return out

        def choose_move(self, battle):
            try:
                if battle._wait:
                    return DefaultBattleOrder()
                return _drop_commanding(battle, self._timed(battle, lambda: super(Anchor, self).choose_move(battle)))
            except Exception as e:  # the policy code failed: keep the battle going, count it
                self.errors[battle.battle_tag]["fallbacks"] += 1
                logging.getLogger("arena").warning("choose_move failed (%s: %s); random order", type(e).__name__, e)
                try:
                    return _drop_commanding(battle, self.choose_random_move(battle))
                except Exception:
                    return DefaultBattleOrder()

        def teampreview(self, battle):
            try:
                return self._timed(battle, lambda: super(Anchor, self).teampreview(battle))
            except Exception as e:
                self.errors[battle.battle_tag]["fallbacks"] += 1
                logging.getLogger("arena").warning("teampreview failed (%s: %s); random", type(e).__name__, e)
                return self.random_teampreview(battle)

        def _battle_finished_callback(self, battle):
            k = self.n_done
            self.n_done += 1
            row = schedule.asked[k] if k < len(schedule.asked) else {"id": None, "packed": ""}
            shown = [p.species for p in battle.team.values()]
            err = self.errors.get(battle.battle_tag, {})
            miss = {f"{n}:{x}": c for n, v in vocabs.items() for x, c in v.misses.items()}
            new = {x: c - self.miss0.get(x, 0) for x, c in miss.items() if c - self.miss0.get(x, 0) > 0}
            self.miss0 = miss
            lat = self.lat_game.pop(battle.battle_tag, [])
            common.emit(event="game", room=battle.battle_tag, team_id=row["id"],
                        team_ok=common.species_match(row["packed"], shown), side=battle.player_role,
                        won=battle.won, tie=bool(battle.finished and battle.won is None), finished=battle.finished,
                        turns=battle.turn, invalid=err.get("invalid", 0), unavailable=err.get("unavailable", 0),
                        fallbacks=err.get("fallbacks", 0), unknown_lines=0, unknown_sample=[],
                        decisions=len(lat), vocab_unknown=sum(new.values()), vocab_unknown_ids=new,
                        decision_ms=round(sum(lat) / len(lat), 2) if lat else None,
                        decision_ms_first=round(self.lat[0], 1) if self.lat else None,
                        reason=None if battle.finished else "unfinished")

    return Anchor


def run(a) -> int:
    from poke_env import AccountConfiguration, ServerConfiguration
    from pokeenv_runner import Schedule
    threads = int(os.environ.get("VGCBENCH_THREADS", "1"))
    t0 = time.time()
    base, policy, vocabs = load_vgcbench(threads=threads)
    import torch
    torch.manual_seed(a.seed)
    load_s = time.time() - t0
    rows = common.load_teams(a.teams, a.games)
    schedule = Schedule(rows)
    server = ServerConfiguration(f"ws://127.0.0.1:{a.port}/showdown/websocket", "http://127.0.0.1:9/unused")
    cls = make_player(base, a, schedule, vocabs, deterministic=a.policy == "argmax")
    player = cls(policy=policy, account_configuration=AccountConfiguration(a.username, None),
                 battle_format=common.FORMAT, server_configuration=server, max_concurrent_battles=1, team=schedule,
                 accept_open_team_sheet=False, log_level=logging.WARNING)
    t1 = time.time()
    while not player.ps_client.logged_in.is_set():
        if time.time() - t1 > 30:
            raise SystemExit("vgcbench: not logged in after 30 s")
        time.sleep(0.1)
    common.emit(event="ready")
    if a.role == "challenge":
        asyncio.run(player.send_challenges(a.opponent, a.games))
    else:
        asyncio.run(player.accept_challenges(a.opponent, a.games))
    lat = sorted(player.lat)
    stats = dict(event="latency", threads=torch.get_num_threads(), load_s=round(load_s, 2), decisions=len(lat),
                 first_ms=round(player.lat[0], 1) if lat else None,
                 median_ms=round(lat[len(lat) // 2], 2) if lat else None,
                 p90_ms=round(lat[int(len(lat) * 0.9)], 2) if lat else None,
                 mean_ms=round(sum(lat) / len(lat), 2) if lat else None, games=player.n_done,
                 vocab_unknown={f"{n}:{x}": c for n, v in vocabs.items() for x, c in v.misses.items()},
                 wall_s=round(time.time() - t0, 1))
    print(json.dumps(stats), file=sys.stderr, flush=True)
    common.emit(event="done", games=player.n_done)
    return 0


def main() -> int:
    a = common.parse_args(POLICIES)
    if a.log_dir:
        a.log_dir = os.path.abspath(a.log_dir)
        os.makedirs(a.log_dir, exist_ok=True)
    a.teams = os.path.abspath(a.teams)       # load_vgcbench changes the working directory
    try:
        return run(a)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
