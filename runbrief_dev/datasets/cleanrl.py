"""Open RL Benchmark slice: CleanRL's public Hugging Face model repos, replayed into MLflow.

The W&B projects behind openrlbenchmark need an API key, but CleanRL also pushes every
benchmark model to ``huggingface.co/cleanrl/<Env>-<algo>-seed<N>`` together with the run's
TensorBoard event file, so the same curves are readable anonymously. One experiment per
environment; runs are algorithm x seed, which is what you compare in RL.

Event files hold ``charts/episodic_return``, ``losses/*``, ``charts/SPS`` etc. per global env
step, plus a ``hyperparameters`` markdown table (``env_id``, ``seed``, ``total_timesteps``, ...)
that becomes the run's params. Everything else reuses :mod:`hub_logs`.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from . import hub_logs as H

PRIMARY = ("charts/episodic_return", "charts/avg_episodic_return", "eval/episodic_return")

# Atari: every envpool/Cleanba variant with its seeds (about 20 runs per game);
# MuJoCo / classic control: one seed per algorithm, but several algorithms per env.
ENVS = ("Breakout-v5", "Pong-v5", "Seaquest-v5", "SpaceInvaders-v5",
        "HalfCheetah-v4", "Walker2d-v4", "Hopper-v4", "CartPole-v1")

_REPO_RE = re.compile(r"^cleanrl/(?P<env>.+?)-(?P<algo>[a-z][a-z0-9_]*)-seed(?P<seed>\d+)$")


def parse_repo_id(repo_id: str) -> tuple[str, str, int] | None:
    m = _REPO_RE.match(repo_id)
    return (m["env"], m["algo"], int(m["seed"])) if m else None


def specs(envs=ENVS, n: int = 40) -> list[H.Spec]:
    return [H.Spec(f"cleanrl/{env}", ("cleanrl", env), n, "reinforcement-learning", PRIMARY, "max")
            for env in envs]


def fetch_all_listings(api, root: Path, envs=ENVS, sleep: float = 1.0) -> None:
    """One listing of the cleanrl org, split into the per-env listing files hub_logs expects."""
    if all(H.listing_path(root, s).exists() for s in specs(envs)):
        return
    by_env: dict[str, list[dict]] = {e: [] for e in envs}
    for m in api.list_models(author="cleanrl", limit=5000,
                             expand=["siblings", "tags", "createdAt", "author", "sha", "downloads"]):
        parsed = parse_repo_id(m.id)
        files = [s.rfilename for s in (m.siblings or [])]
        if not parsed or parsed[0] not in by_env or not any("tfevents" in f for f in files):
            continue
        by_env[parsed[0]].append({
            "id": m.id, "author": m.author, "sha": m.sha, "tags": list(m.tags or []),
            "created_at_ms": int(m.created_at.timestamp() * 1000) if m.created_at else 0,
            "downloads": m.downloads, "files": [f for f in files if "tfevents" in f or f == "README.md"]})
    for spec in specs(envs):
        env = spec.name.split("/", 1)[1]
        p = H.listing_path(root, spec)
        p.parent.mkdir(parents=True, exist_ok=True)
        # stable order: algorithm, then seed
        p.write_text(json.dumps(sorted(by_env[env], key=lambda r: parse_repo_id(r["id"])[1:])))
    time.sleep(sleep)
