"""Evaluate offline policies on a fixed, independent seed set."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from match3_env import ACTION_INDEX, Match3Env

TEST_SEED = 2_000_000
VALIDATION_SEED = 1_000_000


def load_policy(policy, checkpoint=None, device="cpu"):
    if policy == "random":
        return None
    if policy == "heuristic":
        from logic_solver import LogicSolver
        return LogicSolver()
    if policy == "dqn":
        if not checkpoint:
            raise ValueError("DQN requires a checkpoint")
        import torch
        from dqn_agent import QNetwork
        # Only load checkpoints produced by this project from trusted sources.
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        model = QNetwork().to(device)
        model.load_state_dict(state["online"])
        model.eval()
        return model
    raise ValueError("Unknown policy")


def evaluate(policy="random", checkpoint=None, episodes=100, seed=TEST_SEED,
             max_steps=50, device="cpu", model=None):
    if episodes < 1:
        raise ValueError("episodes must be positive")
    if model is None:
        model = load_policy(policy, checkpoint, device)
    records = []
    for episode in range(episodes):
        episode_seed = seed + episode
        rng = np.random.default_rng(episode_seed)
        env = Match3Env(max_steps, episode_seed)
        obs, info = env.reset()
        score = steps = 0
        decision_seconds = 0.0
        while True:
            mask = info["legal_action_mask"]
            start = time.perf_counter()
            if policy == "random":
                action = int(rng.choice(np.flatnonzero(mask)))
            elif policy == "heuristic":
                move = model.find_best_move(env.board)
                action = ACTION_INDEX.get(move)
                if action is None or not mask[action]:
                    action = int(np.flatnonzero(mask)[0])
            else:
                import torch
                from dqn_agent import masked_argmax
                with torch.no_grad():
                    q = model(torch.as_tensor(obs[None], device=device))
                    action = int(masked_argmax(q, torch.as_tensor(
                        mask[None], device=device)).item())
            decision_seconds += time.perf_counter() - start
            obs, _, terminated, truncated, info = env.step(action)
            score += info["raw_score"]
            steps += 1
            if terminated or truncated:
                break
        records.append({"seed": episode_seed, "score": score, "steps": steps,
                        "dead": terminated, "decision_seconds": decision_seconds})
    return {
        "policy": policy, "seed": seed, "episodes": episodes, "max_steps": max_steps,
        "mean_score": float(np.mean([r["score"] for r in records])),
        "std_score": float(np.std([r["score"] for r in records])),
        "mean_steps": float(np.mean([r["steps"] for r in records])),
        "dead_rate": float(np.mean([r["dead"] for r in records])),
        "mean_decision_ms": 1000 * sum(r["decision_seconds"] for r in records)
                            / sum(r["steps"] for r in records),
        "results": records,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", choices=["random", "heuristic", "dqn"], default="random")
    parser.add_argument("--checkpoint")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=TEST_SEED)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", default="runs/evaluation.json")
    args = parser.parse_args()
    if args.policy == "dqn":
        import torch
        torch.set_num_threads(1)
    result = evaluate(args.policy, args.checkpoint, args.episodes, args.seed,
                      args.max_steps, args.device)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
