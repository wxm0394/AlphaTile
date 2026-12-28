"""Train a Double DQN exclusively against the offline simulator."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from dqn_agent import DQNAgent
from evaluate_agent import evaluate, VALIDATION_SEED
from match3_env import Match3Env


def save_checkpoint(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", default="runs/dqn")
    p.add_argument("--device", default="cpu")
    p.add_argument("--max-steps", type=int, default=50)
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--capacity", type=int, default=100_000)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--update-interval", type=int, default=4)
    p.add_argument("--target-interval", type=int, default=1000)
    p.add_argument("--eval-interval", type=int, default=5000)
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--resume")
    args = p.parse_args()
    if min(args.steps, args.max_steps, args.batch_size, args.capacity,
           args.update_interval, args.target_interval, args.eval_interval,
           args.eval_episodes) < 1 or args.warmup < 0:
        p.error("Step counts and sizes must be positive; warmup may be zero")
    if args.capacity < args.batch_size or not 0 <= args.gamma <= 1 or args.lr <= 0:
        p.error("Invalid capacity, batch size, gamma or learning rate")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        p.error("CUDA is unavailable")
    torch.set_num_threads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    config = {k: v for k, v in vars(args).items() if k not in ("resume", "output", "device")}
    agent = DQNAgent(args.device, args.lr, args.gamma, args.capacity, args.seed)
    env = Match3Env(args.max_steps, args.seed)
    obs, info = env.reset()
    best = float("-inf")
    if args.resume:
        state = torch.load(args.resume, map_location=args.device, weights_only=False)
        # Total step budget may be extended, but it also determines epsilon.
        for key in config:
            if key != "steps" and config[key] != state["config"][key]:
                p.error(f"Resume configuration differs for {key}")
        agent.load_state_dict(state["agent"])
        env.load_state_dict(state["env"])
        best = state["best"]
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        from match3_env import encode, legal_action_mask
        obs = encode(env.board)
        info = {"legal_action_mask": legal_action_mask(env.board)}
        if env.done:
            obs, info = env.reset()
    if agent.steps > args.steps:
        p.error("Checkpoint is beyond requested step budget")

    def checkpoint():
        return {"agent": agent.state_dict(), "online": agent.online.state_dict(),
                "env": env.state_dict(), "config": config, "best": best,
                "python_rng": random.getstate(), "numpy_rng": np.random.get_state()}

    while agent.steps < args.steps:
        epsilon = max(0.05, 1.0 - 0.95 * agent.steps / max(1, int(args.steps * 0.8)))
        action = agent.act(obs, info["legal_action_mask"], epsilon)
        nxt, reward, terminated, truncated, next_info = env.step(action)
        done = terminated or truncated
        agent.replay.add(obs, action, reward, nxt, done, next_info["legal_action_mask"])
        agent.steps += 1
        if (agent.steps >= args.warmup and agent.steps % args.update_interval == 0
                and agent.replay.size >= args.batch_size):
            agent.update(args.batch_size)
        if agent.steps % args.target_interval == 0:
            agent.sync_target()
        if done:
            obs, info = env.reset()
        else:
            obs, info = nxt, next_info
        if agent.steps % args.eval_interval == 0 or agent.steps == args.steps:
            result = evaluate("dqn", episodes=args.eval_episodes, seed=VALIDATION_SEED,
                              max_steps=args.max_steps, device=args.device, model=agent.online)
            if result["mean_score"] > best:
                best = result["mean_score"]
                save_checkpoint(out / "best.pt", {"online": agent.online.state_dict(),
                                                   "config": config, "step": agent.steps})
            print(f"step={agent.steps} validation_score={result['mean_score']:.2f}", flush=True)
            with (out / "validation.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"step": agent.steps, "mean_score": result["mean_score"],
                                    "std_score": result["std_score"]}) + "\n")
            save_checkpoint(out / "last.pt", checkpoint())
    print(f"Training complete at step {agent.steps}; checkpoints in {out}")


if __name__ == "__main__":
    main()
