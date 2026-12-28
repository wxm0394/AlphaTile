"""Double DQN and compact replay storage for the offline environment."""
from __future__ import annotations

import random

import numpy as np
import torch
from torch import nn

from match3_env import ACTION_COUNT, ROWS, COLS


class QNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(8, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.Flatten(), nn.Linear(64 * ROWS * COLS, 256), nn.ReLU(),
            nn.Linear(256, ACTION_COUNT),
        )

    def forward(self, x):
        return self.net(x)


def pack(obs):
    return np.asarray(obs).argmax(axis=0).astype(np.uint8)


def unpack(packed):
    return np.eye(8, dtype=np.float32)[packed].transpose(0, 3, 1, 2).copy()


class Replay:
    def __init__(self, capacity):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.size = self.pos = 0
        self.data = {}

    def add(self, obs, action, reward, next_obs, done, mask):
        if not self.data:
            self.data = {
                "obs": np.empty((self.capacity, ROWS, COLS), np.uint8),
                "next": np.empty((self.capacity, ROWS, COLS), np.uint8),
                "actions": np.empty(self.capacity, np.int64),
                "rewards": np.empty(self.capacity, np.float32),
                "done": np.empty(self.capacity, bool),
                "mask": np.empty((self.capacity, ACTION_COUNT), bool),
            }
        values = (pack(obs), pack(next_obs), action, reward, done, mask)
        for key, value in zip(self.data, values):
            self.data[key][self.pos] = value
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch, rng, device):
        indices = rng.choice(self.size, size=batch, replace=False)
        d = {k: v[indices] for k, v in self.data.items()}
        d["obs"], d["next"] = unpack(d["obs"]), unpack(d["next"])
        return {k: torch.as_tensor(v, device=device) for k, v in d.items()}

    def state_dict(self):
        return {"capacity": self.capacity, "size": self.size, "pos": self.pos,
                "data": {k: v[:self.size].copy() for k, v in self.data.items()}}

    def load_state_dict(self, state):
        if state["capacity"] != self.capacity:
            raise ValueError("Replay capacity mismatch")
        self.size, self.pos = state["size"], state["pos"]
        self.data = {}
        for k, v in state["data"].items():
            arr = np.empty((self.capacity, *v.shape[1:]), dtype=v.dtype)
            arr[:self.size] = v
            self.data[k] = arr


def masked_argmax(values, masks):
    return values.masked_fill(~masks, -torch.inf).argmax(dim=1)


class DQNAgent:
    def __init__(self, device="cpu", lr=3e-4, gamma=0.99, capacity=100_000, seed=42):
        self.device = torch.device(device)
        self.online = QNetwork().to(self.device)
        self.target = QNetwork().to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=lr)
        self.gamma = gamma
        self.replay = Replay(capacity)
        self.rng = np.random.default_rng(seed)
        self.steps = 0

    @torch.no_grad()
    def act(self, obs, mask, epsilon=0.0):
        legal = np.flatnonzero(mask)
        if not len(legal):
            raise ValueError("No legal actions")
        if self.rng.random() < epsilon:
            return int(self.rng.choice(legal))
        x = torch.as_tensor(obs[None], device=self.device)
        q = self.online(x)
        m = torch.as_tensor(mask[None], dtype=torch.bool, device=self.device)
        return int(masked_argmax(q, m).item())

    def update(self, batch_size=64):
        d = self.replay.sample(batch_size, self.rng, self.device)
        q = self.online(d["obs"]).gather(1, d["actions"][:, None]).squeeze(1)
        with torch.no_grad():
            next_actions = masked_argmax(self.online(d["next"]), d["mask"])
            next_q = self.target(d["next"]).gather(1, next_actions[:, None]).squeeze(1)
            # No bootstrap at either episode boundary, including empty masks.
            next_q = torch.where(d["done"] | ~d["mask"].any(dim=1), 0.0, next_q)
            target = d["rewards"] + self.gamma * next_q
        loss = nn.functional.smooth_l1_loss(q, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()
        return float(loss.detach().cpu())

    def sync_target(self):
        self.target.load_state_dict(self.online.state_dict())

    def state_dict(self):
        return {"online": self.online.state_dict(), "target": self.target.state_dict(),
                "optimizer": self.optimizer.state_dict(), "replay": self.replay.state_dict(),
                "rng": self.rng.bit_generator.state, "steps": self.steps,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if self.device.type == "cuda" else None}

    def load_state_dict(self, state):
        self.online.load_state_dict(state["online"])
        self.target.load_state_dict(state["target"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.replay.load_state_dict(state["replay"])
        self.rng.bit_generator.state = state["rng"]
        self.steps = state["steps"]
        torch.set_rng_state(state["torch_rng"].cpu())
        if state["cuda_rng"] is not None and self.device.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
