"""Offline environment and optional PyTorch regression tests."""
import importlib.util
import unittest

import numpy as np

import simulator
from match3_env import ACTIONS, ACTION_COUNT, Match3Env, legal_action_mask


class EnvironmentTests(unittest.TestCase):
    def test_actions_and_seed(self):
        self.assertEqual(ACTION_COUNT, 110)
        self.assertEqual(len(set(ACTIONS)), 110)
        for (r, c), (s, d) in ACTIONS:
            self.assertEqual(abs(r-s) + abs(c-d), 1)
        a, b = Match3Env(3, 42), Match3Env(3, 42)
        x, info = a.reset()
        y, other = b.reset()
        np.testing.assert_array_equal(x, y)
        self.assertEqual(x.shape, (8, 9, 7))
        self.assertFalse(simulator._find_matches(a.board)["cells"])
        self.assertTrue(info["legal_action_mask"].any())
        for _ in range(3):
            action = int(np.flatnonzero(info["legal_action_mask"])[0])
            x, reward, term, trunc, info = a.step(action)
            y, reward2, term2, trunc2, other = b.step(action)
            np.testing.assert_array_equal(x, y)
            self.assertEqual((reward, term, trunc), (reward2, term2, trunc2))
            if term or trunc:
                break

    def test_mask_matches_physics(self):
        env = Match3Env(seed=123)
        env.reset()
        mask = legal_action_mask(env.board)
        for i, ((r, c), (s, d)) in enumerate(ACTIONS):
            board = simulator._perform_swap(env.board, r, c, s, d)
            self.assertEqual(bool(mask[i]), bool(simulator._find_matches(board)["cells"]))

    def test_invalid_and_restore(self):
        env = Match3Env(2, 9)
        env.reset()
        state = env.state_dict()
        with self.assertRaises(ValueError):
            env.step(ACTION_COUNT)
        np.testing.assert_array_equal(env.board, state["board"])
        action = int(np.flatnonzero(legal_action_mask(env.board))[0])
        first = env.step(action)
        env.load_state_dict(state)
        second = env.step(action)
        np.testing.assert_array_equal(first[0], second[0])
        self.assertEqual(first[1:4], second[1:4])

    def test_obstacles_and_horizon(self):
        board = np.full((9, 7), -1)
        self.assertFalse(legal_action_mask(board).any())
        env = Match3Env(1, 42)
        _, info = env.reset()
        _, _, term, trunc, _ = env.step(int(np.flatnonzero(info["legal_action_mask"])[0]))
        self.assertTrue(term or trunc)
        with self.assertRaises(RuntimeError):
            env.step(0)

    def test_evaluation(self):
        from evaluate_agent import evaluate
        for policy in ("random", "heuristic"):
            a = evaluate(policy, episodes=2, max_steps=2)
            b = evaluate(policy, episodes=2, max_steps=2)
            self.assertEqual(a["mean_score"], b["mean_score"])
            self.assertEqual(a["mean_steps"], b["mean_steps"])


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch not installed")
class DQNTests(unittest.TestCase):
    def test_mask_update_and_restore(self):
        import torch
        from dqn_agent import DQNAgent, masked_argmax
        torch.set_num_threads(1)
        self.assertEqual(masked_argmax(torch.tensor([[100., 1.]]),
                                       torch.tensor([[False, True]])).item(), 1)
        env = Match3Env(2, 3)
        obs, info = env.reset()
        agent = DQNAgent(capacity=4)
        for _ in range(2):
            action = agent.act(obs, info["legal_action_mask"], 1.0)
            nxt, reward, term, trunc, next_info = env.step(action)
            agent.replay.add(obs, action, reward, nxt, term or trunc,
                             next_info["legal_action_mask"])
            obs, info = nxt, next_info
        self.assertTrue(np.isfinite(agent.update(2)))
        state = agent.state_dict()
        restored = DQNAgent(capacity=4)
        restored.load_state_dict(state)
        self.assertEqual(restored.replay.size, 2)
        for a, b in zip(agent.online.parameters(), restored.online.parameters()):
            torch.testing.assert_close(a, b)


if __name__ == "__main__":
    unittest.main()
