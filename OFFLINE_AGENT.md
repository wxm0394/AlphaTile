# Offline Agent

This module runs strictly against the local Match-3 simulator. Training uses Double DQN, and evaluation supports three policies: `random`, `heuristic`, and `dqn`.

## Installation & Smoke Verification

```bash
python -m pip install -r requirements-training.txt
python -m unittest -v test_simulator_regression test_offline_agent
python train_agent.py --steps 100 --batch-size 8 --capacity 100 --warmup 8 --eval-episodes 2 --max-steps 5 --output runs/smoke
```

## Training & Evaluation

```bash
python train_agent.py --steps 100000 --seed 42 --output runs/dqn
python evaluate_agent.py --policy dqn --checkpoint runs/dqn/best.pt --output runs/dqn-test.json
python evaluate_agent.py --policy heuristic --output runs/heuristic-test.json
python evaluate_agent.py --policy random --output runs/random-test.json
```

CPU is used by default. Pass `--device cuda` for training and evaluation when PyTorch matches your local CUDA driver. Use `--help` to inspect all flags.

`best.pt` stores the best validation network. `last.pt` stores optimizer, replay buffer, environment, and RNG state for resuming. When resuming, keep original hyperparameters and the same output directory; increasing `--steps` extends total steps and adjusts the remaining exploration decay schedule.

```bash
python train_agent.py --steps 120000 --output runs/dqn --resume runs/dqn/last.pt
```

Only load checkpoints from trusted sources. Validation starts at seed `1000000` by default and testing at `2000000`. Evaluation JSON records per-episode scores, steps, and elapsed time. Keep identical seeds and step limits when comparing policies (elapsed time varies with host load).

## Rules & Limitations

The board is `9x7` with six tile colors. Per-step reward equals raw simulator score divided by `1000`. Episodes terminate when no legal moves remain and truncate at the step limit. The model applies legal-action masking.

The simulator does not model all special tiles, level objectives, or physics of the live game. Offline scores do not directly predict live performance; evaluate training gains against baselines on an independent test split.
