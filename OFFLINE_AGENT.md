# 离线 Agent

本系统仅运行本地三消模拟器。训练使用 Double DQN，评估支持 random、heuristic、dqn 三种策略。

## 安装与快速验证

```bash
python -m pip install -r requirements-training.txt
python -m unittest -v test_simulator_regression test_offline_agent
python train_agent.py --steps 100 --batch-size 8 --capacity 100 --warmup 8 --eval-episodes 2 --max-steps 5 --output runs/smoke
```

## 训练和评估

```bash
python train_agent.py --steps 100000 --seed 42 --output runs/dqn
python evaluate_agent.py --policy dqn --checkpoint runs/dqn/best.pt --output runs/dqn-test.json
python evaluate_agent.py --policy heuristic --output runs/heuristic-test.json
python evaluate_agent.py --policy random --output runs/random-test.json
```

默认使用 CPU。可在训练和评估命令中指定 `--device cuda`，前提是 PyTorch 与本机驱动兼容。使用 `--help` 查看参数。

`best.pt` 保存验证集最佳网络。 `last.pt` 保存优化器、回放、环境和随机数状态，支持续训。恢复时保持原训练参数并使用同一输出目录，可通过 `--steps` 增加总步数。增加总步数会改变后续探索率衰减计划。

```bash
python train_agent.py --steps 120000 --output runs/dqn --resume runs/dqn/last.pt
```

仅加载可信来源的检查点。验证默认从种子 1000000 开始，测试从 2000000 开始。评估 JSON 包含逐局得分、步数和耗时。比较策略时保持相同种子和步数上限。耗时受机器负载影响。

## 规则与限制

棋盘为 9×7，六种颜色。每步奖励为模拟器原始得分除以 1000。无合法动作时结束，达到步数上限时截断。模型使用合法动作掩码。

模拟器不包含真实游戏的全部特殊方块、关卡目标和物理规则。离线得分不能直接代表真实游戏表现。训练效果需通过独立测试集与基线比较。
