# CartPole Double DQN

基于 Gymnasium `CartPole-v1` 的 Double DQN 强化学习控制实现，仅包含训练与可视化代码，适用于 CPU 环境复现。

## 项目特点

- **Double DQN**：在线网络选动作、目标网络评估价值，缓解 Q 值过估计
- **经验回放**：`deque` 固定容量回放池，随机 mini-batch 采样
- **稳定性处理**：目标网络每 500 步硬更新、Huber Loss、梯度裁剪、延迟学习启动
- **探索策略**：指数衰减 ε-greedy（1.0 → 0.02）
- **无探索评估与早停**：定期评估，保存最佳模型，连续达标后提前终止
- **结果可视化**：训练回报、Huber Loss、Q 均值曲线及渲染 GIF

## 目录结构

```text
cartpole_dqn/
├── dqn_core.py          # 超参数、经验回放、Q 网络、动作选择、优化函数、评估函数
├── train_cartpole.py    # 训练主循环、目标网络同步、早停与模型保存
└── plot_and_render.py   # 读取训练历史，绘制曲线并渲染 GIF
```

运行后生成：

```text
policy_net_best.pt       # 评估回报最优的模型权重
policy_net_final.pt      # 最后一次训练的模型权重
train_history.npz        # 回报、Loss、Q 均值、评估记录等训练历史
fig1_return.png
fig2_loss.png
fig3_qvalue.png
cartpole_agent.gif       # 最优策略渲染动图
```

## 环境依赖

```bash
conda create -n cartpole-rl python=3.10 -y
conda activate cartpole-rl
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install "gymnasium[classic-control]" numpy matplotlib pillow
```

## 快速开始

```bash
# 1. 训练
python train_cartpole.py

# 2. 绘制训练曲线并渲染 GIF
python plot_and_render.py
```

## 主要超参数

| 参数                   | 值         | 说明                 |
| ---------------------- | ---------- | -------------------- |
| `BATCH_SIZE`           | 128        | mini-batch 大小      |
| `GAMMA`                | 0.99       | 折扣因子             |
| `LR`                   | 3e-4       | Adam 学习率          |
| `MEMORY_SIZE`          | 50000      | 经验回放容量         |
| `EPS_START / EPS_END`  | 1.0 / 0.02 | ε 探索起止值         |
| `EPS_DECAY`            | 5000       | ε 指数衰减步数       |
| `LEARNING_STARTS`      | 500        | 开始更新前的环境步数 |
| `TARGET_UPDATE_EVERY`  | 500        | 目标网络硬更新间隔   |
| `MAX_GRAD_NORM`        | 1.0        | 梯度裁剪范数上限     |
| `NUM_EPISODES`         | 600        | 最大训练回合数       |
| `EARLY_STOP_THRESHOLD` | 495.0      | 评估回报早停阈值     |
| `EARLY_STOP_PATIENCE`  | 3          | 连续达标评估次数     |
| `MIN_EPISODES`         | 100        | 允许早停的最小回合数 |
