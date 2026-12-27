import random
import math
from collections import deque, namedtuple

import numpy as np
import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ==================== 随机种子 ====================
SEED = 8
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ==================== 初始版超参数 ====================
BATCH_SIZE = 128
GAMMA = 0.99
EPS_START = 1.0
EPS_END = 0.01
EPS_DECAY = 5000
TAU = 0.005                 # 初始版：目标网络软更新
LR = 1e-3                   # 初始版：学习率偏大
MEMORY_SIZE = 10000         # 初始版：回放池偏小
NUM_EPISODES = 500

# ==================== 经验结构 ====================
Transition = namedtuple(
    "Transition", ("state", "action", "next_state", "reward", "done")
)

class ReplayMemory:
    def __init__(self, capacity):
        self.memory = deque(maxlen=capacity)

    def push(self, state, action, next_state, reward, done):
        self.memory.append(Transition(state, action, next_state, reward, done))

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)

# ==================== Q 网络 ====================
class QNetwork(nn.Module):
    def __init__(self, n_obs=4, n_actions=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_obs, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, n_actions),
        )

    def forward(self, x):
        return self.net(x)

# ==================== 环境与网络 ====================
env = gym.make("CartPole-v1")
n_actions = env.action_space.n

policy_net = QNetwork()
target_net = QNetwork()
target_net.load_state_dict(policy_net.state_dict())
target_net.eval()

optimizer = optim.Adam(policy_net.parameters(), lr=LR)
memory = ReplayMemory(MEMORY_SIZE)

# ==================== ε-greedy 动作选择 ====================
steps_done = 0

def select_action(state):
    global steps_done
    eps = EPS_END + (EPS_START - EPS_END) * math.exp(-1.0 * steps_done / EPS_DECAY)
    steps_done += 1
    if random.random() > eps:
        with torch.no_grad():
            return policy_net(state).argmax().item()
    else:
        return random.randrange(n_actions)

# ==================== 标准 DQN 单步优化 ====================
q_history = []

def optimize_model():
    if len(memory) < BATCH_SIZE:
        return

    batch = memory.sample(BATCH_SIZE)

    states = torch.stack([t.state for t in batch])
    actions = torch.tensor([t.action for t in batch], dtype=torch.long).unsqueeze(1)
    rewards = torch.tensor([t.reward for t in batch], dtype=torch.float32)
    next_states = torch.stack([t.next_state for t in batch])
    dones = torch.tensor([t.done for t in batch], dtype=torch.float32)

    current_q = policy_net(states).gather(1, actions).squeeze(1)

    with torch.no_grad():
        # 初始版：标准 DQN 的 max 目标
        next_q = target_net(next_states).max(1)[0]
        target_q = rewards + GAMMA * next_q * (1.0 - dones)

    loss = nn.SmoothL1Loss()(current_q, target_q)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # 初始版：目标网络软更新
    for target_param, param in zip(target_net.parameters(), policy_net.parameters()):
        target_param.data.copy_(TAU * param.data + (1.0 - TAU) * target_param.data)

    q_history.append(current_q.mean().item())

# ==================== 训练主循环 ====================
episode_returns = []

for episode in range(NUM_EPISODES):
    state_np, _ = env.reset()
    state = torch.tensor(state_np, dtype=torch.float32)
    total_reward = 0.0
    done = False

    while not done:
        action = select_action(state)

        next_state_np, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        next_state = torch.tensor(next_state_np, dtype=torch.float32)
        memory.push(state, action, next_state, reward, done)

        state = next_state
        total_reward += reward

        optimize_model()

    episode_returns.append(total_reward)

    if (episode + 1) % 20 == 0:
        avg = sum(episode_returns[-20:]) / 20
        q_mean = np.mean(q_history[-1000:]) if q_history else 0.0
        print(
            f"Episode {episode + 1:3d} | "
            f"近20回合平均回报: {avg:6.1f} | "
            f"Q均值: {q_mean:6.2f}"
        )

env.close()

# ==================== 曲线图：仅回报与 Q 值 ====================
plt.rcParams["font.sans-serif"] = [
    "SimHei",
    "Microsoft YaHei",
    "Arial Unicode MS",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 11

window = 20
smoothed = [
    sum(episode_returns[max(0, i - window + 1):i + 1]) / min(i + 1, window)
    for i in range(len(episode_returns))
]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 子图 1：回报率
axes[0].plot(episode_returns, alpha=0.35, label="每回合回报")
axes[0].plot(smoothed, linewidth=2, label=f"{window}回合滑动平均")
axes[0].set_xlabel("Episode")
axes[0].set_ylabel("Return")
axes[0].set_title("训练回报曲线")
axes[0].legend()
axes[0].grid(True)

# 子图 2：Q 值均值
if q_history:
    q_arr = np.array(q_history)
    q_win = min(500, len(q_arr))
    axes[1].plot(q_arr, alpha=0.25, label="Q 均值")
    if len(q_arr) >= q_win and q_win > 0:
        q_smooth = np.convolve(q_arr, np.ones(q_win) / q_win, mode="valid")
        axes[1].plot(
            np.arange(q_win - 1, len(q_arr)),
            q_smooth,
            linewidth=2,
            label=f"{q_win}步滑动平均",
        )
axes[1].set_xlabel("Update Step")
axes[1].set_ylabel("Mean Q")
axes[1].set_title("Q 值均值变化")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig("initial_training_curve.png", dpi=200)
plt.close()
print("已保存 initial_training_curve.png")