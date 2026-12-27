import random
import math
from collections import deque, namedtuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.utils as torch_utils

# ==================== 随机种子与超参数 ====================
SEED = 6
BATCH_SIZE = 128
GAMMA = 0.99
EPS_START = 1.0
EPS_END = 0.02
EPS_DECAY = 5000
LR = 3e-4
MEMORY_SIZE = 50000
NUM_EPISODES = 600
LEARNING_STARTS = 500
TRAIN_FREQUENCY = 1
TARGET_UPDATE_EVERY = 500
MAX_GRAD_NORM = 1.0
EVAL_EVERY = 20
EVAL_EPISODES = 3
EARLY_STOP_THRESHOLD = 495.0   # 评估回报达到该值视为已学会
EARLY_STOP_PATIENCE = 3        # 连续多少次评估达标后停止
MIN_EPISODES = 100             # 至少训练多少回合再允许早停

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

# ==================== 经验结构 ====================
Transition = namedtuple(
    "Transition", ("state", "action", "next_state", "reward", "terminated")
)

class ReplayMemory:
    def __init__(self, capacity):
        self.memory = deque(maxlen=capacity)

    def push(self, state, action, next_state, reward, terminated):
        self.memory.append(Transition(state, action, next_state, reward, terminated))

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

# ==================== ε-greedy 动作选择 ====================
def select_action(state, policy_net, n_actions, steps_done):
    eps = EPS_END + (EPS_START - EPS_END) * math.exp(-1.0 * steps_done / EPS_DECAY)
    steps_done += 1
    if random.random() > eps:
        with torch.no_grad():
            action = policy_net(state).argmax().item()
    else:
        action = random.randrange(n_actions)
    return action, steps_done

# ==================== Double DQN 单步优化 ====================
def optimize_model(policy_net, target_net, optimizer, memory, q_history, loss_history):
    if len(memory) < max(BATCH_SIZE, LEARNING_STARTS):
        return None

    batch = memory.sample(BATCH_SIZE)
    states = torch.stack([t.state for t in batch])
    actions = torch.tensor([t.action for t in batch], dtype=torch.long).unsqueeze(1)
    rewards = torch.tensor([t.reward for t in batch], dtype=torch.float32)
    next_states = torch.stack([t.next_state for t in batch])
    terminated = torch.tensor([t.terminated for t in batch], dtype=torch.float32)

    current_q = policy_net(states).gather(1, actions).squeeze(1)

    with torch.no_grad():
        next_actions = policy_net(next_states).argmax(1, keepdim=True)
        next_q = target_net(next_states).gather(1, next_actions).squeeze(1)
        target_q = rewards + GAMMA * next_q * (1.0 - terminated)

    loss = nn.SmoothL1Loss()(current_q, target_q)

    optimizer.zero_grad()
    loss.backward()
    torch_utils.clip_grad_norm_(policy_net.parameters(), MAX_GRAD_NORM)
    optimizer.step()

    q_history.append(current_q.mean().item())
    loss_history.append(loss.item())
    return loss.item()

# ==================== 无探索评估 ====================
def evaluate(env_eval, policy_net, n_episodes=EVAL_EPISODES):
    policy_net.eval()
    scores = []
    for _ in range(n_episodes):
        state_np, _ = env_eval.reset()
        done = False
        total = 0.0
        while not done:
            state_t = torch.tensor(state_np, dtype=torch.float32)
            with torch.no_grad():
                action = policy_net(state_t).argmax().item()
            state_np, reward, terminated, truncated, _ = env_eval.step(action)
            total += reward
            done = terminated or truncated
        scores.append(total)
    policy_net.train()
    return float(np.mean(scores))