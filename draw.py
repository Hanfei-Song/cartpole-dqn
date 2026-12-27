import math
import os
import numpy as np
import gymnasium as gym
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from dqn_core import QNetwork

# ==================== 读取训练历史与模型 ====================
data = np.load("train_history.npz")
episode_returns = data["episode_returns"]
loss_history = data["loss_history"]
q_history = data["q_history"]
eval_episodes = data["eval_episodes"]
eval_scores = data["eval_scores"]
global_step = int(data["global_step"])

policy_net = QNetwork()
if os.path.exists("policy_net_best.pt"):
    policy_net.load_state_dict(torch.load("policy_net_best.pt", weights_only=True))
else:
    policy_net.load_state_dict(torch.load("policy_net_final.pt", weights_only=True))
policy_net.eval()

# ==================== 绘图通用设置 ====================
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 12

window = 20

# 1. 回报图（训练 + 滑动平均 + 无探索评估）
smoothed = [
    sum(episode_returns[max(0, i - window + 1):i + 1]) / min(i + 1, window)
    for i in range(len(episode_returns))
]

fig1, ax1 = plt.subplots(figsize=(9, 4.5))
ax1.plot(episode_returns, alpha=0.35, label="每回合回报")
ax1.plot(smoothed, linewidth=2, label=f"{window}回合滑动平均")
if len(eval_episodes) > 0:
    ax1.plot(eval_episodes, eval_scores, "o-", linewidth=1.5, markersize=5, label="无探索评估")
ax1.set_xlabel("Episode")
ax1.set_ylabel("Return")
ax1.set_title("训练与评估回报曲线")
ax1.legend()
ax1.grid(True)
plt.tight_layout()
plt.savefig("fig1_return.png", dpi=200)
plt.close(fig1)
print("已保存 fig1_return.png")

# 2. Loss 图
loss_arr = np.array(loss_history)
loss_win = min(1000, len(loss_arr))
loss_smooth = (
    np.convolve(loss_arr, np.ones(loss_win) / loss_win, mode="valid")
    if len(loss_arr) >= loss_win and loss_win > 0
    else loss_arr
)

fig2, ax2 = plt.subplots(figsize=(9, 4.5))
ax2.plot(loss_arr, alpha=0.25, label="原始 Huber Loss")
ax2.plot(loss_smooth, linewidth=2, label=f"{loss_win}步滑动平均")
ax2.set_xlabel("Update Step")
ax2.set_ylabel("Huber Loss")
ax2.set_title("Huber Loss 变化曲线")
ax2.legend()
ax2.grid(True)
plt.tight_layout()
plt.savefig("fig2_loss.png", dpi=200)
plt.close(fig2)
print("已保存 fig2_loss.png")

# 3. Q 值均值图
if len(q_history) > 0:
    q_arr = np.array(q_history)
    q_win = min(500, len(q_arr))
    q_smooth = np.convolve(q_arr, np.ones(q_win) / q_win, mode="valid")

    fig3, ax3 = plt.subplots(figsize=(9, 4.5))
    ax3.plot(q_arr, alpha=0.25, label="Q 均值")
    ax3.plot(q_smooth, linewidth=2, label=f"{q_win}步滑动平均")
    ax3.axhline(1 / (1 - 0.99), color="red", linestyle="--", linewidth=1.2, label=r"理论上限 $1/(1-\gamma)\approx 100$")
    ax3.set_xlabel("Update Step")
    ax3.set_ylabel("Mean Q")
    ax3.set_title("Q 值均值变化曲线")
    ax3.legend()
    ax3.grid(True)
    plt.tight_layout()
    plt.savefig("fig3_qvalue.png", dpi=200)
    plt.close(fig3)
    print("已保存 fig3_qvalue.png")

# ==================== 渲染并保存 GIF ====================
env_gif = gym.make("CartPole-v1", render_mode="rgb_array")
state_np, _ = env_gif.reset()
frames = []
total_gif_reward = 0.0

for _ in range(500):
    state_t = torch.tensor(state_np, dtype=torch.float32)
    with torch.no_grad():
        action = policy_net(state_t).argmax().item()
    state_np, reward, terminated, truncated, _ = env_gif.step(action)
    total_gif_reward += reward
    frame = env_gif.render()
    if frame is not None:
        frames.append(frame)
    if terminated or truncated:
        break
env_gif.close()

if frames:
    selected = frames[:300]
    imgs = [Image.fromarray(f) for f in selected]
    imgs[0].save(
        "cartpole_agent_new.gif",
        save_all=True,
        append_images=imgs[1:],
        duration=30,
        loop=0,
    )
    print(f"已保存 cartpole_agent_new.gif | 最终贪心回合步数: {int(total_gif_reward)}")