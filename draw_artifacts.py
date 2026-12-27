import os
import random
import numpy as np
import gymnasium as gym
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from dqn_core import QNetwork, set_seed

SEED = 8
EVAL_ROUNDS = 20
MODEL_PATH = "policy_net_best.pt" if os.path.exists("policy_net_best.pt") else "policy_net_final.pt"
HISTORY_PATH = "train_history.npz"

# 固定评估种子，保证随机策略和最优策略面对相同的初始状态序列
set_seed(SEED)

policy_net = QNetwork()
policy_net.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
policy_net.eval()

def run_one_episode(env, mode="dqn", record=False, render=False):
    state_np, _ = env.reset()
    done = False
    steps = 0
    total_reward = 0.0
    max_abs_x = 0.0
    max_abs_theta = 0.0
    switches = 0
    prev_action = None
    xs, thetas_deg, actions, frames = [], [], [], []

    while not done:
        state_t = torch.tensor(state_np, dtype=torch.float32)
        if mode == "dqn":
            with torch.no_grad():
                action = policy_net(state_t).argmax().item()
        else:
            action = random.randrange(env.action_space.n)

        if prev_action is not None and action != prev_action:
            switches += 1
        prev_action = action

        x, _, theta, _ = state_np
        max_abs_x = max(max_abs_x, abs(float(x)))
        max_abs_theta = max(max_abs_theta, abs(float(theta)))

        if record:
            xs.append(float(x))
            thetas_deg.append(float(np.degrees(theta)))
            actions.append(int(action))

        next_state_np, reward, terminated, truncated, _ = env.step(action)
        steps += 1
        total_reward += reward

        if render:
            frame = env.render()
            if frame is not None:
                frames.append(frame)

        state_np = next_state_np
        done = terminated or truncated

    return {
        "steps": steps,
        "reward": total_reward,
        "max_abs_x": max_abs_x,
        "max_abs_theta_deg": float(np.degrees(max_abs_theta)),
        "switches": switches,
        "xs": xs,
        "thetas_deg": thetas_deg,
        "actions": actions,
        "frames": frames,
    }

# ==================== 1. 统计评估 ====================
env = gym.make("CartPole-v1")
random_stats = []
dqn_stats = []

for _ in range(EVAL_ROUNDS):
    # 为保证公平，每轮重置前先固定同一 seed 序列；也可分别固定相同 seed 列表
    r = run_one_episode(env, mode="random")
    random_stats.append(r)

set_seed(SEED)
for _ in range(EVAL_ROUNDS):
    d = run_one_episode(env, mode="dqn")
    dqn_stats.append(d)

env.close()

def summarize(stats, name):
    steps = [s["steps"] for s in stats]
    max_theta = [s["max_abs_theta_deg"] for s in stats]
    max_x = [s["max_abs_x"] for s in stats]
    switches = [s["switches"] for s in stats]
    pass_rate = np.mean([1.0 if s >= 495 else 0.0 for s in steps]) * 100
    print(f"\n===== {name} =====")
    print(f"平均存活步数: {np.mean(steps):.2f}")
    print(f"最高 / 最低存活步数: {max(steps)} / {min(steps)}")
    print(f"平均最大摆角（度）: {np.mean(max_theta):.2f}")
    print(f"平均最大小车位移: {np.mean(max_x):.4f}")
    print(f"平均动作切换次数: {np.mean(switches):.2f}")
    print(f"达标率（>=495步）: {pass_rate:.1f}%")
    return np.mean(steps), max(steps), min(steps), np.mean(max_theta), np.mean(max_x), np.mean(switches), pass_rate

summarize(random_stats, "随机策略（基线）")
summarize(dqn_stats, "DQN 最优策略")

if os.path.exists(HISTORY_PATH):
    data = np.load(HISTORY_PATH)
    q_hist = data["q_history"]
    if len(q_hist) > 0:
        print(f"\n训练后期 Q 均值（最后1000步）: {np.mean(q_hist[-1000:]):.2f}")

# ==================== 2. 单回合轨迹与动作图 ====================
env_traj = gym.make("CartPole-v1")
traj = run_one_episode(env_traj, mode="dqn", record=True)
env_traj.close()

t = np.arange(1, len(traj["xs"]) + 1)

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams.update({'font.size': 14})
fig, axes = plt.subplots(3, 1, figsize=(10, 6.5), sharex=True, gridspec_kw={"height_ratios": [2, 2, 1]})

axes[0].plot(t, traj["xs"], linewidth=1.4, label="小车位置 x")
axes[0].axhline(2.4, color="red", linestyle="--", linewidth=1.0, label="安全边界 ±2.4")
axes[0].axhline(-2.4, color="red", linestyle="--", linewidth=1.0)
axes[0].set_ylabel("x")
axes[0].set_title("最优策略单回合状态轨迹与动作序列")
axes[0].legend(loc="upper right")
axes[0].grid(True)

axes[1].plot(t, traj["thetas_deg"], linewidth=1.4, color="darkorange", label="摆杆角度 θ（度）")
axes[1].axhline(12, color="red", linestyle="--", linewidth=1.0, label="安全边界 ±12°")
axes[1].axhline(-12, color="red", linestyle="--", linewidth=1.0)
axes[1].set_ylabel("θ (°)")
axes[1].legend(loc="upper right")
axes[1].grid(True)

axes[2].step(t, traj["actions"], where="post", linewidth=1.2, color="green", label="动作（0左 / 1右）")
axes[2].set_xlabel("Environment Step")
axes[2].set_ylabel("a_t")
axes[2].set_yticks([0, 1])
axes[2].set_ylim(-0.2, 1.2)
axes[2].legend(loc="upper right")
axes[2].grid(True)

plt.tight_layout()
plt.savefig("final_trajectory.png", dpi=200)
plt.close()
print("\n已保存 final_trajectory.png")

# ==================== 3. 典型渲染截图与 GIF ====================
env_render = gym.make("CartPole-v1", render_mode="rgb_array")
render_res = run_one_episode(env_render, mode="dqn", render=True)
env_render.close()

frames = render_res["frames"]
if frames:
    # 选中间时刻一帧作为静态截图
    mid_idx = len(frames) // 2
    Image.fromarray(frames[mid_idx]).save("final_frame.png")
    print("已保存 final_frame.png")

    # 保存完整 GIF 供本地查看/可能附件
    selected = frames[:300]
    imgs = [Image.fromarray(f) for f in selected]
    imgs[0].save(
        "cartpole_best.gif",
        save_all=True,
        append_images=imgs[1:],
        duration=30,
        loop=0,
    )
    print(f"已保存 cartpole_best.gif（帧数 {len(selected)}，本回合步数 {render_res['steps']}）")