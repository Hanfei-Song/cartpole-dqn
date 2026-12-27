import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEEDS = [0, 2, 6, 9]
WINDOW = 20

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

all_returns = []
all_eval_episodes = []
all_eval_scores = []
stats_rows = []

for s in SEEDS:
    path = f"train_history_seed{s}.npz"
    data = np.load(path)

    ep_ret = data["episode_returns"]
    eval_ep = data["eval_episodes"]
    eval_sc = data["eval_scores"]

    all_returns.append(ep_ret)
    all_eval_episodes.append(eval_ep)
    all_eval_scores.append(eval_sc)

    total_episodes = len(ep_ret)
    best_eval = float(np.max(eval_sc)) if len(eval_sc) > 0 else 0.0
    final_eval_mean = float(np.mean(eval_sc[-3:])) if len(eval_sc) > 0 else 0.0

    # 首次无探索评估达到 495 的回合
    reach_ep = "未达到"
    for ep, sc in zip(eval_ep, eval_sc):
        if sc >= 495.0:
            reach_ep = int(ep)
            break

    stats_rows.append((s, total_episodes, best_eval, final_eval_mean, reach_ep))

# 统一截断到最短回合数，便于计算均值与标准差
min_len = min(len(x) for x in all_returns)
returns_mat = np.array([x[:min_len] for x in all_returns])

# 20 回合滑动平均
smoothed = np.array([
    np.convolve(r, np.ones(WINDOW) / WINDOW, mode="valid")
    for r in returns_mat
])
x_ep = np.arange(WINDOW, min_len + 1)
mean_ret = smoothed.mean(axis=0)
std_ret = smoothed.std(axis=0, ddof=1)

# 评估曲线按评估点数统一截断
min_eval_len = min(len(x) for x in all_eval_scores)
eval_ep = all_eval_episodes[0][:min_eval_len]
eval_mat = np.array([x[:min_eval_len] for x in all_eval_scores])
mean_eval = eval_mat.mean(axis=0)
std_eval = eval_mat.std(axis=0, ddof=1)

fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))

# 左图：训练回报滑动平均
for i, s in enumerate(SEEDS):
    axes[0].plot(x_ep, smoothed[i], alpha=0.28, linewidth=1.1, label=f"seed={s}" if i == 0 else None)
axes[0].plot(x_ep, mean_ret, linewidth=2.2, label=f"{len(SEEDS)}种子均值")
axes[0].fill_between(x_ep, mean_ret - std_ret, mean_ret + std_ret, alpha=0.25, label="±1 标准差")
axes[0].set_xlabel("Episode")
axes[0].set_ylabel(f"{WINDOW}回合滑动平均回报")
axes[0].set_title("多随机种子训练回报对比")
axes[0].legend()
axes[0].grid(True)

# 右图：无探索评估回报
for i, s in enumerate(SEEDS):
    axes[1].plot(eval_ep, eval_mat[i], alpha=0.4, marker="o", markersize=3, linewidth=1.1)
axes[1].plot(eval_ep, mean_eval, linewidth=2.2, marker="o", markersize=4, label="均值")
axes[1].fill_between(eval_ep, mean_eval - std_eval, mean_eval + std_eval, alpha=0.25, label="±1 标准差")
axes[1].set_xlabel("Episode")
axes[1].set_ylabel("无探索评估回报")
axes[1].set_title("多随机种子无探索评估对比")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig("seed_comparison.png", dpi=200)
plt.close()
print("已保存 seed_comparison.png")

# ==================== 终端打印统计表 ====================
print("\n种子 | 总训练回合 | 最佳评估回报 | 最终3次评估均值 | 首次达到495回合")
for s, n_ep, best_e, final_e, reach in stats_rows:
    print(f"{s:>3} | {n_ep:>8} | {best_e:>10.2f} | {final_e:>13.2f} | {reach}")

best_arr = np.array([r[2] for r in stats_rows], dtype=float)
final_arr = np.array([r[3] for r in stats_rows], dtype=float)
print(f"\n最佳评估均值±标准差: {best_arr.mean():.2f} ± {best_arr.std(ddof=1):.2f}")
print(f"最终评估均值±标准差: {final_arr.mean():.2f} ± {final_arr.std(ddof=1):.2f}")