import numpy as np
import gymnasium as gym
import torch
import torch.optim as optim

from dqn_core import (
    SEED, LR, MEMORY_SIZE, NUM_EPISODES, LEARNING_STARTS,
    TRAIN_FREQUENCY, TARGET_UPDATE_EVERY, EVAL_EVERY, EVAL_EPISODES,
    EPS_START, EPS_END, EPS_DECAY,EARLY_STOP_THRESHOLD,EARLY_STOP_PATIENCE,
    MIN_EPISODES,
    set_seed, ReplayMemory, QNetwork,
    select_action, optimize_model, evaluate
)

set_seed(SEED)

env = gym.make("CartPole-v1")
env_eval = gym.make("CartPole-v1")
n_actions = env.action_space.n

policy_net = QNetwork()
target_net = QNetwork()
target_net.load_state_dict(policy_net.state_dict())
target_net.eval()

optimizer = optim.Adam(policy_net.parameters(), lr=LR, eps=1e-4)
memory = ReplayMemory(MEMORY_SIZE)

episode_returns = []
eval_episodes = []
eval_scores = []
q_history = []
loss_history = []
global_step = 0
steps_done = 0
best_eval_score = -1.0
best_episode = 0
patience_counter = 0
stopped_episode = NUM_EPISODES

for episode in range(NUM_EPISODES):
    state_np, _ = env.reset()
    state = torch.tensor(state_np, dtype=torch.float32)
    total_reward = 0.0
    episode_done = False

    while not episode_done:
        action, steps_done = select_action(state, policy_net, n_actions, steps_done)

        next_state_np, reward, terminated, truncated, _ = env.step(action)
        episode_done = terminated or truncated
        global_step += 1

        next_state = torch.tensor(next_state_np, dtype=torch.float32)
        memory.push(state, action, next_state, reward, terminated)

        if global_step >= LEARNING_STARTS and global_step % TRAIN_FREQUENCY == 0:
            optimize_model(policy_net, target_net, optimizer, memory, q_history, loss_history)

        if global_step >= LEARNING_STARTS and global_step % TARGET_UPDATE_EVERY == 0:
            target_net.load_state_dict(policy_net.state_dict())

        state = next_state
        total_reward += reward

    episode_returns.append(total_reward)

    if (episode + 1) % EVAL_EVERY == 0:
        avg = sum(episode_returns[-EVAL_EVERY:]) / EVAL_EVERY
        eval_score = evaluate(env_eval, policy_net, EVAL_EPISODES)
        eval_episodes.append(episode + 1)
        eval_scores.append(eval_score)

        # 保存最佳模型
        if eval_score > best_eval_score:
            best_eval_score = eval_score
            best_episode = episode + 1
            torch.save(policy_net.state_dict(), "policy_net_best.pt")

        # 早停计数
        if (episode + 1) >= MIN_EPISODES and eval_score >= EARLY_STOP_THRESHOLD:
            patience_counter += 1
        else:
            patience_counter = 0

        q_mean = np.mean(q_history[-1000:]) if q_history else 0.0
        print(
            f"Episode {episode + 1:3d} | Step {global_step:6d} | "
            f"近{EVAL_EVERY}回合均值: {avg:6.1f} | "
            f"Eval: {eval_score:6.1f} | BestEval: {best_eval_score:6.1f} | "
            f"Q均值: {q_mean:6.2f}"
        )

    if patience_counter >= EARLY_STOP_PATIENCE:
        stopped_episode = episode + 1
        print(f"早停触发：连续 {EARLY_STOP_PATIENCE} 次评估 ≥ {EARLY_STOP_THRESHOLD}，停止于 Episode {stopped_episode}")
        break

env.close()
env_eval.close()

torch.save(policy_net.state_dict(), "policy_net_final.pt")
np.savez(
    "train_history.npz",
    episode_returns=np.array(episode_returns),
    loss_history=np.array(loss_history),
    q_history=np.array(q_history),
    eval_episodes=np.array(eval_episodes),
    eval_scores=np.array(eval_scores),
    global_step=global_step,
    best_eval_score=best_eval_score,
    best_episode=best_episode,
    stopped_episode=stopped_episode,
)
print("训练完成，已保存 policy_net_final.pt 与 train_history.npz")