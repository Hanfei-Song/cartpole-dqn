import gymnasium as gym
import torch
print("PyTorch:", torch.__version__)
env = gym.make("CartPole-v1", render_mode="human")
obs, info = env.reset()
for _ in range(100):
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    if terminated or truncated:
        obs, info = env.reset()
env.close()