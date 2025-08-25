import gym
from procgen import ProcgenEnv
from PIL import Image
import numpy as np
from agent.second_agent import Agent
import os
import procgen
import torch
import csv

# Create the Procgen environment
env = gym.make("procgen:procgen-maze-v0", render_mode="rgb_array")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Extract observation and action space information
obs_shape = env.observation_space.shape
obs_low = env.observation_space.low.min()
obs_high = env.observation_space.high.max()
action_dim = env.action_space.n

n_episodes = 10000

agent = Agent(obs_low, obs_high, obs_shape, action_dim, device)

def write_results(rewards, losses, episode):
    mean_loss = sum(losses) / len(losses)
    mean_reward = sum(rewards) / len(rewards)

    csv_file = 'data/results/training_log.csv'

    # Check if file exists
    file_exists = os.path.isfile(csv_file)

    with open(csv_file, 'a', newline='') as f:
        writer = csv.writer(f)
        # Write header only if file did not exist before
        if not file_exists:
            writer.writerow(['Episode', 'MeanLoss', 'MeanReward'])
        writer.writerow([episode, mean_loss, mean_reward])

for n in range(n_episodes):
    obs = env.reset()
    
    # Create agent

    done = False
    rewards = []
    losses = []
    frames = []

    while not done:
        logits, action = agent.act(obs)

        obs, reward, done, info = env.step(action)
        if n % 10 == 0:
            frame = env.render(mode='rgb_array')
            frames.append(Image.fromarray(frame))
        reward_tensor = torch.tensor(reward, dtype=torch.float32).to(device)

        loss = agent.train(logits, action, reward_tensor, done)
        rewards.append(reward)
        losses.append(loss)
    
    write_results(rewards, losses, n)

    if n % 10 == 0:
        frames[0].save(
            f'data/gifs/episode_{n}.gif',
            save_all=True,
            append_images=frames[1:],
            duration=50,
            loop=0
        )

    print(f"Episode {n+1}: Total Loss = {sum(rewards):.2f}")
    env.close()