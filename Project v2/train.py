import argparse
import os
import time

import numpy as np
import torch

from dqn_agent import Agent, compute_epsilon
from tetris_env import Tetris


def train(num_episodes, save_path, seed=42):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = Tetris(seed=seed)
    agent = Agent(state_dim=env.get_state_size(), action_dim=env.get_action_space(), device=device)

    best_score = 0
    episode_results = []

    for episode in range(1, num_episodes + 1):
        state = env.reset()
        total_reward = 0.0
        steps = 0
        done = False
        epsilon = compute_epsilon(episode)

        while not done:
            action = agent.select_action(state, epsilon)
            next_state, reward, done, _ = env.step(action)
            agent.push_transition(state, action, reward, next_state, done)
            loss = agent.update()
            state = next_state
            total_reward += reward
            steps += 1

        episode_results.append((total_reward, env.score, env.lines_cleared, steps))
        best_score = max(best_score, env.score)

        if episode % 10 == 0:
            average_score = np.mean([result[1] for result in episode_results[-10:]])
            print(
                f"Episode {episode:4d} | Avg Score (last 10): {average_score:.2f} | Best Score: {best_score} | "
                f"Total Reward: {total_reward:.2f} | Steps: {steps} | Epsilon: {epsilon:.4f}"
            )

        if episode % 100 == 0:
            os.makedirs(save_path, exist_ok=True)
            agent.save(os.path.join(save_path, f"tetris_dqn_{episode}.pth"))

    agent.save(os.path.join(save_path, "tetris_dqn_final.pth"))
    print(f"Training finished. Model saved to {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Train a Tetris DQN agent")
    parser.add_argument("--episodes", type=int, default=500, help="Number of training episodes")
    parser.add_argument("--save-dir", type=str, default="models", help="Directory to save models")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for training")
    args = parser.parse_args()
    train(num_episodes=args.episodes, save_path=args.save_dir, seed=args.seed)


if __name__ == "__main__":
    main()
