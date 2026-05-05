# Tetris AI Agent

A deep reinforcement learning project to train an AI agent that can play Tetris using a Deep Q-Network (DQN).

## Project Overview

- Environment: custom Tetris game state and rules in `tetris_env.py`
- Agent: DQN implementation in `dqn_agent.py`
- Training: episode-based training loop in `train.py`

## Requirements

- Python 3.9+
- PyTorch
- NumPy
- Pygame (optional for rendering)

Install dependencies:

```bash
pip install -r requirements.txt
```

## Training

Train the agent with:

```bash
python train.py --episodes 500 --save-dir models
```

The model checkpoints are saved into the `models` directory.

Run a trained model in evaluation mode:

```bash
python play.py --model models/tetris_dqn_final.pth --render
```

Run with a graphical Pygame window (requires pygame installed):

```bash
python play.py --model models/tetris_dqn_final.pth --window
```

> If you are using Windows and Python 3.14, pygame may not install cleanly. Use Python 3.11 or 3.12 for the best pygame support.

## Project Goals

- Learn a policy from raw Tetris board states
- Maximize score and survival time
- Demonstrate reinforcement learning for game-playing AI

## File Summary

- `tetris_env.py`: Tetris environment and observation space
- `dqn_agent.py`: DQN architecture and replay buffer
- `train.py`: training script with epsilon-greedy exploration
- `requirements.txt`: project dependencies
