import argparse
import sys
import torch

from dqn_agent import Agent
from tetris_env import Tetris

try:
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    pygame = None
    PYGAME_AVAILABLE = False

CELL_SIZE = 30
GRID_COLOR = (40, 40, 40)
BACKGROUND_COLOR = (0, 0, 0)
BLOCK_COLOR = (80, 80, 255)
BOARD_COLOR = (200, 200, 200)


def draw_pygame_board(screen, env):
    screen.fill(BACKGROUND_COLOR)
    for y in range(env.height):
        for x in range(env.width):
            value = env.board[y, x]
            if value != 0:
                color = BOARD_COLOR
            else:
                color = BACKGROUND_COLOR
            rect = pygame.Rect(x * CELL_SIZE, y * CELL_SIZE, CELL_SIZE, CELL_SIZE)
            pygame.draw.rect(screen, color, rect)
            pygame.draw.rect(screen, GRID_COLOR, rect, 1)

    shape = env._current_shape()
    for dy, row in enumerate(shape):
        for dx, cell in enumerate(row):
            if cell:
                px = env.current_x + dx
                py = env.current_y + dy
                if 0 <= px < env.width and 0 <= py < env.height:
                    rect = pygame.Rect(px * CELL_SIZE, py * CELL_SIZE, CELL_SIZE, CELL_SIZE)
                    pygame.draw.rect(screen, BLOCK_COLOR, rect)
                    pygame.draw.rect(screen, GRID_COLOR, rect, 1)

    pygame.display.flip()


def play(model_path=None, render=False, window=False, seed=123):
    env = Tetris(seed=seed)
    agent = Agent(state_dim=env.get_state_size(), action_dim=env.get_action_space(), device=torch.device('cpu'))
    if model_path:
        agent.load(model_path)

    if window and not PYGAME_AVAILABLE:
        print('Pygame is not installed. Falling back to console rendering.')
        window = False

    if window:
        pygame.init()
        screen = pygame.display.set_mode((env.width * CELL_SIZE, env.height * CELL_SIZE))
        pygame.display.set_caption('Tetris AI Agent')
        clock = pygame.time.Clock()

    state = env.reset()
    total_reward = 0.0
    steps = 0
    done = False

    while not done:
        action = agent.select_action(state, epsilon=0.0)
        state, reward, done, _ = env.step(action)
        total_reward += reward
        steps += 1

        if window:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    done = True
                    break
            draw_pygame_board(screen, env)
            clock.tick(8)
        elif render:
            env.render()

    if window:
        pygame.quit()

    print(f"Game finished. Score: {env.score}, Lines: {env.lines_cleared}, Steps: {steps}, Total reward: {total_reward:.2f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run a trained Tetris DQN agent')
    parser.add_argument('--model', type=str, default=None, help='Path to model checkpoint')
    parser.add_argument('--render', action='store_true', help='Render the board to the console')
    parser.add_argument('--window', action='store_true', help='Render the board in a Pygame window')
    parser.add_argument('--seed', type=int, default=123, help='Random seed for evaluation')
    args = parser.parse_args()
    play(model_path=args.model, render=args.render, window=args.window, seed=args.seed)
