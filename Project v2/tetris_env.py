import random
import numpy as np

PIECES = {
    0: [
        np.array([[1, 1, 1, 1]], dtype=np.int8),
        np.array([[1], [1], [1], [1]], dtype=np.int8),
    ],
    1: [
        np.array([[1, 1], [1, 1]], dtype=np.int8),
    ],
    2: [
        np.array([[0, 1, 1], [1, 1, 0]], dtype=np.int8),
        np.array([[1, 0], [1, 1], [0, 1]], dtype=np.int8),
    ],
    3: [
        np.array([[1, 1, 0], [0, 1, 1]], dtype=np.int8),
        np.array([[0, 1], [1, 1], [1, 0]], dtype=np.int8),
    ],
    4: [
        np.array([[1, 0, 0], [1, 1, 1]], dtype=np.int8),
        np.array([[1, 1], [1, 0], [1, 0]], dtype=np.int8),
        np.array([[1, 1, 1], [0, 0, 1]], dtype=np.int8),
        np.array([[0, 1], [0, 1], [1, 1]], dtype=np.int8),
    ],
    5: [
        np.array([[0, 0, 1], [1, 1, 1]], dtype=np.int8),
        np.array([[1, 0], [1, 0], [1, 1]], dtype=np.int8),
        np.array([[1, 1, 1], [1, 0, 0]], dtype=np.int8),
        np.array([[1, 1], [0, 1], [0, 1]], dtype=np.int8),
    ],
    6: [
        np.array([[0, 1, 0], [1, 1, 1]], dtype=np.int8),
        np.array([[1, 0], [1, 1], [1, 0]], dtype=np.int8),
        np.array([[1, 1, 1], [0, 1, 0]], dtype=np.int8),
        np.array([[0, 1], [1, 1], [0, 1]], dtype=np.int8),
    ],
}

ACTION_LOOKUP = {
    0: "left",
    1: "right",
    2: "rotate",
    3: "drop",
}


class Tetris:
    def __init__(self, width=10, height=20, seed=None):
        self.width = width
        self.height = height
        self.board = np.zeros((height, width), dtype=np.int8)
        self.score = 0
        self.lines_cleared = 0
        self.current_piece = None
        self.current_rotation = 0
        self.current_x = 0
        self.current_y = 0
        self.done = False
        self.rng = random.Random(seed)
        self.reset()

    def reset(self):
        self.board.fill(0)
        self.score = 0
        self.lines_cleared = 0
        self.done = False
        self._spawn_piece()
        return self._get_observation()

    def step(self, action):
        if self.done:
            return self._get_observation(), 0.0, True, {}

        reward = 0.0
        if action == 0:
            self._move(-1)
        elif action == 1:
            self._move(1)
        elif action == 2:
            self._rotate()
        elif action == 3:
            self._hard_drop()

        if action != 3:
            if self._valid_position(self.current_x, self.current_y + 1, self.current_rotation):
                self.current_y += 1
            else:
                reward += self._lock_piece()
                self._spawn_piece()

        observation = self._get_observation()
        reward += 0.01
        if self.done:
            reward -= 1.0
        return observation, reward, self.done, {}

    def render(self):
        symbols = {0: ".", 1: "#"}
        board = self.board.copy()
        shape = self._current_shape()
        for dy, row in enumerate(shape):
            for dx, cell in enumerate(row):
                if cell:
                    px, py = self.current_x + dx, self.current_y + dy
                    if 0 <= py < self.height and 0 <= px < self.width:
                        board[py, px] = 2
        print("+" + "-" * self.width + "+")
        for row in board:
            line = "|" + "".join(symbols.get(cell, "X") for cell in row) + "|"
            print(line)
        print("+" + "-" * self.width + "+")
        print(f"Score: {self.score}  Lines: {self.lines_cleared}")

    def _spawn_piece(self):
        self.current_piece = self.rng.randint(0, len(PIECES) - 1)
        self.current_rotation = 0
        self.current_x = self.width // 2 - 2
        self.current_y = 0
        if not self._valid_position(self.current_x, self.current_y, self.current_rotation):
            self.done = True

    def _current_shape(self):
        return PIECES[self.current_piece][self.current_rotation]

    def _valid_position(self, x, y, rotation):
        shape = PIECES[self.current_piece][rotation]
        for dy, row in enumerate(shape):
            for dx, cell in enumerate(row):
                if cell:
                    px = x + dx
                    py = y + dy
                    if px < 0 or px >= self.width or py < 0 or py >= self.height:
                        return False
                    if self.board[py, px]:
                        return False
        return True

    def _move(self, delta_x):
        new_x = self.current_x + delta_x
        if self._valid_position(new_x, self.current_y, self.current_rotation):
            self.current_x = new_x

    def _rotate(self):
        next_rotation = (self.current_rotation + 1) % len(PIECES[self.current_piece])
        if self._valid_position(self.current_x, self.current_y, next_rotation):
            self.current_rotation = next_rotation
        else:
            for shift in (-1, 1, -2, 2):
                if self._valid_position(self.current_x + shift, self.current_y, next_rotation):
                    self.current_x += shift
                    self.current_rotation = next_rotation
                    break

    def _hard_drop(self):
        while self._valid_position(self.current_x, self.current_y + 1, self.current_rotation):
            self.current_y += 1
        self._lock_piece()
        self._spawn_piece()

    def _lock_piece(self):
        shape = self._current_shape()
        for dy, row in enumerate(shape):
            for dx, cell in enumerate(row):
                if cell:
                    px = self.current_x + dx
                    py = self.current_y + dy
                    if 0 <= py < self.height and 0 <= px < self.width:
                        self.board[py, px] = 1
        cleared = self._clear_lines()
        self.lines_cleared += cleared
        self.score += cleared * cleared
        if self.done:
            return -1.0
        return float(cleared * 1.0)

    def _clear_lines(self):
        new_board = self.board[~np.all(self.board == 1, axis=1)]
        cleared = self.height - new_board.shape[0]
        if cleared > 0:
            self.board = np.vstack([np.zeros((cleared, self.width), dtype=np.int8), new_board])
        return cleared

    def _get_observation(self):
        board_flat = self.board.reshape(-1).astype(np.float32)
        piece_one_hot = np.zeros(len(PIECES), dtype=np.float32)
        piece_one_hot[self.current_piece] = 1.0
        return np.concatenate([board_flat, piece_one_hot], axis=0)

    def get_action_space(self):
        return len(ACTION_LOOKUP)

    def get_state_size(self):
        return self.width * self.height + len(PIECES)
