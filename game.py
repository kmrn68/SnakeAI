"""Snake game environment and renderer.

This module has two independent parts:

* ``SnakeGame``: pure game logic. It never imports Pygame, so it can run
  thousands of episodes headless during training.
* ``Renderer``: draws a ``SnakeGame`` with Pygame. Pygame is imported only
  when a renderer is created.
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import Any

Point = tuple[int, int]  # (column, row); (0, 0) is the top-left cell


class Direction(IntEnum):
    """Absolute directions in clockwise order, so turning is modular math."""

    UP = 0
    RIGHT = 1
    DOWN = 2
    LEFT = 3


class Action(IntEnum):
    """Actions relative to the snake's current direction."""

    STRAIGHT = 0
    TURN_RIGHT = 1
    TURN_LEFT = 2


class EndReason(Enum):
    WALL = "Hit the wall"
    SELF = "Bit yourself"
    STARVED = "Ran out of moves"
    WON = "Board cleared!"


DELTAS: tuple[Point, ...] = ((0, -1), (1, 0), (0, 1), (-1, 0))
TURNS: tuple[int, ...] = (0, 1, -1)  # indexed by Action


@dataclass(frozen=True, slots=True)
class StepResult:
    """Outcome of a single game tick."""

    ate_food: bool
    done: bool
    reason: EndReason | None = None


class SnakeGame:
    """Grid-based Snake logic with no rendering dependencies."""

    def __init__(
        self,
        width: int = 20,
        height: int = 20,
        seed: int | None = None,
        max_idle_steps: int | None = None,
    ) -> None:
        """Create a game.

        Args:
            width: Number of columns (minimum 5).
            height: Number of rows (minimum 5).
            seed: Seed for food placement, for reproducible games.
            max_idle_steps: End the game after this many moves without food.
                ``None`` disables the limit (human play). Training will use
                it to stop agents that circle forever.
        """
        if width < 5 or height < 5:
            raise ValueError("The grid must be at least 5x5.")
        if max_idle_steps is not None and max_idle_steps < 1:
            raise ValueError("max_idle_steps must be positive or None.")

        self.width = width
        self.height = height
        self.max_idle_steps = max_idle_steps
        self.rng = random.Random(seed)
        self.reset()

    def reset(self) -> None:
        """Start a new game with a 3-cell snake in the middle, facing right."""
        x, y = self.width // 2, self.height // 2
        self.direction = Direction.RIGHT
        self.snake: deque[Point] = deque([(x, y), (x - 1, y), (x - 2, y)])
        # Mirrors the deque to give O(1) collision checks.
        self.occupied: set[Point] = set(self.snake)
        self.score = 0
        self.steps = 0
        self.idle_steps = 0
        self.done = False
        self.reason: EndReason | None = None
        self.food: Point | None = self._spawn_food()

    @property
    def head(self) -> Point:
        return self.snake[0]

    def _spawn_food(self) -> Point | None:
        """Return a random free cell, or None if the board is full."""
        cells = self.width * self.height
        if len(self.occupied) >= cells:
            return None
        # Rejection sampling is fastest while the board is mostly empty.
        if len(self.occupied) < cells // 2:
            while True:
                p = (self.rng.randrange(self.width), self.rng.randrange(self.height))
                if p not in self.occupied:
                    return p
        free = [
            (x, y)
            for y in range(self.height)
            for x in range(self.width)
            if (x, y) not in self.occupied
        ]
        return self.rng.choice(free)

    def next_position(self, direction: Direction) -> Point:
        """Return the cell the head would enter when moving in ``direction``."""
        dx, dy = DELTAS[direction]
        x, y = self.head
        return x + dx, y + dy

    def collision_at(self, point: Point) -> EndReason | None:
        """Return why moving the head to ``point`` would be fatal, or None."""
        x, y = point
        if not (0 <= x < self.width and 0 <= y < self.height):
            return EndReason.WALL
        if point in self.occupied:
            # The tail moves out of the way on this tick unless we are eating.
            if point == self.snake[-1] and point != self.food:
                return None
            return EndReason.SELF
        return None

    def action_for(self, desired: Direction) -> Action | None:
        """Convert an absolute direction to a relative action.

        Returns None for a 180-degree reversal, which is not a legal move.
        """
        diff = (desired - self.direction) % 4
        return {0: Action.STRAIGHT, 1: Action.TURN_RIGHT, 3: Action.TURN_LEFT}.get(diff)

    def step(self, action: Action = Action.STRAIGHT) -> StepResult:
        """Advance the game by one tick using a relative action."""
        if self.done:
            raise RuntimeError("The game is over. Call reset() first.")

        if type(action) is not Action:
            action = Action(action)  # Reject invalid values (e.g. -1) before moving.
        self.direction = Direction((self.direction + TURNS[action]) % 4)
        new_head = self.next_position(self.direction)
        self.steps += 1

        collision = self.collision_at(new_head)
        if collision is not None:
            return self._finish(collision, ate_food=False)

        ate = new_head == self.food
        if not ate:
            self.occupied.remove(self.snake.pop())
        self.snake.appendleft(new_head)
        self.occupied.add(new_head)

        if ate:
            self.score += 1
            self.idle_steps = 0
            self.food = self._spawn_food()
            if self.food is None:
                return self._finish(EndReason.WON, ate_food=True)
        else:
            self.idle_steps += 1
            if self.max_idle_steps is not None and self.idle_steps >= self.max_idle_steps:
                return self._finish(EndReason.STARVED, ate_food=False)

        return StepResult(ate_food=ate, done=False)

    def _finish(self, reason: EndReason, ate_food: bool) -> StepResult:
        self.done = True
        self.reason = reason
        return StepResult(ate_food=ate_food, done=True, reason=reason)


class Renderer:
    """Retro-arcade Pygame renderer for a ``SnakeGame``."""

    BG = (8, 10, 18)
    BOARD = (13, 17, 30)
    GRID = (22, 29, 48)
    BORDER = (0, 229, 255)
    HEAD = (190, 255, 90)
    BODY_START = (57, 255, 120)
    BODY_END = (0, 140, 110)
    FOOD = (255, 45, 120)
    TEXT = (230, 240, 255)
    MUTED = (110, 130, 165)
    ACCENT = (255, 210, 60)

    HUD_HEIGHT = 64
    FOOTER_HEIGHT = 52
    MARGIN = 16

    def __init__(self, game: SnakeGame, cell_size: int = 28) -> None:
        import pygame  # Lazy import: headless training never loads Pygame.

        self.pg: Any = pygame
        self.game = game
        self.cell = cell_size
        self.board_w = game.width * cell_size
        self.board_h = game.height * cell_size
        self.origin = (self.MARGIN, self.HUD_HEIGHT)

        pygame.display.init()
        pygame.font.init()
        pygame.display.set_caption("Snake AI")
        size = (
            max(self.board_w + 2 * self.MARGIN, 560),
            self.board_h + self.HUD_HEIGHT + self.FOOTER_HEIGHT,
        )
        self.screen = pygame.display.set_mode(size)
        self.origin = ((size[0] - self.board_w) // 2, self.HUD_HEIGHT)

        mono = "consolas,dejavusansmono,couriernew"
        self.font_big = pygame.font.SysFont(mono, 46, bold=True)
        self.font = pygame.font.SysFont(mono, 22, bold=True)
        self.font_small = pygame.font.SysFont(mono, 14)
        self.background = self._build_background()

    def _build_background(self) -> Any:
        """Pre-render everything that never changes (board, grid, border)."""
        pg = self.pg
        surface = pg.Surface(self.screen.get_size())
        surface.fill(self.BG)
        ox, oy = self.origin
        board = pg.Rect(ox, oy, self.board_w, self.board_h)
        surface.fill(self.BOARD, board)
        for x in range(1, self.game.width):
            px = ox + x * self.cell
            pg.draw.line(surface, self.GRID, (px, oy), (px, oy + self.board_h - 1))
        for y in range(1, self.game.height):
            py = oy + y * self.cell
            pg.draw.line(surface, self.GRID, (ox, py), (ox + self.board_w - 1, py))
        pg.draw.rect(surface, self.BORDER, board.inflate(6, 6), width=2, border_radius=6)
        return surface

    def _cell_rect(self, point: Point) -> Any:
        ox, oy = self.origin
        x, y = point
        return self.pg.Rect(ox + x * self.cell, oy + y * self.cell, self.cell, self.cell)

    def draw(
        self,
        best: int,
        speed: int,
        paused: bool,
        footer: str,
        game_over_prompt: str | None = "Press R to play again",
    ) -> None:
        """Draw one full frame and flip the display."""
        self.screen.blit(self.background, (0, 0))
        if self.game.food is not None:
            self._draw_food(self.game.food)
        self._draw_snake()
        self._draw_hud(best, speed, footer)

        if self.game.done and game_over_prompt is not None:
            reason = self.game.reason
            won = reason is EndReason.WON
            self._draw_overlay(
                "YOU WIN" if won else "GAME OVER",
                f"{reason.value if reason else ''}   Score: {self.game.score}",
                game_over_prompt,
            )
        elif paused:
            self._draw_overlay("PAUSED", "", "Press P or an arrow key")
        self.pg.display.flip()

    def _draw_food(self, point: Point) -> None:
        pg = self.pg
        rect = self._cell_rect(point)
        t = pg.time.get_ticks() / 1000
        pulse = 0.5 + 0.5 * abs((t % 1.2) / 0.6 - 1)
        radius = self.cell
        glow = pg.Surface((radius * 2, radius * 2), pg.SRCALPHA)
        for i in range(4, 0, -1):
            alpha = int(26 * pulse * (5 - i))
            r = int(self.cell * (0.38 + 0.13 * i))
            pg.draw.circle(glow, (*self.FOOD, alpha), (radius, radius), r)
        self.screen.blit(glow, glow.get_rect(center=rect.center))
        pg.draw.circle(self.screen, self.FOOD, rect.center, int(self.cell * 0.36))
        shine = (rect.centerx - self.cell // 8, rect.centery - self.cell // 8)
        pg.draw.circle(self.screen, (255, 200, 225), shine, max(2, self.cell // 10))

    def _draw_snake(self) -> None:
        pg = self.pg
        length = len(self.game.snake)
        for i in range(length - 1, 0, -1):
            t = i / max(1, length - 1)
            color = tuple(
                int(a + (b - a) * t) for a, b in zip(self.BODY_START, self.BODY_END)
            )
            rect = self._cell_rect(self.game.snake[i]).inflate(-3, -3)
            pg.draw.rect(self.screen, color, rect, border_radius=self.cell // 4)

        head = self._cell_rect(self.game.head)
        pg.draw.rect(self.screen, self.HEAD, head.inflate(-1, -1), border_radius=self.cell // 3)
        dx, dy = DELTAS[self.game.direction]
        off = self.cell // 5
        for side in (-1, 1):
            eye = (
                head.centerx + dx * off - dy * off * side,
                head.centery + dy * off + dx * off * side,
            )
            pg.draw.circle(self.screen, self.BG, eye, max(2, self.cell // 9))

    def _draw_hud(self, best: int, speed: int, footer: str) -> None:
        width = self.screen.get_width()
        score = self.font.render(f"SCORE {self.game.score:03d}", True, self.TEXT)
        top = self.font.render(f"BEST {best:03d}", True, self.ACCENT)
        spd = self.font.render(f"SPEED {speed:>4}", True, self.BORDER)
        y = (self.HUD_HEIGHT - score.get_height()) // 2
        self.screen.blit(score, (self.MARGIN, y))
        self.screen.blit(top, top.get_rect(centerx=width // 2, y=y))
        self.screen.blit(spd, spd.get_rect(right=width - self.MARGIN, y=y))
        lines = footer.split("\n")
        middle = self.screen.get_height() - self.FOOTER_HEIGHT // 2 + 3
        for i, line in enumerate(lines):
            hint = self.font_small.render(line, True, self.MUTED)
            y = middle + (i - (len(lines) - 1) / 2) * 18
            self.screen.blit(hint, hint.get_rect(center=(width // 2, int(y))))

    def _draw_overlay(self, title: str, subtitle: str, prompt: str) -> None:
        pg = self.pg
        ox, oy = self.origin
        shade = pg.Surface((self.board_w, self.board_h), pg.SRCALPHA)
        shade.fill((*self.BG, 190))
        self.screen.blit(shade, (ox, oy))
        cx, cy = ox + self.board_w // 2, oy + self.board_h // 2
        lines = [
            (self.font_big, title, self.FOOD, -55),
            (self.font, subtitle, self.TEXT, 5),
            (self.font_small, prompt, self.MUTED, 50),
        ]
        for font, text, color, dy in lines:
            if text:
                image = font.render(text, True, color)
                self.screen.blit(image, image.get_rect(center=(cx, cy + dy)))

    def close(self) -> None:
        self.pg.quit()
