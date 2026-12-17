"""Snake AI: the main application.

Run `python main.py` and pick a mode from the menu.
"""

from __future__ import annotations

import os
import sys
import webbrowser
from collections import deque
from collections.abc import Sequence
from pathlib import Path

try:
    import pygame
except ImportError:
    sys.exit("Pygame is not installed. Run: python -m pip install -r requirements.txt")

import pandas as pd

from agent import N_ACTIONS, N_STATES, Agent
from evaluate import RESULTS_DIR, RandomAgent, evaluate_agent, plot_history
from game import Action, Direction, Renderer, SnakeGame
from model import Checkpoint, ModelError, load_checkpoint
from train import DEFAULT_HISTORY_PATH, DEFAULT_MODEL_PATH, MAX_IDLE_STEPS, run_training

RENDER_FPS = 60
MIN_SPEED, MAX_SPEED = 3, 40  # human mode, moves per second
AI_SPEEDS = (5, 10, 15, 30, 60, 120, 250, 500, 1000, 2000)  # AI modes, moves per second
GAME_OVER_PAUSE = 1.2  # seconds to show a finished game when watching slowly
TRAIN_EPISODES = 1500
EVAL_EPISODES = 300

LEVELS = [("Beginner", 5), ("Intermediate", 8), ("Professional", 12)]

KEY_TO_DIRECTION = {
    pygame.K_UP: Direction.UP,
    pygame.K_RIGHT: Direction.RIGHT,
    pygame.K_DOWN: Direction.DOWN,
    pygame.K_LEFT: Direction.LEFT,
}
SPEED_UP_KEYS = {pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS}
SPEED_DOWN_KEYS = {pygame.K_MINUS, pygame.K_KP_MINUS}


class QuitApp(Exception):
    """Raised anywhere in the UI when the user closes the window."""


def events() -> list[pygame.event.Event]:
    """Return pending events, turning a window close into QuitApp."""
    pending = pygame.event.get()
    if any(event.type == pygame.QUIT for event in pending):
        raise QuitApp
    return pending


def next_action(game: SnakeGame, pending: deque[Direction]) -> Action:
    """Take the first queued direction that is a real, legal turn."""
    while pending:
        action = game.action_for(pending.popleft())
        if action is not None and action is not Action.STRAIGHT:
            return action
    return Action.STRAIGHT


def counts_for_best(slowest_speed: int, level_speed: int) -> bool:
    """A score is a record only if the game never ran slower than its level."""
    return slowest_speed >= level_speed


class App:
    """Owns the window and switches between the menu and the game modes."""

    def __init__(self) -> None:
        self.renderer = Renderer(SnakeGame())
        self.screen = self.renderer.screen
        self.clock = pygame.time.Clock()
        self.bests: dict[int, int] = {}  # best human score per level

    # ------------------------------------------------------------- widgets

    def text(self, font: pygame.font.Font, value: str, color: tuple[int, int, int], y: int) -> None:
        image = font.render(value, True, color)
        self.screen.blit(image, image.get_rect(center=(self.screen.get_width() // 2, y)))

    def menu(self, title: str, subtitle: str, options: Sequence[str]) -> int | None:
        """Show a list of buttons. Return the chosen index, or None on Esc."""
        r = self.renderer
        cx, cy = self.screen.get_width() // 2, self.screen.get_height() // 2
        buttons = [pygame.Rect(0, 0, 340, 54) for _ in options]
        for i, rect in enumerate(buttons):
            rect.center = (cx, cy - 80 + i * 68)
        selected = 0
        pygame.event.clear((pygame.KEYDOWN, pygame.MOUSEBUTTONDOWN))

        while True:
            self.clock.tick(RENDER_FPS)
            for event in events():
                if event.type == pygame.MOUSEMOTION:
                    for i, rect in enumerate(buttons):
                        if rect.collidepoint(event.pos):
                            selected = i
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    for i, rect in enumerate(buttons):
                        if rect.collidepoint(event.pos):
                            return i
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        return None
                    if event.key in (pygame.K_UP, pygame.K_DOWN):
                        step = -1 if event.key == pygame.K_UP else 1
                        selected = (selected + step) % len(options)
                    elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                        return selected

            self.screen.fill(r.BG)
            self.text(r.font_big, title, r.BODY_START, cy - 220)
            self.text(r.font, subtitle, r.TEXT, cy - 150)
            for i, (rect, label) in enumerate(zip(buttons, options)):
                active = i == selected
                pygame.draw.rect(self.screen, r.GRID if active else r.BOARD, rect, border_radius=10)
                pygame.draw.rect(self.screen, r.BORDER if active else r.GRID, rect, 2, border_radius=10)
                image = r.font.render(label, True, r.ACCENT if active else r.MUTED)
                self.screen.blit(image, image.get_rect(center=rect.center))
            self.text(r.font_small, "Up/Down + Enter, or click   Esc: back", r.MUTED, cy + 300)
            pygame.display.flip()

    def message(self, title: str, lines: Sequence[str], open_path: Path | None = None) -> None:
        """Show text until Esc or Enter. If open_path is given, O opens that file."""
        r = self.renderer
        pygame.event.clear((pygame.KEYDOWN, pygame.MOUSEBUTTONDOWN))
        while True:
            self.clock.tick(30)
            for event in events():
                if event.type != pygame.KEYDOWN:
                    continue
                if event.key in (pygame.K_ESCAPE, pygame.K_RETURN, pygame.K_KP_ENTER):
                    return
                if event.key == pygame.K_o and open_path is not None:
                    open_file(open_path)
            self.screen.fill(r.BG)
            self.text(r.font, title, r.ACCENT, 130)
            for i, line in enumerate(lines):
                self.text(r.font_small, line, r.TEXT, 210 + i * 30)
            hint = "O: open plots   Esc: menu" if open_path else "Esc: menu"
            self.text(r.font_small, hint, r.MUTED, self.screen.get_height() - 50)
            pygame.display.flip()

    def load_model(self) -> Checkpoint | None:
        """Return the saved model, or show why there isn't one and return None."""
        try:
            checkpoint = load_checkpoint(DEFAULT_MODEL_PATH, N_STATES, N_ACTIONS)
        except ModelError:
            self.message("Model problem", ["The saved model file is damaged.",
                         "Choose Train AI > Fast training to make a new one."])
            return None
        if checkpoint is None:
            self.message("No trained model yet", ["Choose Train AI > Fast training first."])
        return checkpoint

    # --------------------------------------------------------------- modes

    def main_menu(self) -> None:
        options = ["Human Play", "Train AI", "Watch AI", "Evaluate AI", "Exit"]
        actions = [self.human_play, self.train_ai, self.watch_ai, self.evaluate_ai]
        while True:
            choice = self.menu("SNAKE AI", "Main menu", options)
            if choice is None or choice == len(options) - 1:
                return
            actions[choice]()

    def human_play(self) -> None:
        names = [name for name, _ in LEVELS]
        while True:
            level = self.menu("SNAKE", "Choose your level", [*names, "Back"])
            if level is None or level == len(LEVELS):
                return
            if not self.play_level(level):
                return

    def play_level(self, level: int) -> bool:
        """Play one level. Return True to reopen the level menu (M), False for Esc."""
        game = SnakeGame()
        self.renderer.game = game
        speed = slowest = LEVELS[level][1]
        pending: deque[Direction] = deque(maxlen=3)
        paused = False
        elapsed = 0.0
        self.clock.tick()

        while True:
            dt = min(self.clock.tick(RENDER_FPS) / 1000, 0.1)
            for event in events():
                if event.type == pygame.WINDOWFOCUSLOST and not game.done:
                    paused = True
                elif event.type == pygame.KEYDOWN:
                    key = event.key
                    if key == pygame.K_ESCAPE:
                        return False
                    if key == pygame.K_m:
                        return True
                    if key == pygame.K_r:
                        game.reset()
                        slowest = speed
                        pending.clear()
                        paused, elapsed = False, 0.0
                    elif key == pygame.K_p and not game.done:
                        paused = not paused
                    elif key in SPEED_UP_KEYS:
                        speed = min(MAX_SPEED, speed + 1)
                    elif key in SPEED_DOWN_KEYS:
                        speed = max(MIN_SPEED, speed - 1)
                        if not game.done:
                            slowest = min(slowest, speed)
                    elif key in KEY_TO_DIRECTION and not game.done:
                        paused = False
                        pending.append(KEY_TO_DIRECTION[key])

            if not paused and not game.done:
                elapsed += dt
                interval = 1 / speed
                if elapsed >= interval:
                    elapsed %= interval
                    game.step(next_action(game, pending))
                    if counts_for_best(slowest, LEVELS[level][1]):
                        self.bests[level] = max(self.bests.get(level, 0), game.score)

            footer = "Arrows: move   +/-: speed   P: pause\nR: restart   M: levels   Esc: menu"
            self.renderer.draw(self.bests.get(level, 0), speed, paused, footer)

    def train_ai(self) -> None:
        choice = self.menu("TRAIN AI", "How do you want to train?",
                           [f"Fast (+{TRAIN_EPISODES} games)", "Watch it learn", "Back"])
        if choice == 0:
            self.fast_training()
        elif choice == 1:
            self.show_ai(Agent(), learn=True)

    def fast_training(self) -> None:
        r = self.renderer
        last_frame = -1000
        closed = stopped = False

        def on_episode(done: int) -> bool:
            nonlocal last_frame, closed, stopped
            now = pygame.time.get_ticks()
            if now - last_frame < 100 and done < TRAIN_EPISODES:
                return True  # redraw ~10 times a second to keep training fast
            last_frame = now
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    closed = True
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    stopped = True
            self.screen.fill(r.BG)
            self.text(r.font, "Training...", r.ACCENT, 230)
            bar = pygame.Rect(0, 0, 400, 26)
            bar.center = (self.screen.get_width() // 2, 310)
            fill = bar.copy()
            fill.width = int(bar.width * done / TRAIN_EPISODES)
            pygame.draw.rect(self.screen, r.BODY_START, fill, border_radius=8)
            pygame.draw.rect(self.screen, r.BORDER, bar, 2, border_radius=8)
            self.text(r.font_small, f"{done} / {TRAIN_EPISODES} games", r.TEXT, 365)
            self.text(r.font_small, "Esc: stop and save", r.MUTED, self.screen.get_height() - 50)
            pygame.display.flip()
            return not (closed or stopped)

        try:
            run_training(TRAIN_EPISODES, model_path=DEFAULT_MODEL_PATH,
                         history_path=DEFAULT_HISTORY_PATH, on_episode=on_episode)
        except OSError as error:
            self.message("Could not save", [str(error)[:70]])
            return
        if closed:
            raise QuitApp
        checkpoint = self.load_model()
        if checkpoint is not None:
            self.message("Training stopped" if stopped else "Training finished",
                         [f"Total experience: {checkpoint.episodes} games", "The model is saved.",
                          "Try Watch AI or Evaluate AI."])

    def watch_ai(self) -> None:
        checkpoint = self.load_model()
        if checkpoint is None:
            return
        agent = Agent()
        agent.q = checkpoint.q
        self.show_ai(agent, learn=False, trained_episodes=checkpoint.episodes)

    def show_ai(self, agent: Agent, learn: bool, trained_episodes: int = 0) -> None:
        """Show the AI playing (learn=False) or learning live (learn=True)."""
        game = SnakeGame(max_idle_steps=MAX_IDLE_STEPS)
        self.renderer.game = game
        speed_index = AI_SPEEDS.index(60 if learn else 15)
        scores: deque[int] = deque(maxlen=50)
        best = 0
        number = 1
        steps = agent.episode_steps(game, learn)
        next(steps)  # resets the game and makes the first move
        budget = 0.0  # moves owed to the current frame
        hold = 0.0  # time left on the game-over screen
        recorded = False
        paused = False

        while True:
            dt = min(self.clock.tick(RENDER_FPS) / 1000, 0.1)
            for event in events():
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        return
                    if event.key in (pygame.K_p, pygame.K_SPACE):
                        paused = not paused
                    elif event.key in SPEED_UP_KEYS or event.key == pygame.K_UP:
                        speed_index = min(len(AI_SPEEDS) - 1, speed_index + 1)
                    elif event.key in SPEED_DOWN_KEYS or event.key == pygame.K_DOWN:
                        speed_index = max(0, speed_index - 1)

            speed = AI_SPEEDS[speed_index]
            if not paused:
                if hold > 0:
                    hold -= dt
                else:
                    budget += speed * dt
                    deadline = pygame.time.get_ticks() + 25  # keep the window responsive
                    while budget >= 1:
                        if game.done:
                            number += 1
                            recorded = False
                            steps = agent.episode_steps(game, learn)
                        next(steps)
                        budget -= 1
                        if game.done and not recorded:
                            recorded = True
                            scores.append(game.score)
                            if speed <= 60:
                                hold, budget = GAME_OVER_PAUSE, 0.0
                                break
                        if pygame.time.get_ticks() >= deadline:
                            budget = 0.0
                            break
            best = max(best, game.score)

            average = f"{sum(scores) / len(scores):5.1f}" if scores else "  -- "
            if learn:
                info = f"LEARNING  game {number}  avg(50) {average}  epsilon {agent.epsilon:.3f}"
            else:
                info = f"TRAINED AI ({trained_episodes} episodes)  game {number}  avg {average}"
            footer = info + "\nUp/Down: speed   P: pause   Esc: menu"
            prompt = "Next game starting..." if hold > 0 or paused else None
            self.renderer.draw(best, speed, paused and not game.done, footer, prompt)

    def evaluate_ai(self) -> None:
        checkpoint = self.load_model()
        if checkpoint is None:
            return
        r = self.renderer
        self.screen.fill(r.BG)
        self.text(r.font, f"Evaluating {EVAL_EPISODES} games...", r.ACCENT, 300)
        pygame.display.flip()
        pygame.event.pump()

        trained = Agent(seed=123)
        trained.q = checkpoint.q
        ai = evaluate_agent(trained, EVAL_EPISODES, seed=123)
        pygame.event.pump()
        rnd = evaluate_agent(RandomAgent(seed=123), EVAL_EPISODES, seed=123)

        def row(label: str, key: str) -> str:
            return f"{label:16}{ai[key]:>12}{rnd[key]:>12}"

        lines = [
            f"{'':16}{'Trained AI':>12}{'Random':>12}",
            row("Average score", "average_score"),
            row("Max score", "max_score"),
            row("Average reward", "average_reward"),
            row("Games", "episodes"),
            "",
            f"Training experience: {checkpoint.episodes} games",
        ]
        plot_path: Path | None = RESULTS_DIR / "training_plots.png"
        try:
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            pd.DataFrame([{"agent": "Trained AI", **ai}, {"agent": "Random", **rnd}]).to_csv(
                RESULTS_DIR / "evaluation.csv", index=False)
        except OSError:
            lines.append("(evaluation.csv is open in another program, not saved)")
        try:
            history = pd.read_csv(DEFAULT_HISTORY_PATH)
            lines.append(f"Training time: {history['elapsed_s'].iloc[-1]:.1f} s")
            plot_history(history, plot_path, show=False)
        except (OSError, ValueError, KeyError, IndexError):
            lines.append("Plots are unavailable (no valid training history).")
            plot_path = None
        self.message("Evaluation", lines, open_path=plot_path)


def open_file(path: Path) -> None:
    """Open a file in the system's default viewer."""
    if sys.platform == "win32":
        os.startfile(path)
    else:
        webbrowser.open(path.as_uri())


def main() -> None:
    app = App()
    try:
        app.main_menu()
    except (QuitApp, KeyboardInterrupt):
        pass
    finally:
        app.renderer.close()


if __name__ == "__main__":
    main()
