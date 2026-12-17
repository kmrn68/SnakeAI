# 🐍 Snake AI: Reinforcement Learning with Q-Learning

A Snake game in Python that you can play yourself, or hand over to an agent that learns to play it from scratch by trial and error. Tabular Q-Learning, CPU only, trains in minutes.

![The trained agent playing Snake](docs/demo.gif)

## Features

- **Human play** with three difficulty levels
- **Fast headless training** that saves the model and resumes where it left off
- **Visual training**: watch a new agent learn live, with adjustable speed
- **Watch AI**: see the trained agent play
- **Evaluation** against a random baseline, with learning-curve plots
- Game logic fully separated from rendering, covered by unit tests

## Results

The included model (3,000 training games), evaluated over 300 games on a 20x20 board:

| | Trained agent | Random agent |
|---|---:|---:|
| Average score | **75.89** | 0.15 |
| Max score | **120** | 2 |
| Average reward | **670.13** | -12.38 |

![Training curves](docs/training_plots.png)

## Quick start

Requires Python 3.12+.

```bash
git clone https://github.com/kmrn68/SnakeAI.git
cd SnakeAI
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
python main.py
```

A trained model is included, so **Watch AI** works right away.

## Controls

| Screen | Keys |
|---|---|
| Menus | Up/Down + Enter, or mouse. Esc to go back |
| Human play | Arrows to move, `+`/`-` speed, `P` pause, `R` restart, `M` levels, Esc menu |
| Watch / learn | Up/Down speed, `P` pause, Esc menu |
| Evaluation | `O` opens the plots |

## Command line

```bash
python train.py                    # train 1500 more games, then save
python train.py --episodes 5000
python train.py --fresh            # start over (replaces the saved model)
python evaluate.py                 # compare with a random agent, show plots
python -m unittest discover -v     # run the tests
```

## How it works

**State** (14 binary features, 16,384 possible states):

- danger straight, right, left
- current direction (4)
- food is up, right, down, left (4)
- not enough room straight, right, left: a flood fill checks whether the reachable free space fits the snake's body

The last three features matter most. With only the first 11, the agent averaged about 25 points because it kept driving into pockets formed by its own body. Adding them roughly tripled the score.

**Actions:** go straight, turn right, turn left.

**Rewards:** +10 food, -10 death or starvation, +100 for filling the board, -0.01 per move, plus potential-based shaping on the distance to the food.

**Learning:** `Q(s,a) ← Q(s,a) + α [r + γ max Q(s',a') − Q(s,a)]` with α = 0.1, γ = 0.95 and epsilon-greedy exploration (1.0 decaying by 0.99 per game to 0.001).

## Project structure

```text
├── main.py        # menu and Pygame application
├── game.py        # game logic + renderer
├── agent.py       # state encoding, rewards, Q-Learning agent
├── model.py       # Q-table, safe save/load
├── train.py       # headless training
├── evaluate.py    # evaluation and plots
├── models/        # trained Q-table
├── results/       # training history
├── docs/          # images for this README
└── tests/         # unit tests
```

## Limitations and ideas

- The room check does not guarantee an exit, so a long snake can still trap itself.
- Possible next steps: learning from human games, a DQN agent, or larger boards.

## Built with

Python, Pygame, NumPy, Pandas, Matplotlib. Developed with the help of Claude (Anthropic).
