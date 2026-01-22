# Predator-Evader Evolution Simulation

## Purpose
Explore co-evolution of evader body (sensors, speed) via Genetic Algorithms, with behavior trained via Reinforcement Learning. Goal: discover what sensor configurations and physical traits emerge as optimal for survival.

## Architecture

```
GA (outer loop): evolves body phenotype
└── RL (inner loop): trains brain for given body → returns fitness
    └── Sim (core): headless physics + sensor calculations
        └── Renderer (optional): pygame visualization for debugging
```

## Core Concepts

- **Genome**: Encodes evader traits (sensor count, FOV, range, speed, turn rate)
- **Phenotype**: Instantiated agent from genome
- **Fitness**: Survival time or distance traveled before capture
- **Observation**: Sensor readings (distances to threats per angular sector)
- **Action**: [acceleration, turn_rate] continuous

## File Structure

```
sim_step/
├── claude.md        # This file
├── config.py        # All hyperparameters and magic numbers
├── sim.py           # World state, Agent, Predator, step(), sensor_sweep()
├── env.py           # Gymnasium Env wrapping sim
├── ga.py            # Genome, mutation, crossover, selection
├── train.py         # Train single genome with SB3, return fitness
├── evolve.py        # Main GA loop
├── render.py        # Pygame visualization (optional, never imported by training)
└── utils.py         # Geometry helpers, logging
```

## Key Constraints

- **Sim must be headless** - no pygame imports in sim.py
- **Fixed observation size** - normalize sensors to N angular sectors regardless of genome
- **Renderer is observer only** - receives state, never modifies it
- **Config is single source of truth** - no magic numbers in other files

## Tech Stack

- Python 3.11+
- NumPy (sim math)
- Gymnasium (RL environment interface)
- Stable-Baselines3 (RL algorithms)
- DEAP (genetic algorithms)
- Pygame-ce (visualization only)

## Conventions

- Type hints everywhere
- Dataclasses for state objects
- sim.step() returns new state, never mutates
- All angles in radians
- Coordinates: origin top-left, +x right, +y down

## Current Phase

Rebuilding from scratch in Python. Priority:
1. Minimal sim with step() working
2. Basic pygame visualization
3. Gymnasium env wrapper
4. Single-genome RL training
5. GA loop integration

## Anti-Patterns to Avoid

- Mixing rendering with simulation logic
- Variable observation space per genome (pad/normalize instead)
- Premature optimization
- Adding features before current layer works

## Commands

```bash
# Setup
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt

# Run visualization test
python render.py

# Train single genome
python train.py

# Run evolution
python evolve.py
```
