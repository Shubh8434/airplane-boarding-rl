# Airplane Boarding — Reinforcement Learning

A custom [Gymnasium](https://gymnasium.farama.org/) environment that learns an
efficient **airplane boarding order** using **MaskablePPO** (PPO with action
masking) from [sb3-contrib](https://sb3-contrib.readthedocs.io/).

The agent chooses which lobby row to board next. It is penalized for every
passenger stalled in the aisle, so maximizing reward means minimizing
congestion during boarding.

## Files

- `aero_boarding.py` — the environment (`AirplaneEnv`, registered as
  `aeroplane-boarding-v0`) and its domain model (passengers, lobby, aisle,
  seats). Supports `terminal` and `human` (pygame) render modes.
- `agent.py` — training (`train`) and evaluation (`test_sb3`) entry points.

## Setup

```bash
conda activate aeroplan_env
pip install gymnasium sb3-contrib stable-baselines3 torch pygame tensorboard
```

## Train

```bash
python agent.py
```

Training logs to `logs/` and saves the best model to `models/MaskablePPO/`.
Device is auto-selected (`mps` on Apple silicon, else `cpu`); set `DEVICE` in
`agent.py` to override.

## Visualize training (TensorBoard)

```bash
python -m tensorboard.main --logdir=logs
```

## Watch a trained agent (pygame)

Live window — edit the bottom of `agent.py` to call `test_sb3(...)`, then run
`python agent.py` from a desktop session (pygame needs a display).

## Demo

A recorded run of the trained agent. Green = moving, red = stalled,
amber = stowing luggage, blue = seated.

<img src="media/boarding_demo_v3.gif" alt="Boarding demo" width="50%" />

([Download the MP4](media/boarding_demo_v3.mp4) for higher quality.)

Regenerate both headlessly (no display needed) with:

```bash
python record_video.py --out media/boarding_demo.mp4
```
