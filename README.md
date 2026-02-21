# Pistonball · MARL with PPO

A multi-agent reinforcement learning setup for the [PettingZoo Pistonball](https://pettingzoo.farama.org/environments/butterfly/pistonball/) environment, using a shared-parameter PPO agent with a live training dashboard.

![Python](https://img.shields.io/badge/python-3.11-blue)
![PyTorch](https://img.shields.io/badge/pytorch-2.x-orange)
![PettingZoo](https://img.shields.io/badge/pettingzoo-butterfly-green)

---

## Overview

20 pistons must cooperate to move a ball from the right side of the screen to the left. All agents share a single policy network (parameter sharing), meaning they learn from each other's experience while acting independently in the environment.

**Key features:**
- Full PPO implementation — GAE, clipped surrogate, entropy bonus, value loss, gradient clipping
- tanh action squashing with correct log-probability Jacobian correction
- Shared-parameter policy across all 20 agents
- Live browser dashboard showing reward curves, loss metrics, and a per-agent heatmap
- Checkpoint saving every 50 episodes with resume support
- Separate `watch.py` script to render a trained policy live

---

## Project Structure

```
pistonball_simple/
│
├── envs/
│   └── pistonball.py          # Environment factory
│
├── agents/
│   └── ppo_agent.py           # PPOPolicy, RolloutBuffer, ppo_update
│
├── checkpoints/               # Saved model weights (auto-created)
│
├── train.py                   # Main training loop
├── watch.py                   # Render a trained policy
├── dashboard_server.py        # FastAPI + SSE server for live metrics
├── dashboard.html             # Live training dashboard (served at localhost:8000)
├── metrics.jsonl              # Per-episode metrics log (auto-created)
├── requirements.txt
└── .gitignore
```

---

## Installation

```bash
git clone https://github.com/your-username/your-repo-name.git
cd pistonball_simple

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

---

## Usage

### Training

```bash
python train.py
```

Trains for 500 episodes by default. Checkpoints are saved to `checkpoints/` every 50 episodes. Metrics are streamed to `metrics.jsonl` line by line.

Key hyperparameters are at the top of `train.py`:

| Parameter | Default | Description |
|---|---|---|
| `EPISODES` | 500 | Total training episodes |
| `GAMMA` | 0.99 | Discount factor |
| `LAM` | 0.95 | GAE lambda |
| `LR` | 3e-4 | Adam learning rate |
| `CLIP_EPS` | 0.2 | PPO clipping epsilon |
| `ENTROPY_COEF` | 0.01 | Entropy bonus coefficient |
| `N_EPOCHS` | 4 | PPO update epochs per episode |
| `BATCH_SIZE` | 256 | Mini-batch size |

### Live Dashboard

In a second terminal:

```bash
source .venv/bin/activate
python dashboard_server.py
```

Open [http://localhost:8000](http://localhost:8000) in your browser. The dashboard updates automatically as training progresses and shows:

- Mean reward per episode with EMA-20 smoothing
- Policy loss and value loss
- Entropy and approximate KL divergence
- Per-agent reward heatmap (green = high, red = low)
- Live event log

### Watch a Trained Policy

In a third terminal (can be run while training is still in progress):

```bash
source .venv/bin/activate
python watch.py                                   # loads latest checkpoint
python watch.py checkpoints/policy_ep00200.pt    # loads a specific checkpoint
```

Opens a pygame window rendering the environment with the trained policy acting in it. Loops continuously until Ctrl-C.

### Resuming Training

To resume from a checkpoint rather than starting fresh, make two changes in `train.py`:

1. Comment out the metrics reset line:
```python
# METRICS_FILE.unlink(missing_ok=True)
```

2. Add checkpoint loading after the policy is instantiated:
```python
latest = sorted(Path("checkpoints").glob("policy_ep*.pt"))
if latest:
    ckpt = torch.load(latest[-1], weights_only=False)
    policy.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optim"])
    print(f"Resumed from {latest[-1]}")
```

---

## What to Expect

Pistonball is a hard credit assignment problem — rewards are shared and the ball must travel across all 20 pistons. With an MLP operating on flattened image observations:

| Episodes | Expected behaviour |
|---|---|
| 0–100 | Essentially random, flat or negative reward |
| 100–300 | Reward trending upward, entropy dropping |
| 300–500 | Emerging coordination, not yet fully solved |

Full convergence typically takes a few thousand episodes. A CNN encoder would learn significantly faster by properly exploiting the spatial structure of the observations.

---

## Architecture

```
obs (flattened image)
        ↓
  Linear(256) → LayerNorm → Tanh
        ↓
  Linear(256) → LayerNorm → Tanh
        ↓
  ┌─────┴──────┐
Actor head   Critic head
  ↓               ↓
mean, log_std    V(s)
  ↓
Normal(mean, std)
  ↓
tanh squash → rescale to action bounds
```

---

## Roadmap

- [ ] CNN encoder for image observations
- [ ] Independent per-agent policies
- [ ] Centralised critic (MAPPO)
- [ ] Hyperparameter sweep
