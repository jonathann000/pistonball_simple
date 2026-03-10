"""
train.py  —  MARL PPO on Pistonball
-------------------------------------
Shared-parameter policy across all agents (parameter sharing).
Each agent maintains its own RolloutBuffer; after every episode
all buffers are flushed and a joint PPO update is performed.

Metrics are written to metrics.jsonl for live dashboard consumption.
"""

import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from envs.pistonball import make_env
#from agents.ppo_agent import PPOPolicy, RolloutBuffer, ppo_update
from agents.cnn_ppo_agent import PPOPolicy, RolloutBuffer, ppo_update

# ── Hyperparameters ────────────────────────────────────────────────────────────
EPISODES       = 1000
GAMMA          = 0.99
LAM            = 0.95          # GAE lambda
LR             = 3e-4
CLIP_EPS       = 0.2
VALUE_COEF     = 0.5
ENTROPY_COEF   = 0.01
N_EPOCHS       = 6
BATCH_SIZE     = 128
HIDDEN         = 256
LOG_EVERY      = 5             # episodes between console prints
SAVE_EVERY     = 50            # episodes between checkpoint saves
METRICS_FILE   = Path("metrics.jsonl")
CHECKPOINT_DIR = Path("checkpoints")

# ── Setup ──────────────────────────────────────────────────────────────────────
CHECKPOINT_DIR.mkdir(exist_ok=True)
METRICS_FILE.unlink(missing_ok=True)   # fresh run

# max gpu vroom
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")

env = make_env(render=False)
env.reset()

sample_agent = env.agents[0]
obs_space    = env.observation_space(sample_agent)
act_space    = env.action_space(sample_agent)

# obs_dim = math.prod(obs_space.shape)
obs_shape = (obs_space.shape[2], obs_space.shape[0], obs_space.shape[1])  # HWC → CHW
act_dim = act_space.shape[0]

print(f"Obs shape: {obs_space.shape}  →  CNN input (CHW): {obs_shape}")
print(f"Act dim:   {act_dim}")
print(f"Agents:    {len(env.agents)}")

# policy    = PPOPolicy(obs_dim, act_dim, hidden=HIDDEN)
policy    = PPOPolicy(obs_shape, act_dim, hidden=HIDDEN).to(device) # for CNN
optimizer = torch.optim.Adam(policy.parameters(), lr=LR, eps=1e-5)

start_episode = 1
latest = sorted(Path("checkpoints").glob("policy_ep*.pt"))
if latest:
    ckpt = torch.load(latest[-1], weights_only=False)
    policy.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optim"])
    start_episode = ckpt["episode"] + 1
    print(f"Resumed from {latest[-1]} (episode {ckpt['episode']})")

# One buffer per agent (they share weights but collect independent trajectories)
buffers: dict[str, RolloutBuffer] = {a: RolloutBuffer() for a in env.agents}

# ── Helper ─────────────────────────────────────────────────────────────────────

def write_metrics(record: dict):
    with METRICS_FILE.open("a") as f:
        f.write(json.dumps(record) + "\n")

# ── Training loop ──────────────────────────────────────────────────────────────
episode_rewards_history = []

for episode in range(start_episode, EPISODES + 1):
    env.reset()
    for buf in buffers.values():
        buf.clear()

    episode_rewards: dict[str, float] = {a: 0.0 for a in env.possible_agents}
    agent_steps: dict[str, int]       = {a: 0    for a in env.possible_agents}
    last_obs: dict[str, torch.Tensor] = {}
    last_raw: dict[str, torch.Tensor] = {}
    last_lp:  dict[str, torch.Tensor] = {}
    last_val: dict[str, torch.Tensor] = {}

    t0 = time.time()

    for agent in env.agent_iter():
        obs, reward, term, trunc, _ = env.last()
        done = term or trunc

        # If previous step exists, store it with the reward we just received
        if agent in last_obs:
            buffers[agent].store(
                obs   = last_obs[agent],
                raw_action = last_raw[agent],
                log_prob   = last_lp[agent],
                reward     = reward,
                value      = last_val[agent],
                done       = done,
            )
            episode_rewards[agent] += reward
            agent_steps[agent] += 1

        if done:
            env.step(None)
            last_obs.pop(agent, None)
            continue

        # obs_t  = torch.tensor(obs.flatten(), dtype=torch.float32)
        obs_t = torch.tensor(obs, dtype=torch.float32).permute(2, 0, 1).to(device)  # HWC → CHW, for CNN

        with torch.no_grad():
            action, log_prob, value = policy.act(obs_t)

        # Rescale tanh output → action space bounds
        lo = torch.tensor(act_space.low,  dtype=torch.float32).to(device)
        hi = torch.tensor(act_space.high, dtype=torch.float32).to(device)
        scaled = lo + (action + 1.0) * 0.5 * (hi - lo)

        # Store pre-tanh raw action for re-evaluation
        raw_action = torch.atanh(action.clamp(-0.9999, 0.9999))

        last_obs[agent] = obs_t
        last_raw[agent] = raw_action
        last_lp[agent]  = log_prob
        last_val[agent] = value

        env.step(scaled.cpu().numpy())

    # ── PPO update ──────────────────────────────────────────────────────────
    # Gather all agents' rollouts into one big batch
    all_obs, all_raw, all_lp, all_adv, all_ret = [], [], [], [], []

    for agent, buf in buffers.items():
        if len(buf.obs) == 0:
            continue
        obs_t, raw_t, lp_t, adv_t, ret_t = buf.compute_gae(
            last_value = 0.0,   # episode always ends
            gamma      = GAMMA,
            lam        = LAM,
        )
        all_obs.append(obs_t)
        all_raw.append(raw_t)
        all_lp.append(lp_t)
        all_adv.append(adv_t)
        all_ret.append(ret_t)

    if all_obs:
        update_stats = ppo_update(
            policy       = policy,
            optimizer    = optimizer,
            obs          = torch.cat(all_obs),
            raw_actions  = torch.cat(all_raw),
            old_log_probs= torch.cat(all_lp),
            advantages   = torch.cat(all_adv),
            returns      = torch.cat(all_ret),
            clip_eps     = CLIP_EPS,
            value_coef   = VALUE_COEF,
            entropy_coef = ENTROPY_COEF,
            n_epochs     = N_EPOCHS,
            batch_size   = BATCH_SIZE,
        )
    else:
        update_stats = {}

    # ── Logging ─────────────────────────────────────────────────────────────
    per_agent_rewards = {a: r for a, r in episode_rewards.items() if agent_steps[a] > 0}
    mean_reward       = np.mean(list(per_agent_rewards.values())) if per_agent_rewards else 0.0
    total_steps       = sum(agent_steps.values())
    episode_rewards_history.append(mean_reward)

    record = {
        "episode":       episode,
        "mean_reward":   round(mean_reward, 4),
        "total_steps":   total_steps,
        "duration_s":    round(time.time() - t0, 2),
        "per_agent":     {a: round(r, 4) for a, r in per_agent_rewards.items()},
        **{k: round(v, 6) for k, v in update_stats.items()},
    }
    write_metrics(record)

    if episode % LOG_EVERY == 0:
        recent_mean = np.mean(episode_rewards_history[-LOG_EVERY:])
        print(
            f"Ep {episode:4d} | "
            f"reward {mean_reward:+7.2f} (last {LOG_EVERY}: {recent_mean:+7.2f}) | "
            f"steps {total_steps:5d} | "
            f"pl {update_stats.get('policy_loss', 0):+.4f} | "
            f"vl {update_stats.get('value_loss', 0):.4f} | "
            f"ent {update_stats.get('entropy', 0):.4f} | "
            f"kl {update_stats.get('approx_kl', 0):.4f}"
        )

    if episode % SAVE_EVERY == 0:
        ckpt = CHECKPOINT_DIR / f"policy_ep{episode:05d}.pt"
        torch.save({"episode": episode, "model": policy.state_dict(),
                    "optim": optimizer.state_dict()}, ckpt)
        print(f"  ✓ Checkpoint saved → {ckpt}")

env.close()
print("Training complete.")
