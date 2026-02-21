"""
watch.py  —  Load a checkpoint and render the environment live.

Usage:
  python watch.py                          # uses latest checkpoint
  python watch.py checkpoints/policy_ep00100.pt
"""

import math
import sys
from pathlib import Path

import torch

from envs.pistonball import make_env
from agents.ppo_agent import PPOPolicy


def latest_checkpoint() -> Path | None:
    ckpts = sorted(Path("checkpoints").glob("policy_ep*.pt"))
    return ckpts[-1] if ckpts else None


def main():
    ckpt_path = Path(sys.argv[1]) if len(sys.argv) > 1 else latest_checkpoint()
    if ckpt_path is None or not ckpt_path.exists():
        print("No checkpoint found. Train first with: python train.py")
        return

    print(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, weights_only=False)

    env = make_env(render=True)
    env.reset()

    sample_agent = env.agents[0]
    obs_dim = math.prod(env.observation_space(sample_agent).shape)
    act_dim = env.action_space(sample_agent).shape[0]

    policy = PPOPolicy(obs_dim, act_dim)
    policy.load_state_dict(ckpt["model"])
    policy.eval()

    print(f"Loaded policy from episode {ckpt['episode']}. Press Ctrl-C to stop.")

    episode = 0
    while True:
        env.reset()
        episode_reward = 0.0
        episode += 1

        for agent in env.agent_iter():
            obs, reward, term, trunc, _ = env.last()
            episode_reward += reward

            if term or trunc:
                env.step(None)
                continue

            obs_t = torch.tensor(obs.flatten(), dtype=torch.float32)
            with torch.no_grad():
                action, _, _ = policy.act(obs_t)

            lo = torch.tensor(env.action_space(agent).low,  dtype=torch.float32)
            hi = torch.tensor(env.action_space(agent).high, dtype=torch.float32)
            scaled = lo + (action + 1.0) * 0.5 * (hi - lo)

            env.step(scaled.numpy())

        print(f"Episode {episode:3d} | total reward: {episode_reward:+.2f}")

    env.close()


if __name__ == "__main__":
    main()
