import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import numpy as np

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

class PPOPolicy(nn.Module):
    """
    Shared-parameter PPO policy with separate actor and critic heads.
    Uses tanh squashing to keep actions in [-1, 1].
    """

    def __init__(self, obs_shape: tuple, act_dim: int, hidden: int = 256):
        super().__init__()

        C, H, W = obs_shape  # e.g. (3, 457, 120) after HWC → CHW

        # Build conv layers separately first
        self.conv = nn.Sequential(
            nn.Conv2d(C, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )

        # Dummy pass to get the output dim
        with torch.no_grad():
            dummy = torch.zeros(1, C, H, W)
            cnn_out_dim = self.conv(dummy).shape[1]

        # Now you can build the rest
        self.trunk = nn.Sequential(
            self.conv,
            nn.Linear(cnn_out_dim, hidden),
            nn.LayerNorm(hidden),
            nn.Tanh(),
        )

        # Actor head
        self.mean_head = nn.Linear(hidden, act_dim)
        self.log_std = nn.Parameter(torch.zeros(act_dim))  # learned, state-independent

        # Critic head
        self.value_head = nn.Linear(hidden, 1)

        self._init_weights()

    def _init_weights(self):
        for m in self.trunk.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.mean_head.weight, gain=0.01)
        nn.init.zeros_(self.mean_head.bias)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.zeros_(self.value_head.bias)

    def forward(self, obs: torch.Tensor):
        x = self.trunk(obs)
        mean = self.mean_head(x)
        value = self.value_head(x).squeeze(-1)
        return mean, value

    #def act(self, obs: torch.Tensor):
    #    """Sample action, return (squashed_action, log_prob, value)."""
    #    mean, value = self(obs)
    #    std = self.log_std.clamp(-4, 2).exp()
    #    dist = Normal(mean, std)
    #    raw = dist.rsample()
#
    #    # tanh squash + log prob correction
    #    action = torch.tanh(raw)
    #    log_prob = dist.log_prob(raw) - torch.log(1 - action.pow(2) + 1e-6)
    #    log_prob = log_prob.sum(-1)
#
    #    return action, log_prob, value
    
    def act(self, obs: torch.Tensor):
        # Add batch dim if not present
        if obs.dim() == 3:
            obs = obs.unsqueeze(0)

        mean, value = self(obs)
        mean = mean.squeeze(0)
        std = self.log_std.clamp(-4, 2).exp()
        dist = Normal(mean, std)
        raw = dist.rsample()
        action = torch.tanh(raw)
        log_prob = dist.log_prob(raw) - torch.log(1 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(-1)
        return action, log_prob, value.squeeze(0)

    def evaluate(self, obs: torch.Tensor, raw_actions: torch.Tensor):
        """
        Re-evaluate stored *pre-tanh* actions for the PPO update.
        Returns log_probs, values, entropy.
        """
        mean, value = self(obs)
        std = self.log_std.clamp(-4, 2).exp()
        dist = Normal(mean, std)

        log_prob = dist.log_prob(raw_actions) - torch.log(
            1 - torch.tanh(raw_actions).pow(2) + 1e-6
        )
        log_prob = log_prob.sum(-1)
        entropy = dist.entropy().sum(-1)

        return log_prob, value, entropy


class RolloutBuffer:
    """
    Stores one episode's worth of transitions for a single agent,
    then computes GAE advantages + returns.
    """

    def __init__(self):
        self.obs: list = []
        self.raw_actions: list = []      # pre-tanh
        self.log_probs: list = []
        self.rewards: list = []
        self.values: list = []
        self.dones: list = []

    def store(self, obs, raw_action, log_prob, reward, value, done):
        self.obs.append(obs)
        self.raw_actions.append(raw_action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)

    def compute_gae(self, last_value: float, gamma: float = 0.99, lam: float = 0.95):
        """Returns tensors: (obs, raw_actions, old_log_probs, advantages, returns)."""
        rewards = np.array(self.rewards, dtype=np.float32)
        values = np.array([v.item() if torch.is_tensor(v) else v for v in self.values], dtype=np.float32)
        dones = np.array(self.dones, dtype=np.float32)

        T = len(rewards)
        advantages = np.zeros(T, dtype=np.float32)
        gae = 0.0

        for t in reversed(range(T)):
            next_val = last_value if t == T - 1 else values[t + 1]
            next_non_terminal = 1.0 - (dones[t + 1] if t < T - 1 else 1.0)
            delta = rewards[t] + gamma * next_val * next_non_terminal - values[t]
            gae = delta + gamma * lam * next_non_terminal * gae
            advantages[t] = gae

        returns = advantages + values

        obs_t = torch.stack(self.obs)
        raw_t = torch.stack(self.raw_actions)
        lp_t = torch.stack(self.log_probs).detach()
        adv_t = torch.tensor(advantages)
        ret_t = torch.tensor(returns)

        return obs_t, raw_t, lp_t, adv_t, ret_t

    def clear(self):
        self.__init__()


def ppo_update(
    policy: PPOPolicy,
    optimizer: torch.optim.Optimizer,
    obs: torch.Tensor,
    raw_actions: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    returns: torch.Tensor,
    clip_eps: float = 0.2,
    value_coef: float = 0.5,
    entropy_coef: float = 0.01,
    n_epochs: int = 4,
    batch_size: int = 64,
) -> dict:
    """Full PPO update over multiple epochs with mini-batches."""

    # Normalize advantages
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    T = obs.shape[0]
    stats = {"policy_loss": [], "value_loss": [], "entropy": [], "approx_kl": []}

    obs = obs.to(device)
    raw_actions = raw_actions.to(device)
    old_log_probs = old_log_probs.to(device)
    advantages = advantages.to(device)
    returns = returns.to(device)

    for _ in range(n_epochs):
        indices = torch.randperm(T)
        for start in range(0, T, batch_size):
            idx = indices[start : start + batch_size]
            if len(idx) < 2:
                continue

            b_obs = obs[idx]
            b_raw = raw_actions[idx]
            b_old_lp = old_log_probs[idx]
            b_adv = advantages[idx]
            b_ret = returns[idx]

            new_lp, values, entropy = policy.evaluate(b_obs, b_raw)

            ratio = (new_lp - b_old_lp).exp()
            approx_kl = ((ratio - 1) - (new_lp - b_old_lp)).mean().item()
            if approx_kl > 0.01: #early stopping
                break
            # Clipped policy loss
            surr1 = ratio * b_adv
            surr2 = ratio.clamp(1 - clip_eps, 1 + clip_eps) * b_adv
            policy_loss = -torch.min(surr1, surr2).mean()

            # Value loss (clipped)
            value_loss = F.mse_loss(values, b_ret)

            # Entropy bonus
            entropy_loss = -entropy.mean()

            loss = policy_loss + value_coef * value_loss + entropy_coef * entropy_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), max_norm=0.5)
            optimizer.step()

            stats["policy_loss"].append(policy_loss.item())
            stats["value_loss"].append(value_loss.item())
            stats["entropy"].append(-entropy_loss.item())
            stats["approx_kl"].append(approx_kl)

    return {k: np.mean(v) for k, v in stats.items()}
