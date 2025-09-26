from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from dataclasses import dataclass
from typing import Callable, List, Sequence

@dataclass
class PPOConfig:
    gamma: float = 0.95
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    lr: float = 3e-4
    train_iters: int = 80
    minibatch_size: int = 2048 # Increased from 2048
    steps_per_rollout: int = 8192 # Increased from 8192
    entropy_coef: float = 0.01 # Increased from 0.0
    value_coef: float = 1.0  # Increased from 0.5 to give more weight to value learning
    max_grad_norm: float = 0.5
    device: str = "cuda"
    normalize_adv: bool = True

class RolloutBuffer:
    def __init__(self, obs_dim, steps, act_dim):
        self.obs = np.zeros((steps, obs_dim), np.float32)
        self.act = np.zeros((steps,), np.int64)
        self.logp = np.zeros((steps,), np.float32)
        self.rew = np.zeros((steps,), np.float32)
        self.val = np.zeros((steps,), np.float32)
        self.done = np.zeros((steps,), np.bool_)
        self.ptr = 0
        self.max = steps
        self.full = False

    def store(self, obs, act, logp, rew, val, done):
        self.obs[self.ptr] = obs
        self.act[self.ptr] = act
        self.logp[self.ptr] = logp
        self.rew[self.ptr] = rew
        self.val[self.ptr] = val
        self.done[self.ptr] = done
        self.ptr += 1
        if self.ptr >= self.max:
            self.full = True

    def reset(self):
        self.ptr = 0
        self.full = False

def compute_gae(buf: RolloutBuffer, last_val: float, config: PPOConfig):
    T = buf.ptr
    adv = np.zeros(T, np.float32)
    ret = np.zeros(T, np.float32)
    last_gae = 0.0
    for t in reversed(range(T)):
        next_val = last_val if t == T-1 else buf.val[t+1]
        nonterminal = 1.0 - float(buf.done[t])
        delta = buf.rew[t] + config.gamma * next_val * nonterminal - buf.val[t]
        last_gae = delta + config.gamma * config.gae_lambda * nonterminal * last_gae
        adv[t] = last_gae
    ret = adv + buf.val[:T]
    if config.normalize_adv:
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    return adv, ret

def ppo_update(actor, critic, optimizer_actor, optimizer_critic,
               buf: RolloutBuffer, adv, ret, config: PPOConfig):
    device = config.device
    obs_t = torch.as_tensor(buf.obs[:buf.ptr], dtype=torch.float32, device=device)
    act_t = torch.as_tensor(buf.act[:buf.ptr], dtype=torch.int64, device=device)
    old_logp_t = torch.as_tensor(buf.logp[:buf.ptr], dtype=torch.float32, device=device)
    adv_t = torch.as_tensor(adv, dtype=torch.float32, device=device)
    ret_t = torch.as_tensor(ret, dtype=torch.float32, device=device)

    n = obs_t.shape[0]
    idxs = np.arange(n)

    # We'll accumulate stats for the last minibatch of the last epoch
    last_loss_pi = last_loss_v = last_ent = last_kl = last_clip_frac = None

    for _ in range(config.train_iters):
        np.random.shuffle(idxs)
        for start in range(0, n, config.minibatch_size):
            end = start + config.minibatch_size
            mb = idxs[start:end]
            logits = actor(obs_t[mb])
            dist = torch.distributions.Categorical(logits=logits)
            logp = dist.log_prob(act_t[mb])
            ratio = torch.exp(logp - old_logp_t[mb])
            clip_adv = torch.clamp(ratio, 1-config.clip_ratio, 1+config.clip_ratio) * adv_t[mb]
            loss_pi = -(torch.min(ratio * adv_t[mb], clip_adv)).mean()
            ent = dist.entropy().mean()

            v = critic(obs_t[mb]).squeeze(-1)
            loss_v = ((v - ret_t[mb]) ** 2).mean()

            optimizer_actor.zero_grad()
            (loss_pi - config.entropy_coef * ent).backward()
            nn.utils.clip_grad_norm_(actor.parameters(), config.max_grad_norm)
            optimizer_actor.step()

            optimizer_critic.zero_grad()
            (config.value_coef * loss_v).backward()
            nn.utils.clip_grad_norm_(critic.parameters(), config.max_grad_norm)
            optimizer_critic.step()

            # Compute stats for logging (last minibatch only)
            approx_kl = (old_logp_t[mb] - logp).mean()
            clip_frac = (torch.abs(ratio - 1.0) > config.clip_ratio).float().mean()
            last_loss_pi = loss_pi.item()
            last_loss_v = loss_v.item()
            last_ent = ent.item()
            last_kl = approx_kl.item()
            last_clip_frac = clip_frac.item()

    return last_loss_pi, last_loss_v, last_ent, last_kl, last_clip_frac

def run_ppo(env,
            actor,
            critic,
            encode_obs: Callable,
            config: PPOConfig,
            log_callback=None,
            dispatcher_id: int = None):
    device = config.device
    obs0 = env.reset()
    obs_vec = encode_obs(obs0)
    obs_dim = obs_vec.shape[0]
    buf = RolloutBuffer(obs_dim, config.steps_per_rollout, env.action_space_n)
    opt_pi = optim.Adam(actor.parameters(), lr=config.lr)
    opt_v  = optim.Adam(critic.parameters(), lr=config.lr)

    steps_done = 0
    ep_ret = 0.0
    ep_len = 0
    loss_history = []  # Track policy loss for gamma analysis
    
    # Early stopping parameters - Less aggressive for lambda optimization
    returns_window = []
    window_size = 15  # Increased window size for more stability
    eps = 500.0        # Increased return variation tolerance
    kl_target = 0.05  # Reduced KL divergence threshold (more strict)
    M = 5             # Increased consecutive rollouts requirement
    stable_returns = 0
    stable_kl = 0
    min_rollouts = 25  # Increased minimum rollouts before early stopping
    
    # Alternative: Loss-based early stopping
    loss_window = []
    loss_window_size = 10  # Reduced window size
    loss_tolerance = 0.2   # Increased loss tolerance (from 0.05)
    stable_loss = 0
    
    rollout_count = 0
    max_steps = 500000  # Maximum steps to prevent infinite training
    
    # Main PPO training loop - with maximum steps limit
    while steps_done < max_steps:
        buf.reset()
        while not buf.full:
            # value & policy
            o_t = torch.as_tensor(obs_vec, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                logits = actor(o_t)
                dist = torch.distributions.Categorical(logits=logits)
                a = dist.sample().item()
                logp_a = dist.log_prob(torch.as_tensor(a, device=device)).item()
                v = critic(o_t).item()

            obs1, r, d, info = env.step(a)
            ep_ret += r
            ep_len += 1
            buf.store(obs_vec, a, logp_a, r, v, d)

            obs_vec = encode_obs(obs1)
            steps_done += 1

            if d:  # rarely true in continuing tasks; we still support
                obs1 = env.reset()
                obs_vec = encode_obs(obs1)
                if log_callback:
                    log_callback(steps_done, ep_ret, ep_len)
                ep_ret, ep_len = 0.0, 0

        # Bootstrap last value
        o_last = torch.as_tensor(obs_vec, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            last_val = critic(o_last).item()

        adv, ret = compute_gae(buf, last_val, config)
        loss_pi, loss_v, entropy, approx_kl, clip_frac = ppo_update(actor, critic, opt_pi, opt_v, buf, adv, ret, config)
        
        # Store policy loss for analysis
        loss_history.append(loss_pi)
        
        # Early stopping logic
        rollout_count += 1
        returns_window.append(buf.rew[:buf.ptr].sum())
        if len(returns_window) > window_size:
            returns_window.pop(0)
        
        # Loss-based early stopping
        loss_window.append(loss_pi)
        if len(loss_window) > loss_window_size:
            loss_window.pop(0)
        
        # Only check early stopping after minimum rollouts
        if rollout_count >= min_rollouts:
            # Check return plateau (variation within window)
            return_variation = 0.0
            if len(returns_window) == window_size:
                return_variation = max(returns_window) - min(returns_window)
                if return_variation < eps:
                    stable_returns += 1
                else:
                    stable_returns = 0
            
            # Check KL stabilization
            if approx_kl < kl_target:
                stable_kl += 1
            else:
                stable_kl = 0
            
            # Check loss convergence
            loss_variation = 0.0
            if len(loss_window) == loss_window_size:
                recent_losses = loss_window[-10:]  # Last 10 losses
                loss_variation = max(recent_losses) - min(recent_losses)
                if loss_variation < loss_tolerance:
                    stable_loss += 1
                else:
                    stable_loss = 0
            
            # Debug logging every 10 rollouts
            if rollout_count % 10 == 0:
                disp_prefix = f"[disp{dispatcher_id}] " if dispatcher_id is not None else "[Rollout] "
                print(f"{disp_prefix}EarlyStop Debug: rollouts={rollout_count}, "
                      f"stable_returns={stable_returns}/{M}, stable_kl={stable_kl}/{M}, stable_loss={stable_loss}/{M}")
                print(f"{disp_prefix}  return_var={return_variation:.1f}<{eps}, kl={approx_kl:.4f}<{kl_target}, loss_var={loss_variation:.4f}<{loss_tolerance}")
                print(f"{disp_prefix}  returns_window={[round(r, 1) for r in returns_window]}")
            
            # Stop condition: KL + returns OR max steps reached
            if (stable_returns >= M and stable_kl >= M) or steps_done >= max_steps:
                if steps_done >= max_steps:
                    print(f"[MaxSteps] Stopping at steps={steps_done} (rollout {rollout_count}) - reached maximum")
                else:
                    print(f"[EarlyStop] Stopping at steps={steps_done} (rollout {rollout_count})")
                print(f"[EarlyStop] Final stats: stable_returns={stable_returns}, stable_kl={stable_kl}, stable_loss={stable_loss}")
                print(f"[EarlyStop] Return variation: {return_variation:.1f}, KL: {approx_kl:.4f}, Loss variation: {loss_variation:.4f}")
                break
        
        # ─── one-line status per rollout ───
        disp_prefix = f"[disp{dispatcher_id}] " if dispatcher_id is not None else "[Rollout] "
        print(
            f"{disp_prefix}Steps:{steps_done}  "
            f"Rtn:{buf.rew[:buf.ptr].sum():.2f}  "
            f"π-loss:{loss_pi:.3f}  V-loss:{loss_v:.3f}  Ent:{entropy:.3f}  KL:{approx_kl:.3f}  ClipF:{clip_frac:.3f}"
        )

    # final callback
    if log_callback:
        log_callback(steps_done, ep_ret, ep_len)
    
    return loss_history, steps_done  # Return loss history and steps for analysis 

class PPOTrainer:
    """
    PPO Trainer class that wraps the existing PPO functionality.
    This class provides a simpler interface for training PPO agents.
    """
    
    def __init__(self, model, env, config: PPOConfig):
        """
        Initialize the PPO trainer.
        
        Args:
            model: PPODispatcherModel to train
            env: Environment to train in
            config: PPO configuration
        """
        self.model = model
        self.env = env
        self.config = config
        self.device = config.device
        
        # Initialize optimizers
        self.opt_pi = optim.Adam(model.actor.parameters(), lr=config.lr)
        self.opt_v = optim.Adam(model.critic.parameters(), lr=config.lr)
        
        # Initialize rollout buffer
        obs = env.reset()
        obs_vec = self._encode_obs(obs)
        obs_dim = obs_vec.shape[0]
        self.buf = RolloutBuffer(obs_dim, config.steps_per_rollout, env.action_space_n)
        
        # Training state
        self.steps_done = 0
        self.ep_ret = 0.0
        self.ep_len = 0
        self.current_obs = obs_vec
    
    def _encode_obs(self, obs):
        """Encode observation to vector format."""
        if isinstance(obs, (list, tuple)):
            # Flatten tuple observation (x, d)
            return np.concatenate([np.array(x, dtype=np.float32) for x in obs])
        else:
            return np.array(obs, dtype=np.float32)
    
    def collect_rollout(self):
        """Collect a single rollout and return rollout data."""
        self.buf.reset()
        
        # Collect rollout data
        rollout_data = []
        episode_data = {'observations': [], 'actions': [], 'rewards': [], 'values': [], 'log_probs': []}
        
        while not self.buf.full:
            # Get action and value
            o_t = torch.as_tensor(self.current_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            with torch.no_grad():
                logits = self.model.actor(o_t)
                dist = torch.distributions.Categorical(logits=logits)
                a = dist.sample().item()
                logp_a = dist.log_prob(torch.as_tensor(a, device=self.device)).item()
                v = self.model.critic(o_t).item()
            
            # Take action in environment
            obs1, r, d, info = self.env.step(a)
            self.ep_ret += r
            self.ep_len += 1
            
            # Store in buffer
            self.buf.store(self.current_obs, a, logp_a, r, v, d)
            
            # Store in episode data
            episode_data['observations'].append(self.current_obs.copy())
            episode_data['actions'].append(a)
            episode_data['rewards'].append(r)
            episode_data['values'].append(v)
            episode_data['log_probs'].append(logp_a)
            
            # Update observation
            self.current_obs = self._encode_obs(obs1)
            self.steps_done += 1
            
            if d:
                obs1 = self.env.reset()
                self.current_obs = self._encode_obs(obs1)
                self.ep_ret, self.ep_len = 0.0, 0
                rollout_data.append(episode_data)
                episode_data = {'observations': [], 'actions': [], 'rewards': [], 'values': [], 'log_probs': []}
        
        return rollout_data
    
    def update_policy(self, rollout_data):
        """
        Update the policy using the collected rollout data.
        
        Args:
            rollout_data: Data from collect_rollout()
            
        Returns:
            Tuple of (policy_loss, value_loss, entropy_loss)
        """
        # Bootstrap last value
        o_last = torch.as_tensor(self.current_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            last_val = self.model.critic(o_last).item()
        
        # Compute GAE
        adv, ret = compute_gae(self.buf, last_val, self.config)
        
        # Update policy
        loss_pi, loss_v, entropy, approx_kl, clip_frac = ppo_update(
            self.model.actor, 
            self.model.critic, 
            self.opt_pi, 
            self.opt_v, 
            self.buf, 
            adv, 
            ret, 
            self.config
        )
        
        return loss_pi, loss_v, entropy 