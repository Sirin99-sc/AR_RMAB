#!/usr/bin/env python3
"""
PPO Training for AR(1) Remote Estimation
========================================

PPO training for per-arm MDPs in the AR(1) remote estimation problem.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import pickle
from pathlib import Path

from ar1_remote_estimation_env import AR1RemoteEstimationEnv, AR1SystemParams

@dataclass
class PPOConfig:
    """PPO configuration for AR(1) training."""
    gamma: float = 0.95
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    lr: float = 3e-4
    train_iters: int = 10  # Reduced for faster convergence
    minibatch_size: int = 64
    steps_per_rollout: int = 512
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

class MLPActor(nn.Module):
    """Simple MLP actor for small state space."""
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
    
    def forward(self, x):
        return self.net(x)

class MLPCritic(nn.Module):
    """Simple MLP critic for small state space."""
    
    def __init__(self, state_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, x):
        return self.net(x).squeeze(-1)

class RolloutBuffer:
    """Buffer for storing rollout data."""
    
    def __init__(self, state_dim: int, max_size: int):
        self.states = np.zeros((max_size, state_dim), dtype=np.float32)
        self.actions = np.zeros(max_size, dtype=np.int64)
        self.rewards = np.zeros(max_size, dtype=np.float32)
        self.values = np.zeros(max_size, dtype=np.float32)
        self.log_probs = np.zeros(max_size, dtype=np.float32)
        self.dones = np.zeros(max_size, dtype=np.bool_)
        
        self.ptr = 0
        self.max_size = max_size
        self.size = 0
    
    def store(self, state, action, reward, value, log_prob, done):
        """Store a transition."""
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.values[self.ptr] = value
        self.log_probs[self.ptr] = log_prob
        self.dones[self.ptr] = done
        
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)
    
    def get(self):
        """Get all stored data."""
        return (self.states[:self.size], self.actions[:self.size], 
                self.rewards[:self.size], self.values[:self.size],
                self.log_probs[:self.size], self.dones[:self.size])
    
    def clear(self):
        """Clear the buffer."""
        self.ptr = 0
        self.size = 0

class AR1PPOAgent:
    """PPO agent for AR(1) remote estimation."""
    
    def __init__(self, state_dim: int, action_dim: int, config: PPOConfig):
        self.config = config
        self.device = config.device
        
        # Networks
        self.actor = MLPActor(state_dim, action_dim).to(self.device)
        self.critic = MLPCritic(state_dim).to(self.device)
        
        # Optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=config.lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=config.lr)
        
        # Buffer
        self.buffer = RolloutBuffer(state_dim, config.steps_per_rollout)
        
        print(f"🤖 Created AR1 PPO Agent:")
        print(f"   State dim: {state_dim}")
        print(f"   Action dim: {action_dim}")
        print(f"   Device: {self.device}")
    
    def act(self, state: np.ndarray, deterministic: bool = False):
        """Select action given state."""
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            logits = self.actor(state_tensor)
            
            if deterministic:
                action = torch.argmax(logits, dim=-1).item()
                log_prob = 0.0
                value = self.critic(state_tensor).item()
            else:
                dist = torch.distributions.Categorical(logits=logits)
                action = dist.sample().item()
                log_prob = dist.log_prob(torch.tensor(action)).item()
                value = self.critic(state_tensor).item()
        
        return action, log_prob, value
    
    def compute_gae(self, rewards: np.ndarray, values: np.ndarray, dones: np.ndarray, 
                   next_value: float) -> Tuple[np.ndarray, np.ndarray]:
        """Compute GAE advantages and returns."""
        advantages = np.zeros_like(rewards)
        returns = np.zeros_like(rewards)
        
        gae = 0
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_val = next_value
                next_non_terminal = 1.0 - dones[t]
            else:
                next_val = values[t + 1]
                next_non_terminal = 1.0 - dones[t + 1]
            
            delta = rewards[t] + self.config.gamma * next_val * next_non_terminal - values[t]
            gae = delta + self.config.gamma * self.config.gae_lambda * next_non_terminal * gae
            advantages[t] = gae
        
        returns = advantages + values
        return advantages, returns
    
    def update(self, next_state: np.ndarray):
        """Update policy using collected rollout data."""
        if self.buffer.size < self.config.minibatch_size:
            return {}
        
        # Get buffer data
        states, actions, rewards, values, old_log_probs, dones = self.buffer.get()
        
        # Compute next value for GAE
        next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            next_value = self.critic(next_state_tensor).item()
        
        # Compute advantages and returns
        advantages, returns = self.compute_gae(rewards, values, dones, next_value)
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Convert to tensors
        states_tensor = torch.FloatTensor(states).to(self.device)
        actions_tensor = torch.LongTensor(actions).to(self.device)
        old_log_probs_tensor = torch.FloatTensor(old_log_probs).to(self.device)
        advantages_tensor = torch.FloatTensor(advantages).to(self.device)
        returns_tensor = torch.FloatTensor(returns).to(self.device)
        
        # Training statistics
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        n_updates = 0
        
        # Multiple epochs of updates
        for _ in range(self.config.train_iters):
            # Shuffle data
            indices = torch.randperm(len(states))
            
            # Mini-batch updates
            for start in range(0, len(states), self.config.minibatch_size):
                end = start + self.config.minibatch_size
                batch_indices = indices[start:end]
                
                # Get batch
                batch_states = states_tensor[batch_indices]
                batch_actions = actions_tensor[batch_indices]
                batch_old_log_probs = old_log_probs_tensor[batch_indices]
                batch_advantages = advantages_tensor[batch_indices]
                batch_returns = returns_tensor[batch_indices]
                
                # Forward pass
                logits = self.actor(batch_states)
                values_pred = self.critic(batch_states)
                
                # Policy loss
                dist = torch.distributions.Categorical(logits=logits)
                log_probs = dist.log_prob(batch_actions)
                entropy = dist.entropy().mean()
                
                ratio = torch.exp(log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.config.clip_ratio, 1 + self.config.clip_ratio) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Value loss
                value_loss = nn.MSELoss()(values_pred, batch_returns)
                
                # Total loss
                total_loss = policy_loss + self.config.value_coef * value_loss - self.config.entropy_coef * entropy
                
                # Update actor
                self.actor_optimizer.zero_grad()
                policy_loss.backward(retain_graph=True)
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.config.max_grad_norm)
                self.actor_optimizer.step()
                
                # Update critic
                self.critic_optimizer.zero_grad()
                value_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.config.max_grad_norm)
                self.critic_optimizer.step()
                
                # Statistics
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.item()
                n_updates += 1
        
        # Clear buffer
        self.buffer.clear()
        
        return {
            'policy_loss': total_policy_loss / n_updates,
            'value_loss': total_value_loss / n_updates,
            'entropy': total_entropy / n_updates,
            'mean_return': returns.mean(),
            'mean_advantage': advantages.mean()
        }
    
    def extract_q_table(self, env: AR1RemoteEstimationEnv, gamma: float = 0.95) -> Dict:
        """Extract Q-table from trained policy."""
        states = list(range(1, env.params.d_max + 1))
        q_values = []
        optimal_actions = []
        state_values = []
        
        for d in states:
            state = np.array([d], dtype=np.float32)
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                # Get action logits and value
                logits = self.actor(state_tensor)
                value = self.critic(state_tensor).item()
                
                # Compute Q-values using logits (approximate)
                action_probs = torch.softmax(logits, dim=-1)
                q_vals = []
                
                for a in range(len(env.action_space)):
                    # Q(s,a) ≈ V(s) + log π(a|s) (rough approximation)
                    q_val = value + torch.log(action_probs[0, a] + 1e-8).item()
                    q_vals.append(q_val)
                
                optimal_action = torch.argmax(logits, dim=-1).item()
            
            q_values.append(q_vals)
            optimal_actions.append(optimal_action)
            state_values.append(value)
        
        return {
            'states': states,
            'q_values': q_values,
            'optimal_actions': optimal_actions,
            'state_values': state_values,
            'action_space': env.action_space,
            'lambda_value': env.lambda_penalty,
            'arm_id': env.arm_id
        }

def train_ar1_ppo(
    arm_id: int,
    lambda_penalty: float,
    params: AR1SystemParams,
    config: PPOConfig,
    num_episodes: int = 100
) -> Tuple[AR1PPOAgent, Dict]:
    """
    Train PPO agent for AR(1) remote estimation.
    
    Args:
        arm_id: Arm identifier
        lambda_penalty: Lambda penalty for bandwidth cost
        params: System parameters
        config: PPO configuration
        num_episodes: Number of training episodes
        
    Returns:
        Trained agent and training history
    """
    print(f"🏋️ Training PPO for Arm {arm_id} with λ={lambda_penalty:.6f}")
    
    # Create environment
    env = AR1RemoteEstimationEnv(arm_id=arm_id, params=params, lambda_penalty=lambda_penalty)
    
    # Create agent
    agent = AR1PPOAgent(
        state_dim=env.get_state_dim(),
        action_dim=env.action_space_n,
        config=config
    )
    
    # Training history
    history = {
        'episode_rewards': [],
        'episode_lengths': [],
        'policy_losses': [],
        'value_losses': [],
        'entropies': [],
        'mean_returns': []
    }
    
    # Training loop
    for episode in range(num_episodes):
        state = env.reset()
        episode_reward = 0
        episode_length = 0
        
        # Collect rollout
        for step in range(config.steps_per_rollout):
            action, log_prob, value = agent.act(state)
            next_state, reward, done, info = env.step(action)
            
            # Store transition
            agent.buffer.store(state, action, reward, value, log_prob, done)
            
            episode_reward += reward
            episode_length += 1
            state = next_state
            
            if done:
                break
        
        # Update policy
        update_stats = agent.update(state)
        
        # Store episode statistics
        history['episode_rewards'].append(episode_reward)
        history['episode_lengths'].append(episode_length)
        
        if update_stats:
            history['policy_losses'].append(update_stats['policy_loss'])
            history['value_losses'].append(update_stats['value_loss'])
            history['entropies'].append(update_stats['entropy'])
            history['mean_returns'].append(update_stats['mean_return'])
        
        # Print progress every 5 episodes for more frequent updates
        if episode % 5 == 0:
            recent_rewards = history['episode_rewards'][-5:] if len(history['episode_rewards']) >= 5 else history['episode_rewards']
            avg_reward = np.mean(recent_rewards)
            print(f"   Episode {episode}: Avg Reward = {avg_reward:.3f}")
    
    print(f"✅ Training complete for Arm {arm_id}")
    final_avg_reward = np.mean(history['episode_rewards'][-10:]) if len(history['episode_rewards']) >= 10 else np.mean(history['episode_rewards'])
    print(f"   Final avg reward: {final_avg_reward:.3f}")
    
    # Add training summary to history
    training_summary = {
        'final_reward': final_avg_reward,
        'episodes': num_episodes,
        'total_rewards': history['episode_rewards'],
        'final_policy_loss': history['policy_losses'][-1] if history['policy_losses'] else 0,
        'final_value_loss': history['value_losses'][-1] if history['value_losses'] else 0
    }
    
    return agent, training_summary

def test_ar1_ppo():
    """Test AR(1) PPO training."""
    print("Testing AR(1) PPO Training...")
    
    # System parameters
    params = AR1SystemParams(
        a=0.9,
        Q=1.0,
        d_max=10,
        R=[2.0, 0.5],
        p=[0.7, 0.9]
    )
    
    # PPO configuration
    config = PPOConfig(
        gamma=0.95,
        lr=1e-3,
        train_iters=5,
        steps_per_rollout=256,
        minibatch_size=32
    )
    
    # Train agent
    agent, history = train_ar1_ppo(
        arm_id=0,
        lambda_penalty=0.1,
        params=params,
        config=config,
        num_episodes=50
    )
    
    # Test trained agent
    env = AR1RemoteEstimationEnv(arm_id=0, params=params, lambda_penalty=0.1)
    
    print("\nTesting trained agent...")
    state = env.reset()
    total_reward = 0
    
    for step in range(20):
        action, _, _ = agent.act(state, deterministic=True)
        next_state, reward, done, info = env.step(action)
        total_reward += reward
        
        print(f"AoI={info['aoi']}, action={action}, reward={reward:.3f}")
        
        state = next_state
        if done:
            break
    
    print(f"Total reward: {total_reward:.3f}")
    
    # Extract Q-table
    q_table = agent.extract_q_table(env)
    print(f"Q-table extracted: {len(q_table['states'])} states")

if __name__ == "__main__":
    test_ar1_ppo()
