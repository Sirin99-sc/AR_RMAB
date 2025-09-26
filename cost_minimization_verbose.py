#!/usr/bin/env python3
"""
Cost Minimization AR(1) System - Verbose Output
===============================================

Runs PPO for all per-arm MDPs with cost minimization objective.
Shows detailed lambda convergence, costs, Q-values, and parameters.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
import time
import torch
import torch.nn as nn
import torch.optim as optim
from dataclasses import dataclass
from typing import List, Dict, Tuple

# Import existing modules
from ar1_remote_estimation_env import AR1RemoteEstimationEnv, AR1SystemParams
from ar1_ppo_training import PPOConfig, MLPActor, MLPCritic

@dataclass
class CostMinimizationConfig:
    """Configuration for cost minimization lambda optimization."""
    lambda_init: float = 0.6  # Start high for cost minimization
    lambda_lr: float = 0.08
    max_iterations: int = 12
    tolerance: float = 0.15
    budget_per_arm: float = 1.0
    ppo_episodes_per_iteration: int = 20
    evaluation_episodes: int = 8
    # ADAM parameters
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8

class CostMinimizationEnvironment:
    """Environment for cost minimization."""
    
    def __init__(self, arm_id: int, params: AR1SystemParams, lambda_penalty: float):
        self.arm_id = arm_id
        self.params = params
        self.lambda_penalty = lambda_penalty
        self.current_aoi = 1
        
        # Action mapping: 0=idle, 1=sensor_k4, 2=sensor_k8
        self.action_to_sensor = {1: 0, 2: 1}  # Map to sensor indices
        self.action_costs = {0: 0, 1: 1, 2: 2}
    
    def _compute_prior_mse(self, d: int) -> float:
        """Compute prior MSE P^-(d)."""
        if abs(self.params.a) >= 1:
            return float('inf')
        
        a_2d = self.params.a ** (2 * d)
        numerator = a_2d * self.params.P_reset + self.params.Q * (1 - a_2d)
        denominator = 1 - self.params.a ** 2
        return numerator / denominator
    
    def _compute_expected_mse(self, d: int, action: int) -> float:
        """Compute expected MSE after taking action."""
        prior_mse = self._compute_prior_mse(d)
        
        if action == 0:
            # Idle: no update, MSE remains at prior
            return prior_mse
        else:
            # Use sensor: probabilistic update
            sensor_k = self.action_to_sensor[action]
            p_k = self.params.p[sensor_k]
            R_k = self.params.R[sensor_k]
            
            # Posterior MSE after successful update
            posterior_mse = (prior_mse * R_k) / (prior_mse + R_k)
            
            # Expected MSE = p_k * posterior + (1-p_k) * prior
            return p_k * posterior_mse + (1 - p_k) * prior_mse
    
    def get_cost(self, d: int, action: int) -> float:
        """Get cost for state-action pair: c(s,a) = E[MSE] + λ * b(a)."""
        expected_mse = self._compute_expected_mse(d, action)
        bandwidth_cost = self.action_costs[action]
        return expected_mse + self.lambda_penalty * bandwidth_cost
    
    def reset(self):
        """Reset environment."""
        self.current_aoi = 1
        return np.array([self.current_aoi], dtype=np.float32)
    
    def step(self, action_idx: int):
        """Take step with cost minimization reward (negative cost)."""
        current_d = self.current_aoi
        
        # Compute cost (to be minimized)
        cost = self.get_cost(current_d, action_idx)
        
        # Reward is negative cost for maximization algorithms like PPO
        reward = -cost
        
        # Update AoI based on action success
        if action_idx == 0:
            # Idle: AoI increases
            self.current_aoi = min(self.current_aoi + 1, self.params.d_max)
            success = False
        else:
            # Use sensor
            sensor_k = self.action_to_sensor[action_idx]
            p_k = self.params.p[sensor_k]
            success = np.random.random() < p_k
            
            if success:
                self.current_aoi = 1  # Reset AoI
            else:
                self.current_aoi = min(self.current_aoi + 1, self.params.d_max)
        
        next_state = np.array([self.current_aoi], dtype=np.float32)
        done = False
        
        info = {
            'success': success,
            'cost': cost,
            'expected_mse': self._compute_expected_mse(current_d, action_idx),
            'bandwidth_cost': self.action_costs[action_idx],
            'prior_aoi': current_d
        }
        
        return next_state, reward, done, info
    
    def get_state_dim(self):
        return 1
    
    def get_action_space_n(self):
        return 3

def train_cost_minimization_ppo_simple(arm_id: int, lambda_penalty: float, params: AR1SystemParams, 
                                      config: PPOConfig, num_episodes: int) -> Tuple:
    """Simplified PPO training for cost minimization."""
    print(f"🏋️ Training Cost Minimization PPO for Arm {arm_id} with λ={lambda_penalty:.6f}")
    
    # Create environment
    env = CostMinimizationEnvironment(arm_id, params, lambda_penalty)
    
    print(f"🎯 Environment Details:")
    print(f"   Arm ID: {arm_id}")
    print(f"   Max AoI: {params.d_max}")
    print(f"   Sensors: R={params.R}, p={params.p}")
    print(f"   Lambda penalty: {lambda_penalty:.6f}")
    
    # Create simple networks
    state_dim = 1
    action_dim = 3
    
    actor = MLPActor(state_dim, action_dim)
    critic = MLPCritic(state_dim)
    
    print(f"🤖 PPO Agent:")
    print(f"   State dim: {state_dim}")
    print(f"   Action dim: {action_dim}")
    
    # Optimizers
    actor_optimizer = optim.Adam(actor.parameters(), lr=config.lr)
    critic_optimizer = optim.Adam(critic.parameters(), lr=config.lr)
    
    # Training history
    episode_rewards = []
    episode_costs = []
    
    # Simple training loop
    for episode in range(num_episodes):
        state = env.reset()
        episode_reward = 0
        episode_cost = 0
        
        # Collect trajectory
        states, actions, rewards, log_probs, values = [], [], [], [], []
        
        for step in range(50):  # Max steps per episode
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            
            # Get action
            with torch.no_grad():
                action_logits = actor(state_tensor)
                action_probs = torch.softmax(action_logits, dim=-1)
                value = critic(state_tensor)
                
            action_dist = torch.distributions.Categorical(action_probs)
            action = action_dist.sample()
            log_prob = action_dist.log_prob(action)
            
            # Take step
            next_state, reward, done, info = env.step(action.item())
            
            # Store transition
            states.append(state)
            actions.append(action.item())
            rewards.append(reward)
            log_probs.append(log_prob)
            values.append(value.squeeze())
            
            episode_reward += reward
            episode_cost += info['cost']
            
            state = next_state
            
            if step >= 30:  # Shorter episodes for faster training
                break
        
        episode_rewards.append(episode_reward)
        episode_costs.append(episode_cost)
        
        # Simple PPO Update
        if len(states) > 5:  # Minimum trajectory length
            # Convert to tensors
            states_tensor = torch.FloatTensor(np.array(states))
            actions_tensor = torch.LongTensor(actions)
            old_log_probs_tensor = torch.stack(log_probs)
            
            # Compute returns
            returns = []
            R = 0
            for r in reversed(rewards):
                R = r + config.gamma * R
                returns.insert(0, R)
            returns_tensor = torch.FloatTensor(returns)
            
            # Normalize returns
            if returns_tensor.std() > 1e-8:
                returns_tensor = (returns_tensor - returns_tensor.mean()) / returns_tensor.std()
            
            # PPO update
            for _ in range(2):  # Simplified update
                # Actor loss
                action_logits = actor(states_tensor)
                action_probs = torch.softmax(action_logits, dim=-1)
                dist = torch.distributions.Categorical(action_probs)
                new_log_probs = dist.log_prob(actions_tensor)
                
                ratio = torch.exp(new_log_probs - old_log_probs_tensor.detach())
                
                values_pred = critic(states_tensor).squeeze()
                advantages = returns_tensor - values_pred.detach()
                
                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 1.0 - config.clip_ratio, 1.0 + config.clip_ratio) * advantages
                actor_loss = -torch.min(surr1, surr2).mean()
                
                # Critic loss
                critic_loss = nn.MSELoss()(values_pred, returns_tensor)
                
                # Update networks
                actor_optimizer.zero_grad()
                actor_loss.backward()
                actor_optimizer.step()
                
                critic_optimizer.zero_grad()
                critic_loss.backward()
                critic_optimizer.step()
        
        # Progress output
        if episode % 4 == 0:
            recent_rewards = episode_rewards[-4:] if len(episode_rewards) >= 4 else episode_rewards
            recent_costs = episode_costs[-4:] if len(episode_costs) >= 4 else episode_costs
            avg_reward = np.mean(recent_rewards)
            avg_cost = np.mean(recent_costs)
            print(f"   Episode {episode:2d}: Reward = {avg_reward:7.3f}, Cost = {avg_cost:6.3f}")
    
    # Final statistics
    final_avg_reward = np.mean(episode_rewards[-5:]) if len(episode_rewards) >= 5 else np.mean(episode_rewards)
    final_avg_cost = np.mean(episode_costs[-5:]) if len(episode_costs) >= 5 else np.mean(episode_costs)
    
    print(f"✅ Training complete for Arm {arm_id}")
    print(f"   Final avg reward: {final_avg_reward:.3f}")
    print(f"   Final avg cost: {final_avg_cost:.3f}")
    print()
    
    return (actor, critic), {
        'final_reward': final_avg_reward,
        'final_cost': final_avg_cost,
        'episodes': num_episodes,
        'episode_rewards': episode_rewards,
        'episode_costs': episode_costs
    }

def evaluate_agent_and_extract_q_values(agent_tuple, arm_id: int, params: AR1SystemParams, 
                                       lambda_penalty: float, num_episodes: int = 5) -> Dict:
    """Evaluate agent and extract Q-values."""
    actor, critic = agent_tuple
    env = CostMinimizationEnvironment(arm_id, params, lambda_penalty)
    
    print(f"   🔍 Evaluating Arm {arm_id}:")
    
    total_reward = 0
    total_cost = 0
    total_usage = 0
    episode_count = 0
    
    # Extract Q-values for each AoI state
    q_values = {}
    
    # Compute theoretical Q-values (negative costs)
    for aoi in range(1, params.d_max + 1):
        q_vals = []
        costs = []
        for action in [0, 1, 2]:
            cost = env.get_cost(aoi, action)
            q_value = -cost  # Q-value is negative cost
            q_vals.append(q_value)
            costs.append(cost)
        
        q_values[aoi] = {
            'q_values': q_vals,
            'costs': costs,
            'optimal_action': np.argmin(costs)
        }
    
    # Run evaluation episodes
    for episode in range(num_episodes):
        state = env.reset()
        episode_reward = 0
        episode_cost = 0
        episode_usage = 0
        
        for step in range(30):
            # Use trained actor to select action
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            with torch.no_grad():
                action_logits = actor(state_tensor)
                action_probs = torch.softmax(action_logits, dim=-1)
            action = torch.argmax(action_probs).item()
            
            next_state, reward, done, info = env.step(action)
            
            episode_reward += reward
            episode_cost += info['cost']
            episode_usage += info['bandwidth_cost']
            
            state = next_state
            
            if step >= 20:
                break
        
        total_reward += episode_reward
        total_cost += episode_cost
        total_usage += episode_usage
        episode_count += 1
    
    avg_reward = total_reward / episode_count
    avg_cost = total_cost / episode_count
    avg_usage = total_usage / episode_count
    
    print(f"      Avg reward: {avg_reward:7.3f}")
    print(f"      Avg cost: {avg_cost:6.3f}")
    print(f"      Avg usage: {avg_usage:6.3f}")
    
    # Print Q-values and costs
    print(f"      Q-values and Costs by AoI:")
    for aoi in sorted(q_values.keys())[:8]:  # Show first 8 AoI states
        data = q_values[aoi]
        q_vals = data['q_values']
        costs = data['costs']
        opt_action = data['optimal_action']
        print(f"        AoI {aoi:2d}: Q=[{q_vals[0]:6.2f},{q_vals[1]:6.2f},{q_vals[2]:6.2f}], "
              f"Cost=[{costs[0]:5.2f},{costs[1]:5.2f},{costs[2]:5.2f}], Opt={opt_action}")
    
    return {
        'avg_reward': avg_reward,
        'avg_cost': avg_cost,
        'avg_usage': avg_usage,
        'q_values': q_values
    }

def run_cost_minimization_system():
    """Run the complete cost minimization system."""
    print("🚀 COST MINIMIZATION AR(1) SYSTEM - VERBOSE OUTPUT")
    print("=" * 80)
    
    # System parameters
    n_arms = 3
    system_params = AR1SystemParams(
        a=0.9,
        Q=1.0,
        d_max=12,  # More AoI values for better convergence observation
        R=[2.0, 0.5],
        p=[0.7, 0.9],
        P_reset=0.1
    )
    
    budget_total = 3.0
    
    print(f"📋 System Configuration:")
    print(f"   Number of arms: {n_arms}")
    print(f"   AR coefficient: {system_params.a}")
    print(f"   Process noise Q: {system_params.Q}")
    print(f"   Max AoI: {system_params.d_max}")
    print(f"   Sensor parameters: R={system_params.R}, p={system_params.p}")
    print(f"   Total budget: {budget_total}")
    print()
    
    # Configuration
    ppo_config = PPOConfig(
        gamma=0.95,
        lr=5e-4,
        train_iters=3,
        steps_per_rollout=100,
        minibatch_size=32,
        clip_ratio=0.2
    )
    
    cost_config = CostMinimizationConfig(
        lambda_init=1.0,    # Start higher to encourage budget constraint
        lambda_lr=0.1,      # Higher learning rate for faster convergence
        max_iterations=12,  # Fewer iterations since it should converge faster
        tolerance=0.1,      # Tighter tolerance
        budget_per_arm=budget_total / n_arms,
        ppo_episodes_per_iteration=15,  # Fewer episodes for faster execution
        evaluation_episodes=5
    )
    
    print("🔍 LAMBDA OPTIMIZATION PROCESS:")
    print("-" * 60)
    
    # Initialize lambda optimization
    lambda_val = cost_config.lambda_init
    target_budget = cost_config.budget_per_arm
    
    # ADAM state
    m, v, t = 0.0, 0.0, 0
    
    # History
    history = {
        'lambda_history': [],
        'usage_history': [],
        'cost_history': [],
        'gap_history': []
    }
    
    print(f"🎯 Starting Lambda Optimization:")
    print(f"   Initial λ: {lambda_val:.6f}")
    print(f"   Target usage per arm: {target_budget:.1f}")
    print(f"   Learning rate: {cost_config.lambda_lr}")
    print()
    
    print(f"{'Iter':>4} {'Lambda':>10} {'Usage':>8} {'Gap':>8} {'Cost':>8} {'Status':>10}")
    print("-" * 60)
    
    for iteration in range(cost_config.max_iterations):
        print(f"\n🔄 ITERATION {iteration}")
        print("=" * 40)
        
        # Train agents for all arms
        agents = []
        arm_results = []
        
        for arm_id in range(n_arms):
            print(f"\n   Training Arm {arm_id} with λ={lambda_val:.6f}")
            print(f"   🎯 Environment: AoI_max={system_params.d_max}, Sensors R={system_params.R}, p={system_params.p}")
            
            agent, training_info = train_cost_minimization_ppo_simple(
                arm_id=arm_id,
                lambda_penalty=lambda_val,
                params=system_params,
                config=ppo_config,
                num_episodes=cost_config.ppo_episodes_per_iteration
            )
            
            agents.append(agent)
            
            # Evaluate agent
            eval_results = evaluate_agent_and_extract_q_values(
                agent, arm_id, system_params, lambda_val, cost_config.evaluation_episodes
            )
            arm_results.append(eval_results)
        
        # Compute system-wide metrics
        total_usage = sum(result['avg_usage'] for result in arm_results)
        total_cost = sum(result['avg_cost'] for result in arm_results)
        
        avg_usage = total_usage / n_arms
        avg_cost = total_cost / n_arms
        budget_gap = avg_usage - target_budget
        
        # Store history
        history['lambda_history'].append(lambda_val)
        history['usage_history'].append(avg_usage)
        history['cost_history'].append(avg_cost)
        history['gap_history'].append(budget_gap)
        
        # Print iteration summary
        status = "CONVERGED" if abs(budget_gap) < cost_config.tolerance else "TRAINING"
        print(f"\n📊 ITERATION {iteration} SUMMARY:")
        print(f"   Lambda: {lambda_val:.6f}")
        print(f"   Average usage per arm: {avg_usage:.3f}")
        print(f"   Average cost per arm: {avg_cost:.3f}")
        print(f"   Budget gap: {budget_gap:+.3f}")
        print(f"   Status: {status}")
        
        # Update table
        print(f"{iteration:4d} {lambda_val:10.6f} {avg_usage:8.3f} {budget_gap:8.3f} {avg_cost:8.3f} {status:>10}")
        
        # Check convergence
        if abs(budget_gap) < cost_config.tolerance:
            print(f"\n✅ CONVERGED at λ* = {lambda_val:.6f}")
            break
        
        # Update lambda using ADAM (OPPOSITE direction for cost minimization)
        t += 1
        gradient = -budget_gap  # Negative for cost minimization
        
        m = cost_config.adam_beta1 * m + (1 - cost_config.adam_beta1) * gradient
        v = cost_config.adam_beta2 * v + (1 - cost_config.adam_beta2) * gradient**2
        
        m_hat = m / (1 - cost_config.adam_beta1**t)
        v_hat = v / (1 - cost_config.adam_beta2**t)
        
        update = cost_config.lambda_lr * m_hat / (np.sqrt(v_hat) + cost_config.adam_epsilon)
        lambda_val += update
        # Allow lambda to increase - remove artificial lower bound
        lambda_val = max(0.01, lambda_val)  # Small minimum to avoid numerical issues
        
        print(f"   Lambda update: {update:+.6f} → λ = {lambda_val:.6f}")
    
    print(f"\n🎯 FINAL RESULTS:")
    print(f"   Optimal λ*: {lambda_val:.6f}")
    print(f"   Final usage: {history['usage_history'][-1]:.3f}")
    print(f"   Final cost: {history['cost_history'][-1]:.3f}")
    
    # Create plots
    create_plots(history, lambda_val)
    
    return history, lambda_val

def create_plots(history: Dict, optimal_lambda: float):
    """Create convergence plots."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    iterations = range(len(history['lambda_history']))
    
    # Plot 1: Lambda Convergence
    axes[0, 0].plot(iterations, history['lambda_history'], 'b-o', linewidth=2, markersize=6)
    axes[0, 0].axhline(y=optimal_lambda, color='r', linestyle='--', label=f'λ*={optimal_lambda:.4f}')
    axes[0, 0].set_xlabel('Iteration')
    axes[0, 0].set_ylabel('Lambda (λ)')
    axes[0, 0].set_title('Lambda Convergence')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Usage vs Budget
    axes[0, 1].plot(iterations, history['usage_history'], 'g-s', linewidth=2, markersize=6, label='Usage')
    axes[0, 1].axhline(y=1.0, color='r', linestyle='--', label='Target=1.0')
    axes[0, 1].set_xlabel('Iteration')
    axes[0, 1].set_ylabel('Average Usage per Arm')
    axes[0, 1].set_title('Usage Convergence')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Cost Evolution
    axes[1, 0].plot(iterations, history['cost_history'], 'r-^', linewidth=2, markersize=6)
    axes[1, 0].set_xlabel('Iteration')
    axes[1, 0].set_ylabel('Average Cost')
    axes[1, 0].set_title('Cost Evolution')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Budget Gap
    axes[1, 1].plot(iterations, history['gap_history'], 'purple', linewidth=2, marker='d', markersize=6)
    axes[1, 1].axhline(y=0, color='k', linestyle='-', alpha=0.3)
    axes[1, 1].set_xlabel('Iteration')
    axes[1, 1].set_ylabel('Budget Gap')
    axes[1, 1].set_title('Budget Gap Convergence')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.suptitle('Cost Minimization Lambda Convergence', fontsize=14)
    plt.tight_layout()
    
    plt.savefig('cost_minimization_convergence.png', dpi=300, bbox_inches='tight')
    print(f"\n📊 Convergence plots saved: cost_minimization_convergence.png")
    
    plt.show()

if __name__ == "__main__":
    start_time = time.time()
    history, optimal_lambda = run_cost_minimization_system()
    end_time = time.time()
    
    print(f"\n⏱️ Total execution time: {end_time - start_time:.1f} seconds")
    print("🎯 Cost minimization system complete!")
