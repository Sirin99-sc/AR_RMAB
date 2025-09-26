#!/usr/bin/env python3
"""
Complete Cost Minimization AR(1) System
=======================================

Runs PPO for all per-arm MDPs with cost minimization objective.
Shows detailed lambda convergence, costs, Q-values, and parameters.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
import time
import pickle
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional

# Import existing modules
from ar1_remote_estimation_env import AR1RemoteEstimationEnv, AR1SystemParams
from ar1_ppo_training import PPOConfig, train_ar1_ppo

@dataclass
class CostMinimizationConfig:
    """Configuration for cost minimization lambda optimization."""
    lambda_init: float = 1.0  # Start high for cost minimization
    lambda_lr: float = 0.03
    max_iterations: int = 20
    tolerance: float = 0.05
    budget_per_arm: float = 1.0
    ppo_episodes_per_iteration: int = 30
    evaluation_episodes: int = 10
    # ADAM parameters
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8

class CostMinimizationAR1Environment:
    """AR(1) Environment modified for cost minimization."""
    
    def __init__(self, arm_id: int, params: AR1SystemParams, lambda_penalty: float):
        self.arm_id = arm_id
        self.params = params
        self.lambda_penalty = lambda_penalty
        self.current_aoi = 1
        
        # Action mapping: 0=idle, 1=sensor_k4, 2=sensor_k8
        self.action_to_sensor = {1: 0, 2: 1}  # Map to sensor indices
        self.action_costs = {0: 0, 1: 1, 2: 2}
        
        print(f"🎯 Initialized Cost Minimization AR(1) Environment:")
        print(f"   Arm ID: {arm_id}")
        print(f"   AR coefficient a: {params.a}")
        print(f"   Process noise Q: {params.Q}")
        print(f"   Sensor noises R: {params.R}")
        print(f"   Success probs p: {params.p}")
        print(f"   Max AoI: {params.d_max}")
        print(f"   Lambda penalty: {lambda_penalty}")
    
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

def train_cost_minimization_ppo(arm_id: int, lambda_penalty: float, params: AR1SystemParams, 
                               config: PPOConfig, num_episodes: int) -> Tuple:
    """Train PPO agent for cost minimization."""
    print(f"🏋️ Training Cost Minimization PPO for Arm {arm_id} with λ={lambda_penalty:.6f}")
    
    # Create cost minimization environment
    env = CostMinimizationAR1Environment(arm_id, params, lambda_penalty)
    
    # Import PPO components
    from ar1_ppo_training import MLPActor, MLPCritic, PPODispatcherModel
    import torch
    import torch.nn as nn
    import torch.optim as optim
    
    # Create networks
    state_dim = env.get_state_dim()
    action_dim = env.get_action_space_n()
    
    actor = MLPActor(state_dim, action_dim)
    critic = MLPCritic(state_dim)
    
    print(f"🤖 Created Cost Minimization PPO Agent:")
    print(f"   State dim: {state_dim}")
    print(f"   Action dim: {action_dim}")
    print(f"   Device: cpu")
    
    # Optimizers
    actor_optimizer = optim.Adam(actor.parameters(), lr=config.lr)
    critic_optimizer = optim.Adam(critic.parameters(), lr=config.lr)
    
    # Training history
    episode_rewards = []
    episode_costs = []
    policy_losses = []
    value_losses = []
    
    def encode_state(aoi):
        return np.array([aoi], dtype=np.float32)
    
    # Training loop
    for episode in range(num_episodes):
        state = env.reset()
        episode_reward = 0
        episode_cost = 0
        episode_steps = 0
        
        # Collect trajectory
        states, actions, rewards, log_probs, values = [], [], [], [], []
        
        for step in range(100):  # Max steps per episode
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            
            # Get action
            with torch.no_grad():
                action_probs = actor(state_tensor)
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
            episode_steps += 1
            
            state = next_state
            
            if episode_steps >= 50:  # Limit episode length
                break
        
        episode_rewards.append(episode_reward)
        episode_costs.append(episode_cost)
        
        # PPO Update (simplified)
        if len(states) > 0:
            # Convert to tensors
            states_tensor = torch.FloatTensor(np.array(states))
            actions_tensor = torch.LongTensor(actions)
            rewards_tensor = torch.FloatTensor(rewards)
            old_log_probs_tensor = torch.stack(log_probs)
            
            # Compute returns
            returns = []
            R = 0
            for r in reversed(rewards):
                R = r + config.gamma * R
                returns.insert(0, R)
            returns_tensor = torch.FloatTensor(returns)
            
            # Normalize returns
            returns_tensor = (returns_tensor - returns_tensor.mean()) / (returns_tensor.std() + 1e-8)
            
            # PPO update
            for _ in range(config.train_iters):
                # Actor loss
                action_probs = actor(states_tensor)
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
                
                policy_losses.append(actor_loss.item())
                value_losses.append(critic_loss.item())
        
        # Progress output
        if episode % 5 == 0:
            recent_rewards = episode_rewards[-5:] if len(episode_rewards) >= 5 else episode_rewards
            recent_costs = episode_costs[-5:] if len(episode_costs) >= 5 else episode_costs
            avg_reward = np.mean(recent_rewards)
            avg_cost = np.mean(recent_costs)
            print(f"   Episode {episode}: Avg Reward = {avg_reward:.3f}, Avg Cost = {avg_cost:.3f}")
    
    # Final statistics
    final_avg_reward = np.mean(episode_rewards[-10:]) if len(episode_rewards) >= 10 else np.mean(episode_rewards)
    final_avg_cost = np.mean(episode_costs[-10:]) if len(episode_costs) >= 10 else np.mean(episode_costs)
    
    print(f"✅ Training complete for Arm {arm_id}")
    print(f"   Final avg reward: {final_avg_reward:.3f}")
    print(f"   Final avg cost: {final_avg_cost:.3f}")
    
    # Create agent wrapper
    agent = PPODispatcherModel(actor, critic)
    
    training_summary = {
        'final_reward': final_avg_reward,
        'final_cost': final_avg_cost,
        'episodes': num_episodes,
        'episode_rewards': episode_rewards,
        'episode_costs': episode_costs,
        'policy_losses': policy_losses,
        'value_losses': value_losses
    }
    
    return agent, training_summary

class CostMinimizationLambdaOptimizer:
    """Lambda optimizer for cost minimization."""
    
    def __init__(self, n_arms: int, system_params: AR1SystemParams, 
                 ppo_config: PPOConfig, lambda_config: CostMinimizationConfig, save_dir: str):
        self.n_arms = n_arms
        self.system_params = system_params
        self.ppo_config = ppo_config
        self.lambda_config = lambda_config
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # ADAM optimizer state for lambda
        self.lambda_val = lambda_config.lambda_init
        self.m = 0.0  # First moment
        self.v = 0.0  # Second moment
        self.t = 0    # Time step
        
        # History tracking
        self.history = {
            'lambda_history': [],
            'usage_history': [],
            'gap_history': [],
            'reward_history': [],
            'cost_history': [],
            'arm_rewards': [[] for _ in range(n_arms)],
            'arm_costs': [[] for _ in range(n_arms)]
        }
        
        print(f"🎯 Initialized Cost Minimization Lambda Optimizer:")
        print(f"   Number of arms: {n_arms}")
        print(f"   Budget per arm: {lambda_config.budget_per_arm}")
        print(f"   Lambda learning rate: {lambda_config.lambda_lr}")
        print(f"   Max iterations: {lambda_config.max_iterations}")
        print(f"   Tolerance: {lambda_config.tolerance}")
        print(f"   Initial lambda: {lambda_config.lambda_init}")
        print(f"   Save directory: {save_dir}")
    
    def train_agents_for_lambda(self, lambda_value: float) -> List:
        """Train PPO agents for all arms with given lambda value."""
        agents = []
        
        for arm_id in range(self.n_arms):
            print(f"   Training Arm {arm_id} with λ={lambda_value:.6f}")
            
            # Show environment parameters
            print(f"   🎯 Environment: AoI_max={self.system_params.d_max}, Sensors R={self.system_params.R}, p={self.system_params.p}")
            
            agent, training_info = train_cost_minimization_ppo(
                arm_id=arm_id,
                lambda_penalty=lambda_value,
                params=self.system_params,
                config=self.ppo_config,
                num_episodes=self.lambda_config.ppo_episodes_per_iteration
            )
            
            print(f"   ✅ Arm {arm_id} training complete:")
            print(f"      Final reward: {training_info.get('final_reward', 'N/A'):.3f}")
            print(f"      Final cost: {training_info.get('final_cost', 'N/A'):.3f}")
            print(f"      Episodes: {training_info.get('episodes', 'N/A')}")
            print()
            
            agents.append(agent)
            
            # Store arm-specific history
            self.history['arm_rewards'][arm_id].append(training_info.get('final_reward', 0))
            self.history['arm_costs'][arm_id].append(training_info.get('final_cost', 0))
        
        return agents
    
    def evaluate_arm_performance(self, agent, arm_id: int, lambda_value: float) -> Dict:
        """Evaluate single arm performance and extract Q-values."""
        print(f"   🔍 Evaluating Arm {arm_id} performance...")
        
        env = CostMinimizationAR1Environment(arm_id, self.system_params, lambda_value)
        
        total_reward = 0
        total_cost = 0
        total_usage = 0
        episode_count = 0
        
        # Q-value extraction
        q_values = {}
        
        for episode in range(self.lambda_config.evaluation_episodes):
            state = env.reset()
            episode_reward = 0
            episode_cost = 0
            episode_usage = 0
            
            for step in range(50):
                # Get Q-values for current state
                aoi = int(state[0])
                if aoi not in q_values:
                    q_values[aoi] = []
                
                # Compute Q-values for all actions
                state_q_values = []
                for action in [0, 1, 2]:
                    cost = env.get_cost(aoi, action)
                    q_value = -cost  # Q-value is negative cost
                    state_q_values.append(q_value)
                
                q_values[aoi] = state_q_values
                
                # Take action using agent
                import torch
                state_tensor = torch.FloatTensor(state).unsqueeze(0)
                with torch.no_grad():
                    action_probs = agent.actor(state_tensor)
                action = torch.argmax(action_probs).item()
                
                next_state, reward, done, info = env.step(action)
                
                episode_reward += reward
                episode_cost += info['cost']
                episode_usage += info['bandwidth_cost']
                
                state = next_state
                
                if step >= 25:  # Limit evaluation length
                    break
            
            total_reward += episode_reward
            total_cost += episode_cost
            total_usage += episode_usage
            episode_count += 1
        
        avg_reward = total_reward / episode_count
        avg_cost = total_cost / episode_count
        avg_usage = total_usage / episode_count
        
        print(f"      Avg reward: {avg_reward:.3f}")
        print(f"      Avg cost: {avg_cost:.3f}")
        print(f"      Avg usage: {avg_usage:.3f}")
        
        # Print Q-values
        print(f"      Q-values by AoI:")
        for aoi in sorted(q_values.keys()):
            q_vals = q_values[aoi]
            print(f"        AoI {aoi}: Q(s,0)={q_vals[0]:.3f}, Q(s,1)={q_vals[1]:.3f}, Q(s,2)={q_vals[2]:.3f}")
        
        return {
            'avg_reward': avg_reward,
            'avg_cost': avg_cost,
            'avg_usage': avg_usage,
            'q_values': q_values
        }
    
    def update_lambda(self, budget_gap: float):
        """Update lambda using ADAM optimizer (OPPOSITE direction for cost minimization)."""
        self.t += 1
        
        # ADAM update with NEGATIVE gradient for cost minimization
        gradient = -budget_gap  # Negative for cost minimization
        
        self.m = self.lambda_config.adam_beta1 * self.m + (1 - self.lambda_config.adam_beta1) * gradient
        self.v = self.lambda_config.adam_beta2 * self.v + (1 - self.lambda_config.adam_beta2) * gradient**2
        
        # Bias correction
        m_hat = self.m / (1 - self.lambda_config.adam_beta1**self.t)
        v_hat = self.v / (1 - self.lambda_config.adam_beta2**self.t)
        
        # Update lambda
        update = self.lambda_config.lambda_lr * m_hat / (np.sqrt(v_hat) + self.lambda_config.adam_epsilon)
        self.lambda_val += update
        self.lambda_val = max(0.0, self.lambda_val)  # Keep lambda non-negative
        
        return update
    
    def optimize_lambda(self) -> Tuple[float, Dict]:
        """Main lambda optimization loop."""
        print("🚀 Starting Cost Minimization Lambda Optimization")
        print(f"{'Iter':>4} {'Lambda':>10} {'Usage':>8} {'Budget':>8} {'Gap':>8} {'Cost':>8} {'Status':>10}")
        print("-" * 70)
        
        for iteration in range(self.lambda_config.max_iterations):
            # Train agents for current lambda
            agents = self.train_agents_for_lambda(self.lambda_val)
            
            # Evaluate all arms
            total_usage = 0
            total_reward = 0
            total_cost = 0
            
            for arm_id in range(self.n_arms):
                arm_results = self.evaluate_arm_performance(agents[arm_id], arm_id, self.lambda_val)
                total_usage += arm_results['avg_usage']
                total_reward += arm_results['avg_reward']
                total_cost += arm_results['avg_cost']
            
            # Calculate averages
            avg_usage = total_usage / self.n_arms
            avg_reward = total_reward / self.n_arms
            avg_cost = total_cost / self.n_arms
            
            # Budget gap
            target_budget = self.lambda_config.budget_per_arm
            budget_gap = avg_usage - target_budget
            
            # Store history
            self.history['lambda_history'].append(self.lambda_val)
            self.history['usage_history'].append(avg_usage)
            self.history['gap_history'].append(budget_gap)
            self.history['reward_history'].append(avg_reward)
            self.history['cost_history'].append(avg_cost)
            
            # Print iteration results
            status = "CONVERGED" if abs(budget_gap) < self.lambda_config.tolerance else "TRAINING"
            print(f"{iteration:4d} {self.lambda_val:10.6f} {avg_usage:8.2f} {target_budget:8.1f} {budget_gap:8.2f} {avg_cost:8.2f} {status:>10}")
            
            # Check convergence
            if abs(budget_gap) < self.lambda_config.tolerance:
                print(f"✅ Converged at λ* = {self.lambda_val:.6f}")
                break
            
            # Update lambda
            update = self.update_lambda(budget_gap)
            print(f"   Lambda update: {update:+.6f} → λ = {self.lambda_val:.6f}")
        
        # Save results
        results_file = self.save_dir / "cost_minimization_results.json"
        with open(results_file, 'w') as f:
            json.dump(self.history, f, indent=2)
        print(f"💾 Results saved to: {results_file}")
        
        return self.lambda_val, self.history

def main():
    """Run complete cost minimization system."""
    print("🚀 STARTING COMPLETE AR(1) COST MINIMIZATION SYSTEM")
    print("=" * 80)
    
    # System parameters
    n_arms = 3
    system_params = AR1SystemParams(
        a=0.9,
        Q=1.0,
        d_max=8,  # More AoI values for better convergence observation
        R=[2.0, 0.5],
        p=[0.7, 0.9],
        P_reset=0.1
    )
    
    budget_total = 3.0
    results_dir = Path("results/cost_minimization_system")
    results_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"📋 System Configuration:")
    print(f"   Number of arms: {n_arms}")
    print(f"   AR coefficient: {system_params.a}")
    print(f"   Process noise Q: {system_params.Q}")
    print(f"   Max AoI: {system_params.d_max}")
    print(f"   Sensor parameters: R={system_params.R}, p={system_params.p}")
    print(f"   Total budget: {budget_total}")
    print(f"   Results directory: {results_dir}")
    print()
    
    # PPO configuration
    ppo_config = PPOConfig(
        gamma=0.95,
        lr=3e-4,
        train_iters=5,
        steps_per_rollout=200,
        minibatch_size=64,
        clip_ratio=0.2
    )
    
    # Cost minimization configuration
    cost_config = CostMinimizationConfig(
        lambda_init=0.8,  # Start high for cost minimization
        lambda_lr=0.05,
        max_iterations=15,
        tolerance=0.1,
        budget_per_arm=budget_total / n_arms,
        ppo_episodes_per_iteration=25,
        evaluation_episodes=10
    )
    
    print("🔍 STEP 1: COST MINIMIZATION LAMBDA OPTIMIZATION")
    print("-" * 60)
    
    # Create optimizer
    optimizer = CostMinimizationLambdaOptimizer(
        n_arms=n_arms,
        system_params=system_params,
        ppo_config=ppo_config,
        lambda_config=cost_config,
        save_dir=str(results_dir / "lambda_optimization")
    )
    
    # Run optimization
    start_time = time.time()
    optimal_lambda, results = optimizer.optimize_lambda()
    end_time = time.time()
    
    print(f"\n✅ Cost minimization optimization completed in {end_time - start_time:.1f} seconds")
    print(f"   Optimal λ* = {optimal_lambda:.6f}")
    print(f"   Final usage = {results['usage_history'][-1]:.3f}")
    print(f"   Final cost = {results['cost_history'][-1]:.3f}")
    
    # Create plots
    print("\n📊 Creating convergence plots...")
    create_convergence_plots(results, optimal_lambda, results_dir)
    
    print("\n🎯 COST MINIMIZATION SYSTEM COMPLETE!")

def create_convergence_plots(results: Dict, optimal_lambda: float, save_dir: Path):
    """Create convergence plots."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    iterations = range(len(results['lambda_history']))
    
    # Plot 1: Lambda Convergence
    axes[0, 0].plot(iterations, results['lambda_history'], 'b-o', linewidth=2, markersize=6)
    axes[0, 0].axhline(y=optimal_lambda, color='r', linestyle='--', label=f'λ*={optimal_lambda:.4f}')
    axes[0, 0].set_xlabel('Iteration')
    axes[0, 0].set_ylabel('Lambda (λ)')
    axes[0, 0].set_title('Lambda Convergence\n(Cost Minimization)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Usage vs Budget
    target_budget = results['usage_history'][0] if results['usage_history'] else 1.0  # Approximate target
    axes[0, 1].plot(iterations, results['usage_history'], 'g-s', linewidth=2, markersize=6, label='Actual Usage')
    axes[0, 1].axhline(y=1.0, color='r', linestyle='--', label='Target=1.0')
    axes[0, 1].set_xlabel('Iteration')
    axes[0, 1].set_ylabel('Average Usage per Arm')
    axes[0, 1].set_title('Usage Convergence')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Cost Evolution
    axes[0, 2].plot(iterations, results['cost_history'], 'r-^', linewidth=2, markersize=6)
    axes[0, 2].set_xlabel('Iteration')
    axes[0, 2].set_ylabel('Average Cost')
    axes[0, 2].set_title('Cost Evolution')
    axes[0, 2].grid(True, alpha=0.3)
    
    # Plot 4: Budget Gap
    axes[1, 0].plot(iterations, results['gap_history'], 'purple', linewidth=2, marker='d', markersize=6)
    axes[1, 0].axhline(y=0, color='k', linestyle='-', alpha=0.3)
    axes[1, 0].set_xlabel('Iteration')
    axes[1, 0].set_ylabel('Budget Gap')
    axes[1, 0].set_title('Budget Gap Convergence')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 5: Reward Evolution (negative cost)
    axes[1, 1].plot(iterations, results['reward_history'], 'orange', linewidth=2, marker='o', markersize=6)
    axes[1, 1].set_xlabel('Iteration')
    axes[1, 1].set_ylabel('Average Reward (-Cost)')
    axes[1, 1].set_title('Reward Evolution')
    axes[1, 1].grid(True, alpha=0.3)
    
    # Plot 6: Per-Arm Cost Comparison
    if results['arm_costs']:
        for arm_id in range(len(results['arm_costs'])):
            if results['arm_costs'][arm_id]:
                axes[1, 2].plot(iterations[:len(results['arm_costs'][arm_id])], 
                               results['arm_costs'][arm_id], 
                               linewidth=2, marker='s', markersize=4, 
                               label=f'Arm {arm_id}')
        axes[1, 2].set_xlabel('Iteration')
        axes[1, 2].set_ylabel('Cost per Arm')
        axes[1, 2].set_title('Per-Arm Cost Evolution')
        axes[1, 2].legend()
        axes[1, 2].grid(True, alpha=0.3)
    
    plt.suptitle('Cost Minimization Lambda Convergence Analysis', fontsize=16)
    plt.tight_layout()
    
    plot_path = save_dir / "cost_minimization_convergence.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"📊 Convergence plots saved: {plot_path}")
    
    plt.show()

if __name__ == "__main__":
    main()

