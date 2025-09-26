#!/usr/bin/env python3
"""
Lambda Optimization for AR(1) Remote Estimation
===============================================

ADAM-based lambda optimization for the AR(1) remote estimation problem.
Implements the dual optimization to find lambda* that satisfies budget constraints.
"""

import numpy as np
import matplotlib.pyplot as plt
import pickle
import json
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import time

from ar1_remote_estimation_env import AR1RemoteEstimationEnv, AR1SystemParams
from ar1_ppo_training import AR1PPOAgent, PPOConfig, train_ar1_ppo

@dataclass
class LambdaOptimizationConfig:
    """Configuration for lambda optimization."""
    lambda_init: float = 0.0
    lambda_lr: float = 0.01
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    max_iterations: int = 20
    tolerance: float = 0.1
    budget_per_arm: float = 1.0  # Budget constraint per arm
    
    # PPO training parameters
    ppo_episodes_per_iteration: int = 50
    evaluation_episodes: int = 20

class AR1LambdaOptimizer:
    """Lambda optimizer for AR(1) remote estimation using ADAM."""
    
    def __init__(
        self,
        n_arms: int,
        system_params: AR1SystemParams,
        ppo_config: PPOConfig,
        lambda_config: LambdaOptimizationConfig,
        save_dir: str = "results/ar1_lambda_optimization"
    ):
        """
        Initialize lambda optimizer.
        
        Args:
            n_arms: Number of arms/targets
            system_params: AR(1) system parameters
            ppo_config: PPO configuration
            lambda_config: Lambda optimization configuration
            save_dir: Directory to save results
        """
        self.n_arms = n_arms
        self.system_params = system_params
        self.ppo_config = ppo_config
        self.lambda_config = lambda_config
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # Optimization state
        self.current_lambda = lambda_config.lambda_init
        self.adam_m = 0.0  # First moment
        self.adam_v = 0.0  # Second moment
        self.adam_t = 0    # Time step
        
        # History tracking
        self.history = {
            'iterations': [],
            'lambda_values': [],
            'budget_gaps': [],
            'arm_usage': [[] for _ in range(n_arms)],
            'total_usage': [],
            'arm_rewards': [[] for _ in range(n_arms)],
            'total_rewards': [],
            'convergence_times': [],
            'q_tables': []
        }
        
        print(f"🎯 Initialized AR(1) Lambda Optimizer:")
        print(f"   Number of arms: {n_arms}")
        print(f"   Budget per arm: {lambda_config.budget_per_arm}")
        print(f"   Lambda learning rate: {lambda_config.lambda_lr}")
        print(f"   Max iterations: {lambda_config.max_iterations}")
        print(f"   Save directory: {save_dir}")
    
    def evaluate_agents(self, agents: List[AR1PPOAgent]) -> Dict:
        """Evaluate trained agents to compute usage and rewards."""
        total_usage = 0.0
        total_rewards = 0.0
        arm_usage = []
        arm_rewards = []
        
        for arm_id, agent in enumerate(agents):
            # Create environment for this arm
            env = AR1RemoteEstimationEnv(
                arm_id=arm_id,
                params=self.system_params,
                lambda_penalty=self.current_lambda
            )
            
            # Run evaluation episodes
            arm_total_usage = 0.0
            arm_total_reward = 0.0
            
            for episode in range(self.lambda_config.evaluation_episodes):
                state = env.reset()
                episode_usage = 0.0
                episode_reward = 0.0
                
                for step in range(200):  # Fixed episode length
                    action, _, _ = agent.act(state, deterministic=True)
                    next_state, reward, done, info = env.step(action)
                    
                    # Track usage (bandwidth cost)
                    episode_usage += env.action_costs[action]
                    episode_reward += reward
                    
                    state = next_state
                    if done:
                        break
                
                arm_total_usage += episode_usage / 200  # Average per step
                arm_total_reward += episode_reward
            
            # Average over episodes
            avg_arm_usage = arm_total_usage / self.lambda_config.evaluation_episodes
            avg_arm_reward = arm_total_reward / self.lambda_config.evaluation_episodes
            
            arm_usage.append(avg_arm_usage)
            arm_rewards.append(avg_arm_reward)
            total_usage += avg_arm_usage
            total_rewards += avg_arm_reward
        
        return {
            'total_usage': total_usage,
            'total_rewards': total_rewards,
            'arm_usage': arm_usage,
            'arm_rewards': arm_rewards,
            'budget_gap': total_usage - (self.n_arms * self.lambda_config.budget_per_arm)
        }
    
    def train_agents_for_lambda(self, lambda_value: float) -> List[AR1PPOAgent]:
        """Train PPO agents for a given lambda value."""
        agents = []
        
        for arm_id in range(self.n_arms):
            print(f"   Training Arm {arm_id} with λ={lambda_value:.6f}")
            
            # Create environment to show parameters
            env = AR1RemoteEstimationEnv(
                arm_id=arm_id,
                params=self.system_params,
                lambda_penalty=lambda_value
            )
            print(f"   🎯 Environment: AoI_max={env.params.d_max}, Sensors R={env.params.R}, p={env.params.p}")
            
            agent, training_info = train_ar1_ppo(
                arm_id=arm_id,
                lambda_penalty=lambda_value,
                params=self.system_params,
                config=self.ppo_config,
                num_episodes=self.lambda_config.ppo_episodes_per_iteration
            )
            
            print(f"   ✅ Arm {arm_id} training complete:")
            print(f"      Final reward: {training_info.get('final_reward', 'N/A'):.3f}")
            print(f"      Episodes: {training_info.get('episodes', 'N/A')}")
            print()
            
            agents.append(agent)
        
        return agents
    
    def extract_q_tables(self, agents: List[AR1PPOAgent]) -> List[Dict]:
        """Extract Q-tables from trained agents."""
        q_tables = []
        
        for arm_id, agent in enumerate(agents):
            env = AR1RemoteEstimationEnv(
                arm_id=arm_id,
                params=self.system_params,
                lambda_penalty=self.current_lambda
            )
            
            q_table = agent.extract_q_table(env)
            q_tables.append(q_table)
        
        return q_tables
    
    def save_q_tables(self, q_tables: List[Dict], iteration: int):
        """Save Q-tables to disk."""
        q_tables_dir = self.save_dir / "q_tables"
        q_tables_dir.mkdir(exist_ok=True)
        
        for arm_id, q_table in enumerate(q_tables):
            filename = f"qtable_arm{arm_id}_lambda{self.current_lambda:.6f}_iter{iteration:03d}.pkl"
            filepath = q_tables_dir / filename
            
            with open(filepath, 'wb') as f:
                pickle.dump(q_table, f)
            
            print(f"   💾 Saved Q-table: {filename}")
    
    def optimize_lambda(self) -> Tuple[float, List[Dict]]:
        """
        Optimize lambda using ADAM to satisfy budget constraints.
        
        Returns:
            Optimal lambda value and final Q-tables
        """
        print(f"\n🚀 Starting Lambda Optimization")
        print(f"{'Iter':>4} {'Lambda':>10} {'Usage':>8} {'Budget':>8} {'Gap':>8} {'Reward':>8} {'Status':>10}")
        print(f"{'-'*4} {'-'*10} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*10}")
        
        best_lambda = self.current_lambda
        best_gap = float('inf')
        final_q_tables = []
        
        for iteration in range(self.lambda_config.max_iterations):
            start_time = time.time()
            
            # Train agents with current lambda
            agents = self.train_agents_for_lambda(self.current_lambda)
            
            # Evaluate agents
            eval_results = self.evaluate_agents(agents)
            
            # Extract Q-tables
            q_tables = self.extract_q_tables(agents)
            
            # Save Q-tables
            self.save_q_tables(q_tables, iteration)
            
            # Update history
            self.history['iterations'].append(iteration)
            self.history['lambda_values'].append(self.current_lambda)
            self.history['budget_gaps'].append(eval_results['budget_gap'])
            self.history['total_usage'].append(eval_results['total_usage'])
            self.history['total_rewards'].append(eval_results['total_rewards'])
            self.history['convergence_times'].append(time.time() - start_time)
            
            for arm_id in range(self.n_arms):
                self.history['arm_usage'][arm_id].append(eval_results['arm_usage'][arm_id])
                self.history['arm_rewards'][arm_id].append(eval_results['arm_rewards'][arm_id])
            
            # Track best solution
            if abs(eval_results['budget_gap']) < abs(best_gap):
                best_gap = eval_results['budget_gap']
                best_lambda = self.current_lambda
                final_q_tables = q_tables
            
            # Print progress
            target_budget = self.n_arms * self.lambda_config.budget_per_arm
            status = "CONVERGED" if abs(eval_results['budget_gap']) < self.lambda_config.tolerance else "TRAINING"
            
            print(f"{iteration:4d} {self.current_lambda:10.6f} {eval_results['total_usage']:8.2f} "
                  f"{target_budget:8.1f} {eval_results['budget_gap']:8.2f} "
                  f"{eval_results['total_rewards']:8.2f} {status:>10}")
            
            # Check convergence
            if abs(eval_results['budget_gap']) < self.lambda_config.tolerance:
                print(f"✅ Converged at λ* = {self.current_lambda:.6f}")
                break
            
            # Update lambda using ADAM
            self.adam_t += 1
            gradient = eval_results['budget_gap']  # If usage > budget, increase lambda
            
            # ADAM update
            self.adam_m = (self.lambda_config.adam_beta1 * self.adam_m + 
                          (1 - self.lambda_config.adam_beta1) * gradient)
            self.adam_v = (self.lambda_config.adam_beta2 * self.adam_v + 
                          (1 - self.lambda_config.adam_beta2) * (gradient ** 2))
            
            # Bias correction
            m_hat = self.adam_m / (1 - self.lambda_config.adam_beta1 ** self.adam_t)
            v_hat = self.adam_v / (1 - self.lambda_config.adam_beta2 ** self.adam_t)
            
            # Update lambda (project to non-negative)
            self.current_lambda = max(0.0, self.current_lambda + 
                                    self.lambda_config.lambda_lr * m_hat / 
                                    (np.sqrt(v_hat) + self.lambda_config.adam_epsilon))
        
        # Save optimization results
        self.save_results()
        
        return best_lambda, final_q_tables
    
    def save_results(self):
        """Save optimization results to files."""
        # Save history as JSON
        results_file = self.save_dir / "lambda_optimization_results.json"
        with open(results_file, 'w') as f:
            json.dump(self.history, f, indent=2)
        
        print(f"💾 Results saved to: {results_file}")
    
    def plot_results(self, show_plots: bool = True, save_plots: bool = True):
        """Plot optimization results."""
        if not self.history['iterations']:
            print("No optimization history to plot.")
            return
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('AR(1) Lambda Optimization Results', fontsize=16)
        
        iterations = self.history['iterations']
        
        # Plot 1: Lambda evolution
        axes[0, 0].plot(iterations, self.history['lambda_values'], 'b-o', linewidth=2)
        axes[0, 0].set_xlabel('Iteration')
        axes[0, 0].set_ylabel('λ')
        axes[0, 0].set_title('Lambda Evolution')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Budget gap
        axes[0, 1].plot(iterations, self.history['budget_gaps'], 'r-s', linewidth=2)
        axes[0, 1].axhline(y=0, color='k', linestyle='--', alpha=0.5)
        axes[0, 1].axhline(y=self.lambda_config.tolerance, color='g', linestyle='--', alpha=0.7)
        axes[0, 1].axhline(y=-self.lambda_config.tolerance, color='g', linestyle='--', alpha=0.7)
        axes[0, 1].set_xlabel('Iteration')
        axes[0, 1].set_ylabel('Budget Gap')
        axes[0, 1].set_title('Budget Constraint Violation')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Total usage vs budget
        target_budget = self.n_arms * self.lambda_config.budget_per_arm
        axes[0, 2].plot(iterations, self.history['total_usage'], 'g-^', linewidth=2, label='Total Usage')
        axes[0, 2].axhline(y=target_budget, color='r', linestyle='--', linewidth=2, label=f'Budget = {target_budget}')
        axes[0, 2].set_xlabel('Iteration')
        axes[0, 2].set_ylabel('Usage')
        axes[0, 2].set_title('Total Usage vs Budget')
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)
        
        # Plot 4: Per-arm usage
        colors = ['blue', 'orange', 'green', 'red', 'purple']
        for arm_id in range(min(self.n_arms, len(colors))):
            axes[1, 0].plot(iterations, self.history['arm_usage'][arm_id], 
                           color=colors[arm_id], marker='o', linewidth=2, label=f'Arm {arm_id}')
        axes[1, 0].axhline(y=self.lambda_config.budget_per_arm, color='k', linestyle='--', alpha=0.7)
        axes[1, 0].set_xlabel('Iteration')
        axes[1, 0].set_ylabel('Usage per Arm')
        axes[1, 0].set_title('Per-Arm Usage')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 5: Total rewards
        axes[1, 1].plot(iterations, self.history['total_rewards'], 'm-d', linewidth=2)
        axes[1, 1].set_xlabel('Iteration')
        axes[1, 1].set_ylabel('Total Reward')
        axes[1, 1].set_title('Total Reward Over Time')
        axes[1, 1].grid(True, alpha=0.3)
        
        # Plot 6: Convergence time per iteration
        axes[1, 2].plot(iterations, self.history['convergence_times'], 'c-v', linewidth=2)
        axes[1, 2].set_xlabel('Iteration')
        axes[1, 2].set_ylabel('Time (seconds)')
        axes[1, 2].set_title('Training Time per Iteration')
        axes[1, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_plots:
            plot_file = self.save_dir / "lambda_optimization_plots.png"
            plt.savefig(plot_file, dpi=300, bbox_inches='tight')
            print(f"📊 Plots saved to: {plot_file}")
        
        if show_plots:
            plt.show()

def test_lambda_optimization():
    """Test lambda optimization."""
    print("Testing AR(1) Lambda Optimization...")
    
    # System parameters
    system_params = AR1SystemParams(
        a=0.9,
        Q=1.0,
        d_max=8,  # Small state space for fast convergence
        R=[2.0, 0.5],
        p=[0.7, 0.9]
    )
    
    # PPO configuration
    ppo_config = PPOConfig(
        gamma=0.95,
        lr=1e-3,
        train_iters=5,
        steps_per_rollout=256,
        minibatch_size=32
    )
    
    # Lambda optimization configuration
    lambda_config = LambdaOptimizationConfig(
        lambda_init=0.0,
        lambda_lr=0.02,
        max_iterations=10,
        tolerance=0.1,
        budget_per_arm=1.0,
        ppo_episodes_per_iteration=30,
        evaluation_episodes=10
    )
    
    # Create optimizer
    optimizer = AR1LambdaOptimizer(
        n_arms=3,  # Small number of arms for testing
        system_params=system_params,
        ppo_config=ppo_config,
        lambda_config=lambda_config
    )
    
    # Run optimization
    optimal_lambda, final_q_tables = optimizer.optimize_lambda()
    
    # Plot results
    optimizer.plot_results(show_plots=False, save_plots=True)
    
    print(f"\n✅ Lambda optimization complete!")
    print(f"   Optimal λ*: {optimal_lambda:.6f}")
    print(f"   Final Q-tables: {len(final_q_tables)} arms")

if __name__ == "__main__":
    test_lambda_optimization()
