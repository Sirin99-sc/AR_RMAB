#!/usr/bin/env python3
"""
NGM Scheduler for AR(1) Remote Estimation
=========================================

Net-Gain Maximization (NGM) scheduler using Q-tables from optimized lambda.
Implements the multiple choice knapsack algorithm for arm selection.
"""

import numpy as np
import pickle
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import matplotlib.pyplot as plt
from dataclasses import dataclass

from ar1_remote_estimation_env import AR1RemoteEstimationEnv, AR1SystemParams

@dataclass
class NGMConfig:
    """Configuration for NGM scheduler."""
    budget_total: int = 3  # Total budget across all arms
    action_space: List[int] = None  # [0, 1, 2]
    q_tables_dir: str = "results/ar1_lambda_optimization/q_tables"
    
    def __post_init__(self):
        if self.action_space is None:
            self.action_space = [0, 1, 2]

class AR1NGMScheduler:
    """NGM scheduler for AR(1) remote estimation."""
    
    def __init__(
        self,
        n_arms: int,
        system_params: AR1SystemParams,
        config: NGMConfig,
        lambda_star: float
    ):
        """
        Initialize NGM scheduler.
        
        Args:
            n_arms: Number of arms
            system_params: System parameters
            config: NGM configuration
            lambda_star: Optimal lambda value from optimization
        """
        self.n_arms = n_arms
        self.system_params = system_params
        self.config = config
        self.lambda_star = lambda_star
        
        # Load Q-tables
        self.q_tables = self._load_q_tables()
        
        print(f"🎯 Initialized AR(1) NGM Scheduler:")
        print(f"   Number of arms: {n_arms}")
        print(f"   Total budget: {config.budget_total}")
        print(f"   Lambda*: {lambda_star:.6f}")
        print(f"   Q-tables loaded: {len(self.q_tables)}")
    
    def _load_q_tables(self) -> List[Dict]:
        """Load Q-tables for all arms."""
        q_tables_dir = Path(self.config.q_tables_dir)
        q_tables = []
        
        for arm_id in range(self.n_arms):
            # Find the Q-table file for this arm with lambda closest to lambda_star
            pattern = f"qtable_arm{arm_id}_lambda*.pkl"
            matching_files = list(q_tables_dir.glob(pattern))
            
            if not matching_files:
                raise FileNotFoundError(f"No Q-table found for arm {arm_id}")
            
            # Find file with lambda closest to lambda_star
            best_file = None
            best_lambda_diff = float('inf')
            
            for file_path in matching_files:
                # Extract lambda from filename
                filename = file_path.stem
                lambda_str = filename.split('_lambda')[1].split('_')[0]
                file_lambda = float(lambda_str)
                
                lambda_diff = abs(file_lambda - self.lambda_star)
                if lambda_diff < best_lambda_diff:
                    best_lambda_diff = lambda_diff
                    best_file = file_path
            
            # Load the best Q-table
            with open(best_file, 'rb') as f:
                q_table = pickle.load(f)
            
            q_tables.append(q_table)
            print(f"   Loaded Q-table for arm {arm_id}: {best_file.name}")
        
        return q_tables
    
    def compute_net_gain(self, arm_id: int, state: int, action: int) -> float:
        """
        Compute net-gain for arm-state-action triplet.
        
        Net-gain = Q(s,a) - Q(s,0) (action a vs. idle action 0)
        """
        q_table = self.q_tables[arm_id]
        states = q_table['states']
        q_values = q_table['q_values']
        
        # Find state index
        try:
            state_idx = states.index(state)
        except ValueError:
            # State not in Q-table, use closest state
            state_idx = min(range(len(states)), key=lambda i: abs(states[i] - state))
        
        # Get Q-values for this state
        q_vals = q_values[state_idx]
        
        # Net-gain = Q(s,a) - Q(s,0)
        net_gain = q_vals[action] - q_vals[0]  # Action 0 is idle
        
        return net_gain
    
    def solve_multiple_choice_knapsack(self, net_gains: Dict[int, Dict[int, float]]) -> Dict[int, int]:
        """
        Solve multiple choice knapsack problem for arm scheduling.
        
        Maximize: Σ_n net_gain[n][a_n]
        Subject to: Σ_n cost[a_n] ≤ budget_total
                   a_n ∈ {0, 1, 2} for each arm n
        
        Args:
            net_gains: Dict[arm_id][action] -> net_gain
            
        Returns:
            Dict[arm_id] -> selected_action
        """
        budget = self.config.budget_total
        action_costs = [0, 1, 2]  # Cost for actions [0, 1, 2]
        
        # Dynamic programming table
        # dp[arm][budget_used] = (max_gain, action_sequence)
        dp = {}
        
        # Initialize for arm 0
        arm_0_gains = net_gains[0]
        dp[0] = {}
        
        for b in range(int(budget) + 1):
            dp[0][b] = (-float('inf'), [])
            
            for action in self.config.action_space:
                cost = action_costs[action]
                if cost <= b:
                    gain = arm_0_gains[action]
                    if gain > dp[0][b][0]:
                        dp[0][b] = (gain, [action])
        
        # Fill DP table for remaining arms
        for arm in range(1, self.n_arms):
            arm_gains = net_gains[arm]
            new_dp = {}
            
            for b in range(int(budget) + 1):
                new_dp[b] = (-float('inf'), [])
                
                # Try each action for current arm
                for action in self.config.action_space:
                    cost = action_costs[action]
                    if cost <= b:
                        remaining_budget = b - cost
                        if remaining_budget in dp[arm - 1]:
                            prev_gain, prev_actions = dp[arm - 1][remaining_budget]
                            total_gain = prev_gain + arm_gains[action]
                            
                            if total_gain > new_dp[b][0]:
                                new_dp[b] = (total_gain, prev_actions + [action])
            
            dp[arm] = new_dp
        
        # Find optimal solution
        best_gain = -float('inf')
        best_actions = []
        
        for b in range(int(budget) + 1):
            if budget in dp[self.n_arms - 1] and dp[self.n_arms - 1][budget][0] > best_gain:
                best_gain, best_actions = dp[self.n_arms - 1][budget]
        
        # If no solution found, use all idle actions
        if not best_actions:
            best_actions = [0] * self.n_arms
        
        # Convert to dictionary
        allocation = {arm_id: best_actions[arm_id] for arm_id in range(self.n_arms)}
        
        return allocation
    
    def schedule(self, arm_states: Dict[int, int]) -> Dict[int, int]:
        """
        Main scheduling function.
        
        Args:
            arm_states: Dict[arm_id] -> current_aoi_state
            
        Returns:
            Dict[arm_id] -> selected_action
        """
        # Compute net-gains for all arm-state-action combinations
        net_gains = {}
        
        for arm_id in range(self.n_arms):
            current_state = arm_states.get(arm_id, 1)  # Default to AoI=1
            net_gains[arm_id] = {}
            
            for action in self.config.action_space:
                net_gain = self.compute_net_gain(arm_id, current_state, action)
                net_gains[arm_id][action] = net_gain
        
        # Solve knapsack problem
        allocation = self.solve_multiple_choice_knapsack(net_gains)
        
        # Log results
        total_cost = sum(allocation[arm_id] for arm_id in range(self.n_arms))
        total_net_gain = sum(net_gains[arm_id][allocation[arm_id]] for arm_id in range(self.n_arms))
        
        print(f"📊 NGM Scheduling Decision:")
        print(f"   Allocation: {allocation}")
        print(f"   Total cost: {total_cost}/{self.config.budget_total}")
        print(f"   Total net-gain: {total_net_gain:.4f}")
        
        return allocation
    
    def evaluate_performance(self, num_episodes: int = 100) -> Dict:
        """Evaluate NGM scheduler performance."""
        print(f"📊 Evaluating NGM scheduler over {num_episodes} episodes...")
        
        # Create environments for all arms
        envs = []
        for arm_id in range(self.n_arms):
            env = AR1RemoteEstimationEnv(
                arm_id=arm_id,
                params=self.system_params,
                lambda_penalty=self.lambda_star
            )
            envs.append(env)
        
        # Performance tracking
        episode_rewards = []
        episode_costs = []
        action_counts = {arm_id: [0] * len(self.config.action_space) for arm_id in range(self.n_arms)}
        budget_violations = 0
        
        for episode in range(num_episodes):
            # Reset all environments
            arm_states = {}
            for arm_id, env in enumerate(envs):
                state = env.reset()
                arm_states[arm_id] = int(state[0])  # AoI state
            
            episode_reward = 0
            episode_cost = 0
            
            # Run episode
            for step in range(200):  # Fixed episode length
                # Get NGM scheduling decision
                allocation = self.schedule(arm_states)
                
                # Execute actions on all arms
                step_reward = 0
                step_cost = 0
                
                for arm_id, action in allocation.items():
                    # Take action in environment
                    next_state, reward, done, info = envs[arm_id].step(action)
                    
                    step_reward += reward
                    step_cost += action  # Action cost is the action value itself
                    action_counts[arm_id][action] += 1
                    
                    # Update arm state
                    arm_states[arm_id] = int(next_state[0])
                
                episode_reward += step_reward
                episode_cost += step_cost
                
                # Check budget violation
                if step_cost > self.config.budget_total:
                    budget_violations += 1
            
            episode_rewards.append(episode_reward)
            episode_costs.append(episode_cost / 200)  # Average cost per step
        
        # Compute statistics
        results = {
            'num_episodes': num_episodes,
            'average_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
            'average_cost_per_step': np.mean(episode_costs),
            'budget_violation_rate': budget_violations / (num_episodes * 200),
            'action_distribution': {},
            'total_actions': sum(sum(counts) for counts in action_counts.values())
        }
        
        # Action distribution per arm
        for arm_id in range(self.n_arms):
            total_actions_arm = sum(action_counts[arm_id])
            if total_actions_arm > 0:
                results['action_distribution'][arm_id] = [
                    count / total_actions_arm for count in action_counts[arm_id]
                ]
            else:
                results['action_distribution'][arm_id] = [0.0] * len(self.config.action_space)
        
        print(f"   Average reward: {results['average_reward']:.3f} ± {results['std_reward']:.3f}")
        print(f"   Average cost per step: {results['average_cost_per_step']:.3f}")
        print(f"   Budget violation rate: {results['budget_violation_rate']:.1%}")
        
        return results
    
    def plot_q_tables(self, save_path: Optional[str] = None):
        """Plot Q-tables for all arms."""
        fig, axes = plt.subplots(1, self.n_arms, figsize=(6 * self.n_arms, 5))
        if self.n_arms == 1:
            axes = [axes]
        
        for arm_id in range(self.n_arms):
            q_table = self.q_tables[arm_id]
            states = q_table['states']
            q_values = np.array(q_table['q_values'])
            
            # Plot Q-values for each action
            for action_idx, action in enumerate(self.config.action_space):
                axes[arm_id].plot(states, q_values[:, action_idx], 
                                marker='o', linewidth=2, label=f'Action {action}')
            
            axes[arm_id].set_xlabel('AoI State')
            axes[arm_id].set_ylabel('Q-Value')
            axes[arm_id].set_title(f'Arm {arm_id} Q-Table (λ*={self.lambda_star:.4f})')
            axes[arm_id].legend()
            axes[arm_id].grid(True, alpha=0.3)
        
        plt.suptitle('Q-Tables for NGM Scheduling', fontsize=16)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"📊 Q-table plots saved to: {save_path}")
        
        plt.show()

def test_ngm_scheduler():
    """Test NGM scheduler."""
    print("Testing AR(1) NGM Scheduler...")
    
    # Note: This test assumes Q-tables have been generated by lambda optimization
    system_params = AR1SystemParams(
        a=0.9,
        Q=1.0,
        d_max=8,
        R=[2.0, 0.5],
        p=[0.7, 0.9]
    )
    
    config = NGMConfig(
        budget_total=3,
        action_space=[0, 1, 2]
    )
    
    # Mock lambda_star (would come from optimization)
    lambda_star = 0.5
    
    try:
        # Create scheduler
        scheduler = AR1NGMScheduler(
            n_arms=3,
            system_params=system_params,
            config=config,
            lambda_star=lambda_star
        )
        
        # Test single scheduling decision
        arm_states = {0: 3, 1: 1, 2: 5}  # Different AoI states
        allocation = scheduler.schedule(arm_states)
        print(f"Test allocation: {allocation}")
        
        # Evaluate performance
        results = scheduler.evaluate_performance(num_episodes=20)
        
        # Plot Q-tables
        scheduler.plot_q_tables(save_path="ar1_ngm_q_tables.png")
        
    except FileNotFoundError as e:
        print(f"⚠️  {e}")
        print("   Run lambda optimization first to generate Q-tables.")

if __name__ == "__main__":
    test_ngm_scheduler()
