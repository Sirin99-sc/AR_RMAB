#!/usr/bin/env python3
"""
Net-Gain Maximization (NGM) Scheduler Implementation
==================================================

Implements the NGM scheduling algorithm from the paper, equations 40-43:

1. Net-Gain computation: α_{n,λ*}(S_{n,t}, η) = Q_{n,λ*}(S_{n,t}, η) - Q_{n,λ*}(S_{n,t}, 0)
2. NGM optimization: max_{η_{n,t}} Σ α_{n,λ*}(S_{n,t}, η_{n,t})
3. Subject to: Σ η_{n,t} ≤ κBτ (budget constraint)
4. Multiple Choice Knapsack solution via dynamic programming

This uses the pre-trained Q-tables from the 8_Lambda folder.
"""

import sys
import os
sys.path.append('src')

import numpy as np
import pandas as pd
import pickle
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import logging
from sklearn.neighbors import NearestNeighbors
import matplotlib.pyplot as plt

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class NGMConfig:
    """Configuration for NGM scheduler."""
    
    # Q-table paths from 8_Lambda folder
    qtable_paths: Dict[str, str] = None
    
    # Budget constraint from paper
    budget_total: int = 8  # κBτ = 8 symbols per time slot
    
    # Action space
    action_space: List[int] = None  # [0, 4, 8]
    
    # State matching parameters
    state_matching_k: int = 5  # Number of nearest neighbors for state matching
    
    # Evaluation parameters
    eval_episodes: int = 10
    eval_steps_per_episode: int = 200
    
    def __post_init__(self):
        """Set default values."""
        if self.qtable_paths is None:
            self.qtable_paths = {
                'cam1': '8_Lambda/qtables/qtable_cam1_lambda0.150319_iter003.pkl',
                'cam3': '8_Lambda/qtables/qtable_cam3_lambda0.150319_iter003.pkl'
            }
        if self.action_space is None:
            self.action_space = [0, 4, 8]

class NGMScheduler:
    """Net-Gain Maximization scheduler using pre-trained Q-tables."""
    
    def __init__(self, config: NGMConfig):
        self.config = config
        self.qtables = {}
        self.lambda_optimal = None
        self.state_matchers = {}  # For nearest neighbor state lookup
        
        # Load Q-tables
        self._load_qtables()
        
        logger.info(f"🎯 NGM Scheduler initialized with budget={config.budget_total}")
        logger.info(f"   Cameras: {list(self.qtables.keys())}")
        logger.info(f"   Action space: {config.action_space}")
        logger.info(f"   Optimal λ: {self.lambda_optimal:.6f}")
    
    def _load_qtables(self):
        """Load Q-tables from the 8_Lambda folder."""
        for camera_name, qtable_path in self.config.qtable_paths.items():
            if not Path(qtable_path).exists():
                raise FileNotFoundError(f"Q-table not found: {qtable_path}")
            
            with open(qtable_path, 'rb') as f:
                qtable = pickle.load(f)
            
            self.qtables[camera_name] = qtable
            
            # Set lambda if not set yet (should be same for all cameras)
            if self.lambda_optimal is None:
                self.lambda_optimal = qtable['lambda_value']
            
            # Create state matcher for nearest neighbor lookup
            states_array = np.array(qtable['states'])
            self.state_matchers[camera_name] = NearestNeighbors(
                n_neighbors=self.config.state_matching_k,
                metric='euclidean'
            )
            self.state_matchers[camera_name].fit(states_array)
            
            logger.info(f"✅ Loaded Q-table for {camera_name}: {len(qtable['states'])} states")
    
    def get_q_value(self, camera_name: str, state: np.ndarray, action: int) -> float:
        """Get Q-value for a given state-action pair using nearest neighbor matching."""
        qtable = self.qtables[camera_name]
        action_space = qtable['action_space']
        
        if action not in action_space:
            raise ValueError(f"Action {action} not in action space {action_space}")
        
        action_idx = action_space.index(action)
        
        # Find nearest neighbors in state space
        distances, indices = self.state_matchers[camera_name].kneighbors([state])
        
        # Use closest state (could also use weighted average of k nearest)
        closest_state_idx = indices[0][0]
        q_values = qtable['q_values'][closest_state_idx]
        
        return q_values[action_idx]
    
    def compute_net_gain(self, camera_name: str, state: np.ndarray, action: int) -> float:
        """
        Compute net-gain according to equation 40:
        α_{n,λ*}(S_{n,t}, η) = Q_{n,λ*}(S_{n,t}, η) - Q_{n,λ*}(S_{n,t}, 0)
        """
        q_action = self.get_q_value(camera_name, state, action)
        q_no_action = self.get_q_value(camera_name, state, 0)  # Action 0 = no transmission
        
        net_gain = q_action - q_no_action
        return net_gain
    
    def solve_multiple_choice_knapsack(self, net_gains: Dict[str, Dict[int, float]]) -> Dict[str, int]:
        """
        Solve the Multiple Choice Knapsack problem from equations 41-43:
        
        max_{η_{n,t}} Σ_{n} α_{n,λ*}(S_{n,t}, η_{n,t})
        s.t. Σ_{n} η_{n,t} ≤ κBτ
             η_{n,t} ∈ {0, 4, 8} ∀n
        
        Uses dynamic programming for optimal solution.
        """
        cameras = list(net_gains.keys())
        num_cameras = len(cameras)
        budget = self.config.budget_total
        actions = self.config.action_space
        
        # DP table: dp[i][b] = max net-gain using first i cameras with budget b
        dp = [[-np.inf for _ in range(budget + 1)] for _ in range(num_cameras + 1)]
        choice = [[(-1, -1) for _ in range(budget + 1)] for _ in range(num_cameras + 1)]
        
        # Base case: no cameras, no budget used
        for b in range(budget + 1):
            dp[0][b] = 0
        
        # Fill DP table
        for i in range(1, num_cameras + 1):
            camera = cameras[i - 1]
            for b in range(budget + 1):
                # Try each action for this camera
                for action in actions:
                    if action <= b:  # Can afford this action
                        gain = net_gains[camera][action]
                        prev_value = dp[i - 1][b - action]
                        total_value = prev_value + gain
                        
                        if total_value > dp[i][b]:
                            dp[i][b] = total_value
                            choice[i][b] = (camera, action)
        
        # Backtrack to find solution
        allocation = {}
        i, b = num_cameras, budget
        
        while i > 0:
            camera, action = choice[i][b]
            if camera != -1:  # Valid choice
                allocation[camera] = action
                b -= action
                i -= 1
            else:
                # This shouldn't happen with proper initialization
                break
        
        # Ensure all cameras have an allocation
        for camera in cameras:
            if camera not in allocation:
                allocation[camera] = 0
        
        return allocation
    
    def schedule(self, states: Dict[str, np.ndarray]) -> Dict[str, int]:
        """
        Main scheduling function implementing NGM algorithm.
        
        Args:
            states: Dictionary mapping camera names to their current states
        
        Returns:
            Dictionary mapping camera names to allocated symbols
        """
        # Step 1: Compute net-gains for all camera-action pairs
        net_gains = {}
        for camera_name, state in states.items():
            if camera_name not in self.qtables:
                logger.warning(f"No Q-table for camera {camera_name}, skipping")
                continue
                
            net_gains[camera_name] = {}
            for action in self.config.action_space:
                net_gain = self.compute_net_gain(camera_name, state, action)
                net_gains[camera_name][action] = net_gain
                
                logger.debug(f"Net-gain {camera_name}, action {action}: {net_gain:.4f}")
        
        # Step 2: Solve Multiple Choice Knapsack
        allocation = self.solve_multiple_choice_knapsack(net_gains)
        
        # Log results
        total_allocated = sum(allocation.values())
        total_net_gain = sum(net_gains[cam][alloc] for cam, alloc in allocation.items())
        
        logger.info(f"📊 NGM Allocation: {allocation}")
        logger.info(f"   Total symbols: {total_allocated}/{self.config.budget_total}")
        logger.info(f"   Total net-gain: {total_net_gain:.4f}")
        
        return allocation

class NGMEvaluator:
    """Evaluate NGM scheduler performance."""
    
    def __init__(self, scheduler: NGMScheduler):
        self.scheduler = scheduler
        
    def create_random_states(self, num_states: int = 100) -> Dict[str, List[np.ndarray]]:
        """Create random test states based on Q-table state distributions."""
        test_states = {}
        
        for camera_name, qtable in self.scheduler.qtables.items():
            states = np.array(qtable['states'])
            
            # Sample random states from the distribution
            indices = np.random.choice(len(states), size=num_states, replace=True)
            sampled_states = [states[i] for i in indices]
            
            test_states[camera_name] = sampled_states
        
        return test_states
    
    def evaluate_performance(self, num_episodes: int = 10) -> Dict[str, Any]:
        """Evaluate NGM performance on random states."""
        results = {
            'allocations': [],
            'net_gains': [],
            'budget_usage': [],
            'camera_allocations': {cam: [] for cam in self.scheduler.qtables.keys()}
        }
        
        test_states = self.create_random_states(num_episodes)
        
        for episode in range(num_episodes):
            # Create state dict for this episode
            episode_states = {}
            for camera_name in self.scheduler.qtables.keys():
                episode_states[camera_name] = test_states[camera_name][episode]
            
            # Run NGM scheduling
            allocation = self.scheduler.schedule(episode_states)
            
            # Compute net-gains
            total_net_gain = 0
            for camera_name, state in episode_states.items():
                action = allocation[camera_name]
                net_gain = self.scheduler.compute_net_gain(camera_name, state, action)
                total_net_gain += net_gain
            
            # Record results
            results['allocations'].append(allocation.copy())
            results['net_gains'].append(total_net_gain)
            results['budget_usage'].append(sum(allocation.values()))
            
            for camera_name, symbols in allocation.items():
                results['camera_allocations'][camera_name].append(symbols)
        
        return results
    
    def plot_results(self, results: Dict[str, Any], save_path: Optional[str] = None):
        """Plot evaluation results."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('NGM Scheduler Performance Evaluation', fontsize=16)
        
        # Plot 1: Net-gain over episodes
        axes[0, 0].plot(results['net_gains'], 'b-o', alpha=0.7)
        axes[0, 0].set_title('Net-Gain per Episode')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Total Net-Gain')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Budget usage
        axes[0, 1].plot(results['budget_usage'], 'g-s', alpha=0.7)
        axes[0, 1].axhline(y=self.scheduler.config.budget_total, color='r', linestyle='--', 
                          label=f'Budget={self.scheduler.config.budget_total}')
        axes[0, 1].set_title('Budget Usage per Episode')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Symbols Allocated')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Camera allocation distribution
        camera_names = list(results['camera_allocations'].keys())
        allocation_data = [results['camera_allocations'][cam] for cam in camera_names]
        
        axes[1, 0].boxplot(allocation_data, labels=camera_names)
        axes[1, 0].set_title('Symbol Allocation Distribution by Camera')
        axes[1, 0].set_ylabel('Symbols Allocated')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 4: Action frequency
        action_counts = {action: {cam: 0 for cam in camera_names} for action in self.scheduler.config.action_space}
        
        for allocation in results['allocations']:
            for camera_name, symbols in allocation.items():
                action_counts[symbols][camera_name] += 1
        
        # Create stacked bar chart
        bottoms = np.zeros(len(camera_names))
        colors = ['lightcoral', 'lightblue', 'lightgreen']
        
        for i, action in enumerate(self.scheduler.config.action_space):
            counts = [action_counts[action][cam] for cam in camera_names]
            axes[1, 1].bar(camera_names, counts, bottom=bottoms, 
                          label=f'{action} symbols', color=colors[i % len(colors)])
            bottoms += counts
        
        axes[1, 1].set_title('Action Frequency by Camera')
        axes[1, 1].set_ylabel('Count')
        axes[1, 1].legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"📊 Results plot saved: {save_path}")
        
        plt.show()

def main():
    """Main function to run NGM scheduler evaluation."""
    
    print("🎯 NET-GAIN MAXIMIZATION (NGM) SCHEDULER")
    print("=" * 60)
    print("📋 Implementation:")
    print("   • Equation (40): α_{n,λ*}(S_{n,t}, η) = Q_{n,λ*}(S_{n,t}, η) - Q_{n,λ*}(S_{n,t}, 0)")
    print("   • Equations (41-43): Multiple Choice Knapsack via Dynamic Programming")
    print("   • Budget: κBτ = 8 symbols per time slot")
    print("   • Cameras: cam1 and cam3 from 8_Lambda Q-tables")
    print("   • Action space: [0, 4, 8] symbols")
    print()
    
    # Verify Q-tables exist
    config = NGMConfig()
    for camera_name, qtable_path in config.qtable_paths.items():
        if not Path(qtable_path).exists():
            print(f"❌ Missing Q-table: {qtable_path}")
            return
        else:
            print(f"✅ Found Q-table for {camera_name}: {qtable_path}")
    print()
    
    # Create NGM scheduler
    scheduler = NGMScheduler(config)
    
    # Create evaluator
    evaluator = NGMEvaluator(scheduler)
    
    # Run evaluation
    print("🚀 Running NGM evaluation...")
    results = evaluator.evaluate_performance(num_episodes=config.eval_episodes)
    
    # Display summary
    print(f"\n{'='*80}")
    print(f"🎉 NGM EVALUATION COMPLETE")
    print(f"{'='*80}")
    print(f"Episodes: {len(results['net_gains'])}")
    print(f"Average net-gain: {np.mean(results['net_gains']):.4f} ± {np.std(results['net_gains']):.4f}")
    print(f"Average budget usage: {np.mean(results['budget_usage']):.2f}/{config.budget_total}")
    print(f"Budget utilization: {100*np.mean(results['budget_usage'])/config.budget_total:.1f}%")
    print()
    
    for camera_name in scheduler.qtables.keys():
        allocations = results['camera_allocations'][camera_name]
        print(f"{camera_name}: {np.mean(allocations):.2f} ± {np.std(allocations):.2f} symbols")
    
    # Plot results
    print("\n📊 Generating evaluation plots...")
    evaluator.plot_results(results, 'ngm_evaluation_results.png')
    
    # Test single scheduling decision
    print("\n🔍 TESTING SINGLE SCHEDULING DECISION")
    print("-" * 40)
    
    # Create sample states
    test_states = evaluator.create_random_states(1)
    single_states = {cam: states[0] for cam, states in test_states.items()}
    
    print("Input states:")
    for camera_name, state in single_states.items():
        print(f"  {camera_name}: {state}")
    
    allocation = scheduler.schedule(single_states)
    print(f"\nNGM allocation: {allocation}")
    print(f"Total symbols: {sum(allocation.values())}/{config.budget_total}")

if __name__ == "__main__":
    main()