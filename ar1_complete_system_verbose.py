#!/usr/bin/env python3
"""
AR(1) Complete System with Verbose Output
=========================================

Runs the complete knapsack-based NGM system with detailed terminal output
showing PPO training progress for each arm and lambda iteration.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
import time
from ar1_remote_estimation_env import AR1RemoteEstimationEnv, AR1SystemParams
from ar1_lambda_optimization import AR1LambdaOptimizer, LambdaOptimizationConfig
from ar1_ngm_scheduler import AR1NGMScheduler, NGMConfig

def main():
    """Run the complete AR(1) system with verbose output."""
    print("🚀 STARTING COMPLETE AR(1) REMOTE ESTIMATION SYSTEM")
    print("=" * 80)
    
    # System configuration - keep simple and small for fast execution
    system_params = AR1SystemParams(
        a=0.9,           # Stable AR process
        Q=1.0,           # Process noise variance
        d_max=8,         # Reduced max AoI for faster training
        R=[2.0, 0.5],    # Sensor noise variances [k4, k8]
        p=[0.7, 0.9],    # Success probabilities [k4, k8]
        P_reset=0.1      # Posterior MSE after success
    )
    
    n_arms = 3  # Small number of arms
    budget_total = 3.0  # Total budget across all arms
    
    print(f"📋 System Configuration:")
    print(f"   Number of arms: {n_arms}")
    print(f"   AR coefficient: {system_params.a}")
    print(f"   Process noise Q: {system_params.Q}")
    print(f"   Max AoI: {system_params.d_max}")
    print(f"   Sensor parameters: R={system_params.R}, p={system_params.p}")
    print(f"   Budget total: {budget_total}")
    print()
    
    # Create results directory
    results_dir = Path("results") / "ar1_complete_system"
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # ========================================================================
    # STEP 1: Lambda Optimization with PPO Training
    # ========================================================================
    print("🔍 STEP 1: LAMBDA OPTIMIZATION")
    print("-" * 40)
    
    # Lambda optimization configuration - optimized for faster execution
    lambda_config = LambdaOptimizationConfig(
        lambda_init=0.0,
        lambda_lr=0.05,          # Higher learning rate for faster convergence
        max_iterations=12,        # Reduced iterations
        tolerance=0.1,            # Relaxed tolerance
        budget_per_arm=budget_total / n_arms,  # Budget per arm
        ppo_episodes_per_iteration=25,  # Reduced episodes for faster execution
        evaluation_episodes=10    # Reduced evaluation episodes
    )
    
    print(f"🎯 Initialized AR(1) Lambda Optimizer:")
    print(f"   Number of arms: {n_arms}")
    print(f"   Budget per arm: {lambda_config.budget_per_arm}")
    print(f"   Lambda learning rate: {lambda_config.lambda_lr}")
    print(f"   Max iterations: {lambda_config.max_iterations}")
    print(f"   Save directory: {results_dir}")
    print()
    
    # Create PPO config
    from ar1_ppo_training import PPOConfig
    ppo_config = PPOConfig(
        gamma=0.95,
        lr=3e-4,
        train_iters=8,
        steps_per_rollout=400,
        minibatch_size=64
    )
    
    # Create lambda optimizer
    lambda_optimizer = AR1LambdaOptimizer(
        n_arms=n_arms,
        system_params=system_params,
        ppo_config=ppo_config,
        lambda_config=lambda_config,
        save_dir=str(results_dir)
    )
    
    # Run lambda optimization
    print("🚀 Starting Lambda Optimization")
    print("Iter     Lambda    Usage   Budget      Gap   Reward     Status")
    print("---- ---------- -------- -------- -------- -------- ----------")
    
    start_time = time.time()
    optimal_lambda, optimization_results = lambda_optimizer.optimize_lambda()
    optimization_time = time.time() - start_time
    
    print()
    print(f"✅ Lambda optimization completed!")
    print(f"   Optimal λ* = {optimal_lambda:.6f}")
    print(f"   Optimization time: {optimization_time:.1f} seconds")
    print()
    
    # ========================================================================
    # STEP 2: NGM Scheduling with Knapsack
    # ========================================================================
    print("🎯 STEP 2: NGM SCHEDULING WITH KNAPSACK")
    print("-" * 40)
    
    # Load Q-tables from optimization
    q_tables_dir = results_dir / "q_tables"
    q_tables_dir.mkdir(exist_ok=True)
    
    # NGM configuration
    ngm_config = NGMConfig(
        budget_total=budget_total,
        q_tables_dir=str(q_tables_dir)
    )
    
    print(f"📋 NGM Configuration:")
    print(f"   Total budget: {ngm_config.budget_total}")
    print(f"   Q-tables directory: {ngm_config.q_tables_dir}")
    print(f"   λ*: {optimal_lambda:.6f}")
    print()
    
    # Create NGM scheduler
    ngm_scheduler = AR1NGMScheduler(
        n_arms=n_arms,
        system_params=system_params,
        config=ngm_config,
        lambda_star=optimal_lambda
    )
    
    # Run NGM evaluation
    print("🔄 Running NGM evaluation...")
    start_time = time.time()
    
    ngm_results = ngm_scheduler.evaluate_performance(
        num_episodes=30  # Reduced episodes for faster execution
    )
    
    ngm_time = time.time() - start_time
    
    print(f"✅ NGM evaluation completed!")
    print(f"   Average reward: {ngm_results['average_reward']:.4f}")
    print(f"   Average usage: {ngm_results['average_usage']:.4f}")
    print(f"   Evaluation time: {ngm_time:.1f} seconds")
    print()
    
    # ========================================================================
    # STEP 3: Analysis and Visualization
    # ========================================================================
    print("📊 STEP 3: ANALYSIS AND VISUALIZATION")
    print("-" * 40)
    
    # Plot lambda convergence
    plot_lambda_convergence(optimization_results, results_dir)
    
    # Plot reward vs AoI
    plot_reward_vs_aoi(system_params, optimal_lambda, results_dir)
    
    # Plot Q-tables
    ngm_scheduler.plot_q_tables(save_path=str(results_dir / "ngm_q_tables.png"))
    
    # Print Q-tables
    print_q_tables(ngm_scheduler)
    
    # Save results
    save_results(optimization_results, ngm_results, optimal_lambda, results_dir)
    
    print(f"✅ Complete system finished!")
    print(f"   Total time: {optimization_time + ngm_time:.1f} seconds")
    print(f"   Results saved to: {results_dir}")

def plot_lambda_convergence(optimization_results, save_dir):
    """Plot lambda convergence over iterations."""
    print("📊 Plotting lambda convergence...")
    
    lambda_history = optimization_results['lambda_history']
    usage_history = optimization_results['usage_history']
    reward_history = optimization_results['reward_history']
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Lambda convergence
    axes[0].plot(lambda_history, 'b-o', linewidth=2, markersize=4)
    axes[0].set_xlabel('Iteration')
    axes[0].set_ylabel('Lambda (λ)')
    axes[0].set_title('Lambda Convergence')
    axes[0].grid(True, alpha=0.3)
    
    # Usage convergence
    axes[1].plot(usage_history, 'g-s', linewidth=2, markersize=4)
    axes[1].axhline(y=1.0, color='r', linestyle='--', label='Target Budget')
    axes[1].set_xlabel('Iteration')
    axes[1].set_ylabel('Average Usage')
    axes[1].set_title('Usage Convergence')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # Reward evolution
    axes[2].plot(reward_history, 'r-^', linewidth=2, markersize=4)
    axes[2].set_xlabel('Iteration')
    axes[2].set_ylabel('Average Reward')
    axes[2].set_title('Reward Evolution')
    axes[2].grid(True, alpha=0.3)
    
    plt.suptitle('Lambda Optimization Convergence', fontsize=14)
    plt.tight_layout()
    
    plot_path = save_dir / "lambda_convergence.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"📊 Lambda convergence plot saved: {plot_path}")
    
    plt.show()

def plot_reward_vs_aoi(system_params, optimal_lambda, save_dir):
    """Plot reward vs AoI analysis."""
    print("📊 Plotting reward vs AoI...")
    
    # Create environment for analysis
    env = AR1RemoteEstimationEnv(
        arm_id=0,
        params=system_params,
        lambda_penalty=optimal_lambda
    )
    
    # AoI range
    aoi_range = list(range(1, system_params.d_max + 1))
    
    # Calculate rewards for each action at each AoI
    rewards_data = {action: [] for action in [0, 1, 2]}
    mse_drops = {action: [] for action in [0, 1, 2]}
    
    for d in aoi_range:
        for action in [0, 1, 2]:
            if action == 0:
                mse_drop = 0.0
            else:
                sensor_k = env.action_to_sensor[action]
                mse_drop = env._compute_expected_mse_drop(d, sensor_k)
            
            bandwidth_cost = env.action_costs[action]
            reward = mse_drop - optimal_lambda * bandwidth_cost
            
            rewards_data[action].append(reward)
            mse_drops[action].append(mse_drop)
    
    # Create plots
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot 1: MSE Drops vs AoI
    colors = ['red', 'blue', 'green']
    action_names = ['Idle (a=0)', 'Sensor k4 (a=1)', 'Sensor k8 (a=2)']
    
    for action in [0, 1, 2]:
        axes[0].plot(aoi_range, mse_drops[action], 
                    color=colors[action], marker='o', linewidth=2, 
                    label=action_names[action])
    
    axes[0].set_xlabel('AoI (d)')
    axes[0].set_ylabel('Expected MSE Drop Δ_k(d)')
    axes[0].set_title('MSE Drop vs AoI')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Plot 2: Rewards vs AoI
    for action in [0, 1, 2]:
        axes[1].plot(aoi_range, rewards_data[action], 
                    color=colors[action], marker='s', linewidth=2, 
                    label=f'{action_names[action]} (cost={env.action_costs[action]})')
    
    axes[1].set_xlabel('AoI (d)')
    axes[1].set_ylabel(f'Reward = Δ_k(d) - λb(a) (λ={optimal_lambda:.4f})')
    axes[1].set_title('Reward vs AoI (with λ penalty)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.suptitle(f'Reward vs AoI Analysis (AR coeff={system_params.a}, Q={system_params.Q})', fontsize=14)
    plt.tight_layout()
    
    plot_path = save_dir / "reward_vs_aoi.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"📊 Reward vs AoI plot saved: {plot_path}")
    
    plt.show()

def print_q_tables(ngm_scheduler):
    """Print Q-tables for all arms."""
    print("📋 Q-Tables:")
    print("=" * 60)
    
    for arm_id in range(ngm_scheduler.config.n_arms):
        print(f"\n🎯 Arm {arm_id} Q-Table:")
        print(f"{'AoI':>4} {'Q(d,0)':>10} {'Q(d,1)':>10} {'Q(d,2)':>10} {'Optimal':>8}")
        print("-" * 50)
        
        q_table = ngm_scheduler.q_tables[arm_id]
        for d in range(1, min(9, len(q_table) + 1)):  # Show first 8 AoI values
            if d-1 < len(q_table):
                q_vals = q_table[d-1]
                optimal_action = np.argmax(q_vals)
                print(f"{d:4d} {q_vals[0]:10.4f} {q_vals[1]:10.4f} {q_vals[2]:10.4f} {optimal_action:8d}")

def save_results(optimization_results, ngm_results, optimal_lambda, save_dir):
    """Save all results to files."""
    print("💾 Saving results...")
    
    # Save optimization results
    opt_results_path = save_dir / "optimization_results.json"
    with open(opt_results_path, 'w') as f:
        json.dump({
            'optimal_lambda': optimal_lambda,
            'lambda_history': optimization_results['lambda_history'],
            'usage_history': optimization_results['usage_history'],
            'reward_history': optimization_results['reward_history']
        }, f, indent=2)
    
    # Save NGM results
    ngm_results_path = save_dir / "ngm_results.json"
    with open(ngm_results_path, 'w') as f:
        json.dump(ngm_results, f, indent=2)
    
    print(f"💾 Results saved to: {save_dir}")

if __name__ == "__main__":
    main()
