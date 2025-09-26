#!/usr/bin/env python3
"""
Complete AR(1) Remote Estimation System
======================================

Complete implementation of the AR(1) remote estimation problem with:
1. Per-arm MDP training using PPO
2. Lambda optimization using ADAM  
3. NGM scheduling with multiple choice knapsack

This script runs the entire pipeline from start to finish.
"""

import numpy as np
import matplotlib.pyplot as plt
import time
from pathlib import Path

from ar1_remote_estimation_env import AR1RemoteEstimationEnv, AR1SystemParams
from ar1_ppo_training import PPOConfig
from ar1_lambda_optimization import AR1LambdaOptimizer, LambdaOptimizationConfig
from ar1_ngm_scheduler import AR1NGMScheduler, NGMConfig

def run_complete_ar1_system(
    n_arms: int = 3,
    system_params: AR1SystemParams = None,
    save_dir: str = "results/ar1_complete_system"
):
    """
    Run the complete AR(1) remote estimation system.
    
    Args:
        n_arms: Number of arms/targets
        system_params: System parameters
        save_dir: Directory to save all results
    """
    print("🚀 STARTING COMPLETE AR(1) REMOTE ESTIMATION SYSTEM")
    print("=" * 80)
    
    # Default system parameters
    if system_params is None:
        system_params = AR1SystemParams(
            a=0.9,           # AR coefficient
            Q=1.0,           # Process noise
            d_max=10,        # Max AoI (small for fast convergence)
            R=[2.0, 0.5],    # Sensor noise variances [cheap, expensive]
            p=[0.7, 0.9]     # Success probabilities [cheap, expensive]
        )
    
    print(f"📋 System Configuration:")
    print(f"   Number of arms: {n_arms}")
    print(f"   AR coefficient: {system_params.a}")
    print(f"   Process noise Q: {system_params.Q}")
    print(f"   Max AoI: {system_params.d_max}")
    print(f"   Sensor parameters: R={system_params.R}, p={system_params.p}")
    print(f"   Results directory: {save_dir}")
    print()
    
    # Create results directory
    results_dir = Path(save_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # ========================================================================
    # STEP 1: Lambda Optimization
    # ========================================================================
    print("🔍 STEP 1: LAMBDA OPTIMIZATION")
    print("-" * 40)
    
    # PPO configuration for lambda optimization
    ppo_config = PPOConfig(
        gamma=0.95,
        lr=1e-3,
        train_iters=8,           # Reduced for faster convergence
        steps_per_rollout=400,   # Smaller rollouts
        minibatch_size=64
    )
    
    # Lambda optimization configuration
    lambda_config = LambdaOptimizationConfig(
        lambda_init=0.0,
        lambda_lr=0.02,          # Moderate learning rate
        max_iterations=25,       # More iterations to observe convergence
        tolerance=0.05,          # Tighter tolerance for better convergence
        budget_per_arm=1.0,      # Budget constraint per arm
        ppo_episodes_per_iteration=40,  # Episodes per iteration
        evaluation_episodes=15   # Evaluation episodes
    )
    
    # Create lambda optimizer
    lambda_optimizer = AR1LambdaOptimizer(
        n_arms=n_arms,
        system_params=system_params,
        ppo_config=ppo_config,
        lambda_config=lambda_config,
        save_dir=str(results_dir / "lambda_optimization")
    )
    
    # Run lambda optimization
    start_time = time.time()
    optimal_lambda, final_q_tables = lambda_optimizer.optimize_lambda()
    lambda_time = time.time() - start_time
    
    print(f"✅ Lambda optimization complete!")
    print(f"   Optimal λ*: {optimal_lambda:.6f}")
    print(f"   Time taken: {lambda_time:.1f} seconds")
    print(f"   Q-tables generated: {len(final_q_tables)}")
    print()
    
    # Plot lambda optimization results [[memory:8468490]]
    lambda_optimizer.plot_results(show_plots=False, save_plots=True)
    
    # ========================================================================
    # STEP 2: NGM Scheduling
    # ========================================================================
    print("📊 STEP 2: NGM SCHEDULING")
    print("-" * 40)
    
    # NGM configuration
    ngm_config = NGMConfig(
        budget_total=n_arms,     # Total budget = number of arms (1 per arm on average)
        action_space=[0, 1, 2],
        q_tables_dir=str(results_dir / "lambda_optimization" / "q_tables")
    )
    
    # Create NGM scheduler
    ngm_scheduler = AR1NGMScheduler(
        n_arms=n_arms,
        system_params=system_params,
        config=ngm_config,
        lambda_star=optimal_lambda
    )
    
    # Test single scheduling decision
    print("\n🎯 Testing Single Scheduling Decision:")
    test_states = {arm_id: np.random.randint(1, system_params.d_max) for arm_id in range(n_arms)}
    print(f"   Input states (AoI): {test_states}")
    
    allocation = ngm_scheduler.schedule(test_states)
    print(f"   NGM allocation: {allocation}")
    print(f"   Total cost: {sum(allocation.values())}/{ngm_config.budget_total}")
    
    # Evaluate NGM performance
    print("\n📈 Evaluating NGM Performance:")
    start_time = time.time()
    ngm_results = ngm_scheduler.evaluate_performance(num_episodes=50)  # Reduced for speed
    ngm_time = time.time() - start_time
    
    print(f"   Evaluation time: {ngm_time:.1f} seconds")
    print()
    
    # Plot Q-tables [[memory:8468490]]
    q_tables_plot_path = results_dir / "ngm_q_tables.png"
    ngm_scheduler.plot_q_tables(save_path=str(q_tables_plot_path))
    
    # Plot AoI vs Reward analysis
    plot_aoi_vs_reward_analysis(
        system_params=system_params,
        optimal_lambda=optimal_lambda,
        save_dir=results_dir
    )
    
    # ========================================================================
    # STEP 3: System Analysis and Visualization
    # ========================================================================
    print("📊 STEP 3: SYSTEM ANALYSIS")
    print("-" * 40)
    
    # Create comprehensive analysis plots
    create_system_analysis_plots(
        lambda_optimizer=lambda_optimizer,
        ngm_results=ngm_results,
        optimal_lambda=optimal_lambda,
        n_arms=n_arms,
        save_dir=results_dir
    )
    
    # ========================================================================
    # STEP 4: Final Summary
    # ========================================================================
    print("\n" + "=" * 80)
    print("🎉 COMPLETE SYSTEM RESULTS")
    print("=" * 80)
    
    print(f"📈 Lambda Optimization Results:")
    print(f"   Optimal λ*: {optimal_lambda:.6f}")
    print(f"   Converged: {len(lambda_optimizer.history['lambda_values']) < lambda_config.max_iterations}")
    print(f"   Final budget gap: {lambda_optimizer.history['budget_gaps'][-1]:.4f}")
    print(f"   Final total usage: {lambda_optimizer.history['total_usage'][-1]:.4f}")
    print(f"   Target budget: {n_arms * lambda_config.budget_per_arm}")
    
    print(f"\n🎯 NGM Scheduling Results:")
    print(f"   Average reward: {ngm_results['average_reward']:.4f} ± {ngm_results['std_reward']:.4f}")
    print(f"   Average cost per step: {ngm_results['average_cost_per_step']:.4f}")
    print(f"   Budget violation rate: {ngm_results['budget_violation_rate']:.1%}")
    
    print(f"\n💾 Results saved to: {results_dir}")
    print(f"   Lambda optimization plots: lambda_optimization/")
    print(f"   Q-tables: lambda_optimization/q_tables/")
    print(f"   NGM Q-table plots: ngm_q_tables.png")
    print(f"   System analysis: system_analysis.png")
    
    print(f"\n⏱️  Total execution time: {lambda_time + ngm_time:.1f} seconds")
    print("\n✅ Complete AR(1) system execution finished successfully!")
    
    return {
        'optimal_lambda': optimal_lambda,
        'lambda_optimizer': lambda_optimizer,
        'ngm_scheduler': ngm_scheduler,
        'ngm_results': ngm_results,
        'system_params': system_params
    }

def create_system_analysis_plots(
    lambda_optimizer,
    ngm_results,
    optimal_lambda,
    n_arms,
    save_dir
):
    """Create comprehensive system analysis plots."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f'AR(1) Complete System Analysis (λ*={optimal_lambda:.4f})', fontsize=16)
    
    history = lambda_optimizer.history
    iterations = history['iterations']
    
    # Plot 1: Lambda convergence
    axes[0, 0].plot(iterations, history['lambda_values'], 'b-o', linewidth=2, markersize=6)
    axes[0, 0].axhline(y=optimal_lambda, color='r', linestyle='--', alpha=0.7, 
                      label=f'λ* = {optimal_lambda:.4f}')
    axes[0, 0].set_xlabel('Iteration')
    axes[0, 0].set_ylabel('λ')
    axes[0, 0].set_title('Lambda Convergence')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Budget constraint satisfaction
    target_budget = n_arms * lambda_optimizer.lambda_config.budget_per_arm
    axes[0, 1].plot(iterations, history['total_usage'], 'g-s', linewidth=2, label='Total Usage')
    axes[0, 1].axhline(y=target_budget, color='r', linestyle='--', linewidth=2, 
                      label=f'Target = {target_budget}')
    axes[0, 1].fill_between(iterations, 
                           [target_budget - lambda_optimizer.lambda_config.tolerance] * len(iterations),
                           [target_budget + lambda_optimizer.lambda_config.tolerance] * len(iterations),
                           alpha=0.2, color='green', label='Tolerance')
    axes[0, 1].set_xlabel('Iteration')
    axes[0, 1].set_ylabel('Usage')
    axes[0, 1].set_title('Budget Constraint Satisfaction')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Reward evolution
    axes[0, 2].plot(iterations, history['total_rewards'], 'm-^', linewidth=2)
    axes[0, 2].set_xlabel('Iteration')
    axes[0, 2].set_ylabel('Total Reward')
    axes[0, 2].set_title('Reward Evolution During Optimization')
    axes[0, 2].grid(True, alpha=0.3)
    
    # Plot 4: Per-arm usage distribution (final iteration)
    if history['arm_usage']:
        final_arm_usage = [history['arm_usage'][arm][-1] for arm in range(n_arms)]
        arm_labels = [f'Arm {i}' for i in range(n_arms)]
        bars = axes[1, 0].bar(arm_labels, final_arm_usage, color=['skyblue', 'lightcoral', 'lightgreen', 'gold'][:n_arms])
        axes[1, 0].axhline(y=lambda_optimizer.lambda_config.budget_per_arm, color='r', linestyle='--', 
                          label=f'Target = {lambda_optimizer.lambda_config.budget_per_arm}')
        axes[1, 0].set_ylabel('Usage per Arm')
        axes[1, 0].set_title('Final Per-Arm Usage Distribution')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, value in zip(bars, final_arm_usage):
            axes[1, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                           f'{value:.2f}', ha='center', va='bottom')
    
    # Plot 5: NGM action distribution
    if 'action_distribution' in ngm_results:
        action_data = []
        action_labels = []
        colors = ['lightblue', 'orange', 'lightgreen']
        
        for arm_id in range(n_arms):
            if arm_id in ngm_results['action_distribution']:
                action_dist = ngm_results['action_distribution'][arm_id]
                for action_idx, prob in enumerate(action_dist):
                    action_data.append(prob)
                    action_labels.append(f'Arm{arm_id}\nAct{action_idx}')
        
        if action_data:
            bars = axes[1, 1].bar(range(len(action_data)), action_data, 
                                 color=[colors[i % 3] for i in range(len(action_data))])
            axes[1, 1].set_xticks(range(len(action_labels)))
            axes[1, 1].set_xticklabels(action_labels, rotation=45, ha='right')
            axes[1, 1].set_ylabel('Action Probability')
            axes[1, 1].set_title('NGM Action Distribution')
            axes[1, 1].grid(True, alpha=0.3)
            
            # Add value labels on bars
            for bar, value in zip(bars, action_data):
                if value > 0.01:  # Only show labels for significant probabilities
                    axes[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                                   f'{value:.2f}', ha='center', va='bottom', fontsize=8)
    
    # Plot 6: System performance metrics
    metrics = ['Avg Reward', 'Avg Cost/Step', 'Violation Rate']
    values = [ngm_results['average_reward'], 
             ngm_results['average_cost_per_step'], 
             ngm_results['budget_violation_rate']]
    
    # Normalize values for visualization (different scales)
    normalized_values = [
        values[0] / max(abs(values[0]), 1),  # Reward (can be negative)
        values[1] / max(values[1], 1),       # Cost
        values[2]                            # Violation rate (already 0-1)
    ]
    
    colors = ['green', 'blue', 'red']
    bars = axes[1, 2].bar(metrics, normalized_values, color=colors, alpha=0.7)
    axes[1, 2].set_ylabel('Normalized Value')
    axes[1, 2].set_title('NGM Performance Metrics')
    axes[1, 2].grid(True, alpha=0.3)
    
    # Add actual values as text
    for bar, actual_val, metric in zip(bars, values, metrics):
        axes[1, 2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                       f'{actual_val:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    
    # Save plot [[memory:8468490]]
    plot_path = save_dir / "system_analysis.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"📊 System analysis plots saved to: {plot_path}")
    
    plt.show()

def plot_aoi_vs_reward_analysis(
    system_params: AR1SystemParams,
    optimal_lambda: float,
    save_dir: Path
):
    """Plot AoI vs Reward analysis showing MSE drop for different actions."""
    print("\n📊 Creating AoI vs Reward Analysis...")
    
    # Create environment to get MSE calculations
    env = AR1RemoteEstimationEnv(
        arm_id=0,
        params=system_params,
        lambda_penalty=optimal_lambda
    )
    
    # AoI range to analyze
    aoi_range = list(range(1, min(system_params.d_max + 1, 16)))
    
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
            
            # Reward = MSE_drop - λ * cost
            bandwidth_cost = env.action_costs[action]
            reward = mse_drop - optimal_lambda * bandwidth_cost
            
            rewards_data[action].append(reward)
            mse_drops[action].append(mse_drop)
    
    # Create plots
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Plot 1: MSE Drop vs AoI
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
    
    # Plot 2: Reward vs AoI (with lambda penalty)
    for action in [0, 1, 2]:
        axes[1].plot(aoi_range, rewards_data[action], 
                    color=colors[action], marker='s', linewidth=2, 
                    label=f'{action_names[action]} (cost={env.action_costs[action]})')
    
    axes[1].set_xlabel('AoI (d)')
    axes[1].set_ylabel(f'Reward = Δ_k(d) - λb(a) (λ={optimal_lambda:.4f})')
    axes[1].set_title('Reward vs AoI (with λ penalty)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # Plot 3: Optimal action vs AoI
    optimal_actions = []
    for i, d in enumerate(aoi_range):
        action_rewards = [rewards_data[action][i] for action in [0, 1, 2]]
        optimal_action = np.argmax(action_rewards)
        optimal_actions.append(optimal_action)
    
    axes[2].step(aoi_range, optimal_actions, where='mid', linewidth=3, color='purple')
    axes[2].set_xlabel('AoI (d)')
    axes[2].set_ylabel('Optimal Action')
    axes[2].set_title(f'Optimal Policy vs AoI (λ*={optimal_lambda:.4f})')
    axes[2].set_yticks([0, 1, 2])
    axes[2].set_yticklabels(['Idle', 'Sensor k4', 'Sensor k8'])
    axes[2].grid(True, alpha=0.3)
    
    plt.suptitle(f'AoI vs Reward Analysis (AR coeff={system_params.a}, Q={system_params.Q})', fontsize=14)
    plt.tight_layout()
    
    # Save plot
    plot_path = save_dir / "aoi_vs_reward_analysis.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"📊 AoI vs Reward analysis saved to: {plot_path}")
    
    plt.show()
    
    # Print numerical analysis
    print("\n📋 AoI vs Reward Numerical Analysis:")
    print(f"λ* = {optimal_lambda:.6f}")
    print(f"System: a={system_params.a}, Q={system_params.Q}, R={system_params.R}, p={system_params.p}")
    print(f"\n{'AoI':>4} {'MSE_drop_0':>12} {'MSE_drop_1':>12} {'MSE_drop_2':>12} {'Reward_0':>10} {'Reward_1':>10} {'Reward_2':>10} {'Optimal':>8}")
    print(f"{'d':>4} {'Δ_0(d)':>12} {'Δ_1(d)':>12} {'Δ_2(d)':>12} {'r_0':>10} {'r_1':>10} {'r_2':>10} {'Action':>8}")
    print("-" * 88)
    
    for i, d in enumerate(aoi_range[:8]):  # Show first 8 AoI values
        mse_0, mse_1, mse_2 = mse_drops[0][i], mse_drops[1][i], mse_drops[2][i]
        r_0, r_1, r_2 = rewards_data[0][i], rewards_data[1][i], rewards_data[2][i]
        opt_action = optimal_actions[i]
        
        print(f"{d:4d} {mse_0:12.6f} {mse_1:12.6f} {mse_2:12.6f} {r_0:10.4f} {r_1:10.4f} {r_2:10.4f} {opt_action:8d}")

def main():
    """Run the complete AR(1) system."""
    # System configuration
    system_params = AR1SystemParams(
        a=0.9,           # Stable AR process
        Q=1.0,           # Process noise
        d_max=8,         # Small state space for fast convergence
        R=[2.0, 0.5],    # Sensor noise: [cheap/noisy, expensive/accurate]
        p=[0.7, 0.9]     # Success probabilities: [cheap, expensive]
    )
    
    # Run complete system
    results = run_complete_ar1_system(
        n_arms=3,
        system_params=system_params,
        save_dir="results/ar1_complete_system"
    )
    
    # Additional analysis
    print("\n🔍 ADDITIONAL ANALYSIS:")
    print("-" * 40)
    
    # Show Q-table values for first few states
    print("📋 Sample Q-values from Arm 0:")
    q_table_arm0 = results['ngm_scheduler'].q_tables[0]
    states = q_table_arm0['states'][:5]  # First 5 states
    q_values = q_table_arm0['q_values'][:5]
    
    print(f"   {'State':>5} {'Q(s,0)':>8} {'Q(s,1)':>8} {'Q(s,2)':>8} {'Optimal':>8}")
    print(f"   {'-'*5} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
    
    for i, (state, q_vals) in enumerate(zip(states, q_values)):
        optimal_action = np.argmax(q_vals)
        print(f"   {state:5d} {q_vals[0]:8.3f} {q_vals[1]:8.3f} {q_vals[2]:8.3f} {optimal_action:8d}")
    
    print("\n🎯 Net-gain analysis (Q(s,a) - Q(s,0)) for Arm 0:")
    print(f"   {'State':>5} {'Net-gain(1)':>12} {'Net-gain(2)':>12}")
    print(f"   {'-'*5} {'-'*12} {'-'*12}")
    
    for i, (state, q_vals) in enumerate(zip(states, q_values)):
        net_gain_1 = q_vals[1] - q_vals[0]
        net_gain_2 = q_vals[2] - q_vals[0]
        print(f"   {state:5d} {net_gain_1:12.4f} {net_gain_2:12.4f}")

if __name__ == "__main__":
    main()
