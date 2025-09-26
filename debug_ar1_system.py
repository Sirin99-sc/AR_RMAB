#!/usr/bin/env python3
"""
Debug AR(1) System - Small Scale with Detailed Analysis
======================================================

Shows exactly how reward, lambda update, and budget work for each per-arm PPO.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
import time
from ar1_remote_estimation_env import AR1RemoteEstimationEnv, AR1SystemParams
from ar1_lambda_optimization import AR1LambdaOptimizer, LambdaOptimizationConfig
from ar1_ppo_training import PPOConfig

def debug_reward_calculation():
    """Debug the reward calculation with detailed explanations."""
    print("🔍 DEBUG: REWARD CALCULATION")
    print("=" * 60)
    
    # System parameters
    params = AR1SystemParams(
        a=0.9,           # AR coefficient
        Q=1.0,           # Process noise variance  
        d_max=6,         # Small max AoI for fast execution
        R=[2.0, 0.5],    # Sensor noise variances [k4, k8]
        p=[0.7, 0.9],    # Success probabilities [k4, k8]
        P_reset=0.1      # Posterior MSE after success
    )
    
    lambda_penalty = 0.15  # Example lambda value
    
    print(f"📋 System Parameters:")
    print(f"   AR coefficient: a = {params.a}")
    print(f"   Process noise: Q = {params.Q}")
    print(f"   Max AoI: d_max = {params.d_max}")
    print(f"   Sensor k4: R = {params.R[0]}, p = {params.p[0]} (cheaper, noisier)")
    print(f"   Sensor k8: R = {params.R[1]}, p = {params.p[1]} (expensive, accurate)")
    print(f"   P_reset: {params.P_reset}")
    print(f"   Lambda penalty: λ = {lambda_penalty}")
    print()
    
    # Create environment
    env = AR1RemoteEstimationEnv(arm_id=0, params=params, lambda_penalty=lambda_penalty)
    
    print("🧮 REWARD CALCULATION FORMULA:")
    print("   Per-arm MDP reward: r(s,a) = Δ_k(d) - λ * b(a)")
    print("   where:")
    print("   - Δ_k(d) = p_k * (P^-(d))^2 / (P^-(d) + R_k)  [Expected MSE drop]")
    print("   - P^-(d) = a^(2d) * P_reset + Q * (1 - a^(2d)) / (1 - a^2)  [Prior MSE]")
    print("   - b(a) = action cost: b(0)=0, b(1)=1, b(2)=2")
    print("   - λ = Lagrange multiplier (bandwidth penalty)")
    print()
    
    # Analyze rewards for different AoI values
    print(f"📊 REWARD ANALYSIS FOR EACH AoI STATE:")
    print(f"{'AoI':>4} {'P^-(d)':>10} {'Δ_k4(d)':>10} {'Δ_k8(d)':>10} {'r(d,0)':>8} {'r(d,1)':>8} {'r(d,2)':>8} {'Optimal':>8}")
    print("-" * 76)
    
    reward_data = []
    
    for d in range(1, params.d_max + 1):
        # Prior MSE calculation
        prior_mse = env._compute_prior_mse(d)
        
        # MSE drops for each sensor
        mse_drop_k4 = env._compute_expected_mse_drop(d, 0) if len(params.R) > 0 else 0
        mse_drop_k8 = env._compute_expected_mse_drop(d, 1) if len(params.R) > 1 else 0
        
        # Rewards for each action
        reward_idle = 0.0 - lambda_penalty * 0  # Action 0: idle
        reward_k4 = mse_drop_k4 - lambda_penalty * 1  # Action 1: sensor k4
        reward_k8 = mse_drop_k8 - lambda_penalty * 2  # Action 2: sensor k8
        
        # Optimal action
        rewards = [reward_idle, reward_k4, reward_k8]
        optimal_action = np.argmax(rewards)
        
        print(f"{d:4d} {prior_mse:10.4f} {mse_drop_k4:10.4f} {mse_drop_k8:10.4f} "
              f"{reward_idle:8.4f} {reward_k4:8.4f} {reward_k8:8.4f} {optimal_action:8d}")
        
        reward_data.append({
            'aoi': d,
            'prior_mse': prior_mse,
            'mse_drops': [0, mse_drop_k4, mse_drop_k8],
            'rewards': rewards,
            'optimal_action': optimal_action
        })
    
    print()
    print("🔍 KEY OBSERVATIONS:")
    print("   1. Prior MSE P^-(d) increases with AoI → older estimates are less accurate")
    print("   2. MSE drops Δ_k(d) increase with AoI → more benefit from updating stale estimates")
    print("   3. Reward = MSE_benefit - λ*cost → balances information gain vs bandwidth cost")
    print("   4. As λ increases, optimal policy shifts from expensive to cheap sensors to idle")
    print()
    
    return reward_data

def debug_lambda_update():
    """Debug the lambda update mechanism with ADAM optimizer."""
    print("🔍 DEBUG: LAMBDA UPDATE MECHANISM")
    print("=" * 60)
    
    print("📋 LAMBDA OPTIMIZATION PROCESS:")
    print("   1. Initialize: λ = 0 (no bandwidth penalty)")
    print("   2. For each iteration:")
    print("      a) Train PPO agents for current λ")
    print("      b) Evaluate average usage across all arms")
    print("      c) Compute budget gap: gap = usage - target_budget")
    print("      d) Update λ using ADAM: λ ← λ + lr * gap")
    print("   3. Converge when |gap| < tolerance")
    print()
    
    print("🧮 ADAM OPTIMIZER DETAILS:")
    print("   - Gradient: g_t = budget_gap")
    print("   - First moment: m_t = β1*m_{t-1} + (1-β1)*g_t")
    print("   - Second moment: v_t = β2*v_{t-1} + (1-β2)*g_t^2")
    print("   - Bias correction: m̂_t = m_t/(1-β1^t), v̂_t = v_t/(1-β2^t)")
    print("   - Update: λ_t = λ_{t-1} + α * m̂_t / (√v̂_t + ε)")
    print()
    
    # Simulate lambda updates
    lambda_history = []
    usage_history = []
    gap_history = []
    
    # ADAM parameters
    alpha = 0.05  # Learning rate
    beta1 = 0.9   # First moment decay
    beta2 = 0.999 # Second moment decay
    epsilon = 1e-8
    
    # Initialize
    lambda_val = 0.0
    target_budget = 1.0  # Budget per arm
    m = 0.0  # First moment
    v = 0.0  # Second moment
    
    print("📊 LAMBDA CONVERGENCE SIMULATION:")
    print(f"{'Iter':>4} {'Lambda':>10} {'Usage':>8} {'Gap':>8} {'Gradient':>10} {'m_t':>8} {'v_t':>8} {'Update':>8}")
    print("-" * 74)
    
    for t in range(1, 16):  # 15 iterations
        # Simulate usage based on lambda (higher lambda → lower usage)
        # This is a simplified model for demonstration
        if lambda_val < 0.1:
            usage = 2.0 - 0.5 * lambda_val
        elif lambda_val < 0.3:
            usage = 1.8 - 2.0 * lambda_val
        else:
            usage = max(0.2, 1.2 - 1.5 * lambda_val)
        
        gap = usage - target_budget
        gradient = gap
        
        # ADAM update
        m = beta1 * m + (1 - beta1) * gradient
        v = beta2 * v + (1 - beta2) * gradient**2
        
        m_hat = m / (1 - beta1**t)
        v_hat = v / (1 - beta2**t)
        
        update = alpha * m_hat / (np.sqrt(v_hat) + epsilon)
        lambda_val += update
        
        lambda_history.append(lambda_val)
        usage_history.append(usage)
        gap_history.append(gap)
        
        print(f"{t:4d} {lambda_val:10.6f} {usage:8.3f} {gap:8.3f} {gradient:10.4f} {m:8.4f} {v:8.4f} {update:8.4f}")
        
        if abs(gap) < 0.05:  # Convergence
            print(f"   → Converged at λ* = {lambda_val:.6f}")
            break
    
    print()
    print("🔍 LAMBDA UPDATE INSIGHTS:")
    print("   1. λ starts at 0 → agents use expensive actions freely")
    print("   2. Usage > budget → λ increases → agents become more conservative")
    print("   3. ADAM provides smooth, adaptive learning rate")
    print("   4. Convergence when usage ≈ budget → optimal λ* found")
    print()
    
    return lambda_history, usage_history, gap_history

def debug_budget_mechanism():
    """Debug how the budget constraint works."""
    print("🔍 DEBUG: BUDGET MECHANISM")
    print("=" * 60)
    
    print("📋 BUDGET CONSTRAINT EXPLANATION:")
    print("   - Total budget B_total = 3.0 symbols per time slot")
    print("   - Per-arm budget = B_total / N_arms = 3.0 / 3 = 1.0 symbols per arm")
    print("   - Action costs: idle=0, sensor_k4=1, sensor_k8=2 symbols")
    print("   - NGM solves knapsack: maximize net-gain subject to budget")
    print()
    
    # Example budget allocation
    print("🧮 EXAMPLE BUDGET ALLOCATION:")
    print("   Scenario: 3 arms with AoI states [2, 4, 1]")
    print("   Q-values (example):")
    print("     Arm 0: Q(2,0)=0.0, Q(2,1)=1.5, Q(2,2)=2.8")
    print("     Arm 1: Q(4,0)=0.0, Q(4,1)=3.2, Q(4,2)=5.1")
    print("     Arm 2: Q(1,0)=0.0, Q(1,1)=0.8, Q(1,2)=1.2")
    print()
    
    print("   Net-gains (Q(s,a) - Q(s,0)):")
    print("     Arm 0: action 1 → 1.5, action 2 → 2.8")
    print("     Arm 1: action 1 → 3.2, action 2 → 5.1")
    print("     Arm 2: action 1 → 0.8, action 2 → 1.2")
    print()
    
    print("   Multiple Choice Knapsack Solution:")
    print("     Option 1: [Arm0→0, Arm1→2, Arm2→1] cost=3, gain=5.1+0.8=5.9")
    print("     Option 2: [Arm0→1, Arm1→1, Arm2→1] cost=3, gain=1.5+3.2+0.8=5.5")
    print("     Option 3: [Arm0→2, Arm1→1, Arm2→0] cost=3, gain=2.8+3.2+0.0=6.0 ← OPTIMAL")
    print()
    
    print("🔍 BUDGET INSIGHTS:")
    print("   1. Budget forces resource allocation decisions")
    print("   2. Higher AoI arms typically get priority (higher net-gain)")
    print("   3. Knapsack finds globally optimal allocation")
    print("   4. λ* ensures long-term average usage = budget")
    print()

def run_debug_ppo_training():
    """Run small-scale PPO training with debug output."""
    print("🔍 DEBUG: PPO TRAINING FOR PER-ARM MDP")
    print("=" * 60)
    
    # Small system for fast execution
    params = AR1SystemParams(
        a=0.9, Q=1.0, d_max=4, R=[2.0, 0.5], p=[0.7, 0.9], P_reset=0.1
    )
    
    n_arms = 2  # Only 2 arms for speed
    
    # Fast PPO config
    ppo_config = PPOConfig(
        gamma=0.95,
        lr=3e-4,
        train_iters=3,           # Very few iterations
        steps_per_rollout=100,   # Small rollouts
        minibatch_size=32
    )
    
    # Lambda optimization config
    lambda_config = LambdaOptimizationConfig(
        lambda_init=0.0,
        lambda_lr=0.1,           # High learning rate for fast convergence
        max_iterations=8,        # Few iterations
        tolerance=0.2,           # Relaxed tolerance
        budget_per_arm=1.0,
        ppo_episodes_per_iteration=10,  # Very few episodes
        evaluation_episodes=5    # Few evaluation episodes
    )
    
    print(f"📋 Debug Configuration:")
    print(f"   Arms: {n_arms}")
    print(f"   Max AoI: {params.d_max}")
    print(f"   PPO episodes per iteration: {lambda_config.ppo_episodes_per_iteration}")
    print(f"   Lambda iterations: {lambda_config.max_iterations}")
    print(f"   Budget per arm: {lambda_config.budget_per_arm}")
    print()
    
    # Create optimizer
    optimizer = AR1LambdaOptimizer(
        n_arms=n_arms,
        system_params=params,
        ppo_config=ppo_config,
        lambda_config=lambda_config,
        save_dir="debug_results"
    )
    
    print("🚀 Starting Debug Lambda Optimization...")
    print()
    
    # Run optimization with detailed tracking
    start_time = time.time()
    optimal_lambda, results = optimizer.optimize_lambda()
    end_time = time.time()
    
    print(f"✅ Debug optimization completed in {end_time - start_time:.1f} seconds")
    print(f"   Optimal λ* = {optimal_lambda:.6f}")
    print()
    
    return results, params, optimal_lambda

def plot_debug_results(results, params, optimal_lambda):
    """Create debug plots showing reward, lambda, and budget behavior."""
    print("📊 Creating debug plots...")
    
    lambda_history = results[1]['lambda_history'] if isinstance(results, tuple) else results['lambda_history']
    usage_history = results[1]['usage_history'] if isinstance(results, tuple) else results['usage_history'] 
    reward_history = results[1]['reward_history'] if isinstance(results, tuple) else results['reward_history']
    
    # Create comprehensive debug plots
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    # Plot 1: Lambda Convergence
    axes[0, 0].plot(lambda_history, 'b-o', linewidth=2, markersize=6)
    axes[0, 0].axhline(y=optimal_lambda, color='r', linestyle='--', label=f'λ*={optimal_lambda:.4f}')
    axes[0, 0].set_xlabel('Iteration')
    axes[0, 0].set_ylabel('Lambda (λ)')
    axes[0, 0].set_title('Lambda Convergence')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Usage vs Budget
    target_budget = 1.0
    axes[0, 1].plot(usage_history, 'g-s', linewidth=2, markersize=6, label='Actual Usage')
    axes[0, 1].axhline(y=target_budget, color='r', linestyle='--', label=f'Target={target_budget}')
    axes[0, 1].set_xlabel('Iteration')
    axes[0, 1].set_ylabel('Average Usage per Arm')
    axes[0, 1].set_title('Usage vs Budget')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Reward Evolution
    axes[0, 2].plot(reward_history, 'r-^', linewidth=2, markersize=6)
    axes[0, 2].set_xlabel('Iteration')
    axes[0, 2].set_ylabel('Average Reward')
    axes[0, 2].set_title('Reward Evolution')
    axes[0, 2].grid(True, alpha=0.3)
    
    # Plot 4: Budget Gap
    budget_gaps = [usage - target_budget for usage in usage_history]
    axes[1, 0].plot(budget_gaps, 'purple', linewidth=2, marker='d', markersize=6)
    axes[1, 0].axhline(y=0, color='k', linestyle='-', alpha=0.3)
    axes[1, 0].set_xlabel('Iteration')
    axes[1, 0].set_ylabel('Budget Gap (Usage - Target)')
    axes[1, 0].set_title('Budget Gap Convergence')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 5: Reward vs AoI for optimal lambda
    aoi_range = list(range(1, params.d_max + 1))
    env = AR1RemoteEstimationEnv(arm_id=0, params=params, lambda_penalty=optimal_lambda)
    
    rewards_by_action = {0: [], 1: [], 2: []}
    for d in aoi_range:
        for action in [0, 1, 2]:
            if action == 0:
                mse_drop = 0.0
            else:
                sensor_k = env.action_to_sensor[action]
                mse_drop = env._compute_expected_mse_drop(d, sensor_k)
            
            reward = mse_drop - optimal_lambda * env.action_costs[action]
            rewards_by_action[action].append(reward)
    
    colors = ['red', 'blue', 'green']
    action_names = ['Idle', 'Sensor k4', 'Sensor k8']
    for action in [0, 1, 2]:
        axes[1, 1].plot(aoi_range, rewards_by_action[action], 
                       color=colors[action], marker='o', linewidth=2, 
                       label=f'{action_names[action]} (cost={action})')
    
    axes[1, 1].set_xlabel('AoI (d)')
    axes[1, 1].set_ylabel(f'Reward (λ*={optimal_lambda:.3f})')
    axes[1, 1].set_title('Reward vs AoI at Optimal λ*')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # Plot 6: Optimal Policy
    optimal_actions = []
    for i, d in enumerate(aoi_range):
        action_rewards = [rewards_by_action[action][i] for action in [0, 1, 2]]
        optimal_action = np.argmax(action_rewards)
        optimal_actions.append(optimal_action)
    
    axes[1, 2].step(aoi_range, optimal_actions, where='mid', linewidth=3, color='purple')
    axes[1, 2].set_xlabel('AoI (d)')
    axes[1, 2].set_ylabel('Optimal Action')
    axes[1, 2].set_title(f'Optimal Policy (λ*={optimal_lambda:.3f})')
    axes[1, 2].set_yticks([0, 1, 2])
    axes[1, 2].set_yticklabels(['Idle', 'k4', 'k8'])
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.suptitle('Debug Analysis: Reward, Lambda Update, and Budget Behavior', fontsize=16)
    plt.tight_layout()
    
    # Save plot
    plt.savefig('debug_ar1_analysis.png', dpi=300, bbox_inches='tight')
    print(f"📊 Debug plots saved: debug_ar1_analysis.png")
    
    plt.show()

def main():
    """Run complete debug analysis."""
    print("🚀 AR(1) DEBUG SYSTEM - DETAILED ANALYSIS")
    print("=" * 80)
    print()
    
    # Step 1: Debug reward calculation
    reward_data = debug_reward_calculation()
    
    print()
    # Step 2: Debug lambda update mechanism  
    lambda_sim, usage_sim, gap_sim = debug_lambda_update()
    
    print()
    # Step 3: Debug budget mechanism
    debug_budget_mechanism()
    
    print()
    # Step 4: Run actual PPO training (small scale)
    results, params, optimal_lambda = run_debug_ppo_training()
    
    print()
    # Step 5: Create debug plots
    plot_debug_results(results, params, optimal_lambda)
    
    print()
    print("🎯 DEBUG SUMMARY:")
    print("=" * 40)
    print("✅ Reward Calculation: MSE drop - λ * bandwidth cost")
    print("✅ Lambda Update: ADAM optimizer minimizes budget gap")
    print("✅ Budget Constraint: Knapsack allocation with total budget limit")
    print("✅ Convergence: λ* balances information gain vs resource usage")
    print()
    print("🔍 Key Insights:")
    print("   1. Higher AoI → higher MSE drop → higher reward (before λ penalty)")
    print("   2. λ increases when usage > budget → agents become conservative")
    print("   3. λ* is the equilibrium where average usage = budget")
    print("   4. NGM uses Q-tables from λ* to make optimal scheduling decisions")

if __name__ == "__main__":
    main()
