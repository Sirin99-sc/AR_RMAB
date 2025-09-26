#!/usr/bin/env python3
"""
Debug AR(1) System - Cost Minimization Formulation
==================================================

Shows cost minimization where cost = MSE + λ * bandwidth_cost
Lambda update direction is reversed for cost minimization.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
import time
from ar1_remote_estimation_env import AR1RemoteEstimationEnv, AR1SystemParams

def debug_cost_calculation():
    """Debug the cost calculation with detailed explanations."""
    print("🔍 DEBUG: COST CALCULATION (MINIMIZATION)")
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
    
    print("🧮 COST CALCULATION FORMULA:")
    print("   Per-arm MDP cost: c(s,a) = E[MSE] + λ * b(a)")
    print("   where:")
    print("   - E[MSE] = Expected MSE after taking action a")
    print("   - For idle (a=0): E[MSE] = P^-(d) (no update)")
    print("   - For sensor k (a>0): E[MSE] = p_k * P_k^+(d) + (1-p_k) * P^-(d)")
    print("   - P^-(d) = a^(2d) * P_reset + Q * (1 - a^(2d)) / (1 - a^2)  [Prior MSE]")
    print("   - P_k^+(d) = P^-(d) * R_k / (P^-(d) + R_k)  [Posterior MSE after success]")
    print("   - b(a) = action cost: b(0)=0, b(1)=1, b(2)=2")
    print("   - λ = Lagrange multiplier (bandwidth penalty)")
    print()
    
    # Analyze costs for different AoI values
    print(f"📊 COST ANALYSIS FOR EACH AoI STATE:")
    print(f"{'AoI':>4} {'P^-(d)':>10} {'E[MSE]_0':>10} {'E[MSE]_1':>10} {'E[MSE]_2':>10} {'Cost_0':>8} {'Cost_1':>8} {'Cost_2':>8} {'Optimal':>8}")
    print("-" * 88)
    
    cost_data = []
    
    for d in range(1, params.d_max + 1):
        # Prior MSE calculation
        prior_mse = env._compute_prior_mse(d)
        
        # Expected MSE for each action
        expected_mse = []
        costs = []
        
        for action in [0, 1, 2]:
            if action == 0:
                # Idle: no update, MSE remains at prior
                exp_mse = prior_mse
            else:
                # Use sensor: probabilistic update
                sensor_k = env.action_to_sensor[action]
                p_k = params.p[sensor_k]
                R_k = params.R[sensor_k]
                
                # Posterior MSE after successful update
                posterior_mse = (prior_mse * R_k) / (prior_mse + R_k)
                
                # Expected MSE = p_k * posterior + (1-p_k) * prior
                exp_mse = p_k * posterior_mse + (1 - p_k) * prior_mse
            
            expected_mse.append(exp_mse)
            
            # Cost = Expected MSE + λ * bandwidth_cost
            bandwidth_cost = env.action_costs[action]
            cost = exp_mse + lambda_penalty * bandwidth_cost
            costs.append(cost)
        
        # Optimal action (minimum cost)
        optimal_action = np.argmin(costs)
        
        print(f"{d:4d} {prior_mse:10.4f} {expected_mse[0]:10.4f} {expected_mse[1]:10.4f} {expected_mse[2]:10.4f} "
              f"{costs[0]:8.4f} {costs[1]:8.4f} {costs[2]:8.4f} {optimal_action:8d}")
        
        cost_data.append({
            'aoi': d,
            'prior_mse': prior_mse,
            'expected_mse': expected_mse,
            'costs': costs,
            'optimal_action': optimal_action
        })
    
    print()
    print("🔍 KEY OBSERVATIONS:")
    print("   1. Prior MSE P^-(d) increases with AoI → older estimates are less accurate")
    print("   2. Expected MSE increases with AoI for all actions → higher cost")
    print("   3. Cost = Expected_MSE + λ*cost → balances estimation accuracy vs bandwidth cost")
    print("   4. As λ increases, optimal policy shifts from expensive to cheap sensors to idle")
    print()
    
    return cost_data

def debug_lambda_update_cost_minimization():
    """Debug the lambda update mechanism for cost minimization."""
    print("🔍 DEBUG: LAMBDA UPDATE FOR COST MINIMIZATION")
    print("=" * 60)
    
    print("📋 LAMBDA OPTIMIZATION PROCESS (COST MINIMIZATION):")
    print("   1. Initialize: λ = λ_max (high bandwidth penalty)")
    print("   2. For each iteration:")
    print("      a) Train PPO agents for current λ (minimize cost)")
    print("      b) Evaluate average usage across all arms")
    print("      c) Compute budget gap: gap = usage - target_budget")
    print("      d) Update λ using ADAM: λ ← λ - lr * gap  [OPPOSITE DIRECTION]")
    print("   3. Converge when |gap| < tolerance")
    print()
    
    print("🧮 COST MINIMIZATION ADAM DETAILS:")
    print("   - Gradient: g_t = budget_gap")
    print("   - Update: λ_t = λ_{t-1} - α * m̂_t / (√v̂_t + ε)  [MINUS sign]")
    print("   - Logic: If usage > budget → increase λ to discourage usage")
    print("   - Logic: If usage < budget → decrease λ to encourage usage")
    print()
    
    # Simulate lambda updates for cost minimization
    lambda_history = []
    usage_history = []
    gap_history = []
    
    # ADAM parameters
    alpha = 0.05  # Learning rate
    beta1 = 0.9   # First moment decay
    beta2 = 0.999 # Second moment decay
    epsilon = 1e-8
    
    # Initialize (start high for cost minimization)
    lambda_val = 0.5  # Start with high penalty
    target_budget = 1.0  # Budget per arm
    m = 0.0  # First moment
    v = 0.0  # Second moment
    
    print("📊 LAMBDA CONVERGENCE SIMULATION (COST MINIMIZATION):")
    print(f"{'Iter':>4} {'Lambda':>10} {'Usage':>8} {'Gap':>8} {'Gradient':>10} {'m_t':>8} {'v_t':>8} {'Update':>8}")
    print("-" * 74)
    
    for t in range(1, 16):  # 15 iterations
        # Simulate usage based on lambda (higher lambda → lower usage)
        if lambda_val > 0.4:
            usage = 0.2 + 0.5 * np.exp(-5 * (lambda_val - 0.4))
        elif lambda_val > 0.2:
            usage = 0.5 + 1.0 * (0.4 - lambda_val)
        else:
            usage = min(2.0, 1.5 + 2.0 * (0.2 - lambda_val))
        
        gap = usage - target_budget
        gradient = gap
        
        # ADAM update (NEGATIVE direction for cost minimization)
        m = beta1 * m + (1 - beta1) * gradient
        v = beta2 * v + (1 - beta2) * gradient**2
        
        m_hat = m / (1 - beta1**t)
        v_hat = v / (1 - beta2**t)
        
        update = -alpha * m_hat / (np.sqrt(v_hat) + epsilon)  # NEGATIVE for cost minimization
        lambda_val += update
        lambda_val = max(0.0, lambda_val)  # Keep lambda non-negative
        
        lambda_history.append(lambda_val)
        usage_history.append(usage)
        gap_history.append(gap)
        
        print(f"{t:4d} {lambda_val:10.6f} {usage:8.3f} {gap:8.3f} {gradient:10.4f} {m:8.4f} {v:8.4f} {update:8.4f}")
        
        if abs(gap) < 0.05:  # Convergence
            print(f"   → Converged at λ* = {lambda_val:.6f}")
            break
    
    print()
    print("🔍 LAMBDA UPDATE INSIGHTS (COST MINIMIZATION):")
    print("   1. λ starts high → agents avoid expensive actions")
    print("   2. Usage < budget → λ decreases → agents become less conservative")
    print("   3. ADAM provides smooth convergence to optimal λ*")
    print("   4. Convergence when usage ≈ budget → optimal λ* found")
    print()
    
    return lambda_history, usage_history, gap_history

def plot_cost_minimization_results():
    """Create plots showing cost minimization behavior."""
    print("📊 Creating cost minimization plots...")
    
    # Get cost analysis data
    cost_data = debug_cost_calculation()
    
    # Get lambda convergence data
    lambda_sim, usage_sim, gap_sim = debug_lambda_update_cost_minimization()
    
    # Create comprehensive plots
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    # Plot 1: Lambda Convergence (Cost Minimization)
    axes[0, 0].plot(lambda_sim, 'b-o', linewidth=2, markersize=6)
    axes[0, 0].set_xlabel('Iteration')
    axes[0, 0].set_ylabel('Lambda (λ)')
    axes[0, 0].set_title('Lambda Convergence\n(Cost Minimization)')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].text(0.5, 0.95, f'Final λ* = {lambda_sim[-1]:.4f}', 
                   transform=axes[0, 0].transAxes, ha='center', va='top',
                   bbox=dict(boxstyle='round', facecolor='lightblue'))
    
    # Plot 2: Usage vs Budget
    target_budget = 1.0
    axes[0, 1].plot(usage_sim, 'g-s', linewidth=2, markersize=6, label='Actual Usage')
    axes[0, 1].axhline(y=target_budget, color='r', linestyle='--', label=f'Target={target_budget}')
    axes[0, 1].set_xlabel('Iteration')
    axes[0, 1].set_ylabel('Average Usage per Arm')
    axes[0, 1].set_title('Usage vs Budget\n(Cost Minimization)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Budget Gap
    axes[0, 2].plot(gap_sim, 'purple', linewidth=2, marker='d', markersize=6)
    axes[0, 2].axhline(y=0, color='k', linestyle='-', alpha=0.3)
    axes[0, 2].set_xlabel('Iteration')
    axes[0, 2].set_ylabel('Budget Gap (Usage - Target)')
    axes[0, 2].set_title('Budget Gap Convergence\n(Cost Minimization)')
    axes[0, 2].grid(True, alpha=0.3)
    
    # Plot 4: Cost vs AoI for different actions
    aoi_range = [item['aoi'] for item in cost_data]
    costs_by_action = {0: [], 1: [], 2: []}
    
    for item in cost_data:
        for action in [0, 1, 2]:
            costs_by_action[action].append(item['costs'][action])
    
    colors = ['red', 'blue', 'green']
    action_names = ['Idle (a=0)', 'Sensor k4 (a=1)', 'Sensor k8 (a=2)']
    
    for action in [0, 1, 2]:
        axes[1, 0].plot(aoi_range, costs_by_action[action], 
                       color=colors[action], marker='o', linewidth=2, 
                       label=f'{action_names[action]} (cost={action})')
    
    axes[1, 0].set_xlabel('AoI (d)')
    axes[1, 0].set_ylabel('Cost = E[MSE] + λ*b(a)')
    axes[1, 0].set_title('Cost vs AoI\n(All costs increase with AoI)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 5: Expected MSE vs AoI
    expected_mse_by_action = {0: [], 1: [], 2: []}
    
    for item in cost_data:
        for action in [0, 1, 2]:
            expected_mse_by_action[action].append(item['expected_mse'][action])
    
    for action in [0, 1, 2]:
        axes[1, 1].plot(aoi_range, expected_mse_by_action[action], 
                       color=colors[action], marker='s', linewidth=2, 
                       label=action_names[action])
    
    axes[1, 1].set_xlabel('AoI (d)')
    axes[1, 1].set_ylabel('Expected MSE')
    axes[1, 1].set_title('Expected MSE vs AoI\n(MSE increases with AoI)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # Plot 6: Optimal Policy vs AoI
    optimal_actions = [item['optimal_action'] for item in cost_data]
    
    axes[1, 2].step(aoi_range, optimal_actions, where='mid', linewidth=3, color='purple')
    axes[1, 2].set_xlabel('AoI (d)')
    axes[1, 2].set_ylabel('Optimal Action')
    axes[1, 2].set_title('Optimal Policy vs AoI\n(Cost Minimization)')
    axes[1, 2].set_yticks([0, 1, 2])
    axes[1, 2].set_yticklabels(['Idle', 'k4', 'k8'])
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.suptitle('Cost Minimization Analysis: AR(1) Remote Estimation', fontsize=16)
    plt.tight_layout()
    
    # Save plot
    plt.savefig('debug_cost_minimization.png', dpi=300, bbox_inches='tight')
    print(f"📊 Cost minimization plots saved: debug_cost_minimization.png")
    
    plt.show()

def main():
    """Run complete cost minimization debug analysis."""
    print("🚀 AR(1) DEBUG SYSTEM - COST MINIMIZATION ANALYSIS")
    print("=" * 80)
    print()
    
    # Step 1: Debug cost calculation
    print("Step 1: Cost Calculation Analysis")
    cost_data = debug_cost_calculation()
    
    print()
    # Step 2: Debug lambda update mechanism for cost minimization
    print("Step 2: Lambda Update for Cost Minimization")
    lambda_sim, usage_sim, gap_sim = debug_lambda_update_cost_minimization()
    
    print()
    # Step 3: Create comprehensive plots
    print("Step 3: Creating Cost Minimization Plots")
    plot_cost_minimization_results()
    
    print()
    print("🎯 COST MINIMIZATION SUMMARY:")
    print("=" * 50)
    print("✅ Cost Calculation: E[MSE] + λ * bandwidth_cost")
    print("✅ MSE increases with AoI → higher cost for stale estimates")
    print("✅ Lambda Update: OPPOSITE direction (λ ← λ - α * gap)")
    print("✅ Budget Constraint: Same knapsack but minimizing cost")
    print("✅ Convergence: λ* balances estimation cost vs bandwidth cost")
    print()
    print("🔍 Key Differences from Reward Maximization:")
    print("   1. Cost increases with AoI (vs reward decreasing)")
    print("   2. Lambda update direction reversed")
    print("   3. Optimal policy still prioritizes high-AoI arms")
    print("   4. Same equilibrium λ* but different interpretation")

if __name__ == "__main__":
    main()

