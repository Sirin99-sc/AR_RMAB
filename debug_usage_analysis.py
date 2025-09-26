#!/usr/bin/env python3
"""
Debug Usage Analysis - Why usage doesn't reach 1.0
==================================================
"""

import numpy as np
import matplotlib.pyplot as plt
from ar1_remote_estimation_env import AR1RemoteEstimationEnv, AR1SystemParams

def analyze_optimal_actions_vs_lambda():
    """Analyze optimal actions for different lambda values."""
    print("🔍 ANALYZING OPTIMAL ACTIONS VS LAMBDA")
    print("=" * 60)
    
    # System parameters
    params = AR1SystemParams(
        a=0.9, Q=1.0, d_max=6, R=[2.0, 0.5], p=[0.7, 0.9], P_reset=0.1
    )
    
    # Range of lambda values
    lambda_values = np.linspace(0.0, 1.5, 16)
    aoi_values = [1, 2, 3, 4, 5, 6]
    
    print(f"📊 OPTIMAL ACTION ANALYSIS:")
    print(f"{'Lambda':>8} {'AoI=1':>6} {'AoI=2':>6} {'AoI=3':>6} {'AoI=4':>6} {'AoI=5':>6} {'AoI=6':>6} {'Avg Usage':>10}")
    print("-" * 70)
    
    usage_vs_lambda = []
    
    for lam in lambda_values:
        env = AR1RemoteEstimationEnv(arm_id=0, params=params, lambda_penalty=lam)
        
        optimal_actions = []
        total_usage = 0
        
        for d in aoi_values:
            # Calculate cost for each action
            costs = []
            
            for action in [0, 1, 2]:
                if action == 0:
                    # Idle: no update, MSE remains at prior
                    expected_mse = env._compute_prior_mse(d)
                else:
                    # Use sensor: probabilistic update
                    sensor_k = env.action_to_sensor[action]
                    p_k = params.p[sensor_k]
                    R_k = params.R[sensor_k]
                    prior_mse = env._compute_prior_mse(d)
                    
                    # Posterior MSE after successful update
                    posterior_mse = (prior_mse * R_k) / (prior_mse + R_k)
                    
                    # Expected MSE = p_k * posterior + (1-p_k) * prior
                    expected_mse = p_k * posterior_mse + (1 - p_k) * prior_mse
                
                # Cost = Expected MSE + λ * bandwidth_cost
                bandwidth_cost = env.action_costs[action]
                cost = expected_mse + lam * bandwidth_cost
                costs.append(cost)
            
            # Find optimal action (minimum cost)
            optimal_action = np.argmin(costs)
            optimal_actions.append(optimal_action)
            total_usage += optimal_action  # action 0=0 symbols, 1=1 symbol, 2=2 symbols
        
        avg_usage = total_usage / len(aoi_values)
        usage_vs_lambda.append(avg_usage)
        
        action_str = "".join([str(a) for a in optimal_actions])
        print(f"{lam:8.3f} {optimal_actions[0]:6d} {optimal_actions[1]:6d} {optimal_actions[2]:6d} {optimal_actions[3]:6d} {optimal_actions[4]:6d} {optimal_actions[5]:6d} {avg_usage:10.3f}")
    
    print()
    print("🔍 KEY INSIGHTS:")
    print("   1. At λ=0: All actions are 2 (expensive sensor) → high usage")
    print("   2. As λ increases: Actions shift 2→1→0 → decreasing usage")
    print("   3. High λ: Most actions become 0 (idle) → very low usage")
    print("   4. Usage depends on optimal policy distribution across AoI states")
    print()
    
    return lambda_values, usage_vs_lambda

def explain_idle_mse():
    """Explain why idle action has higher MSE."""
    print("🔍 WHY IDLE ACTION HAS HIGHER MSE")
    print("=" * 60)
    
    params = AR1SystemParams(
        a=0.9, Q=1.0, d_max=6, R=[2.0, 0.5], p=[0.7, 0.9], P_reset=0.1
    )
    
    print("📋 MSE CALCULATION FOR EACH ACTION:")
    print()
    
    for d in [1, 3, 5]:
        env = AR1RemoteEstimationEnv(arm_id=0, params=params, lambda_penalty=0.0)
        prior_mse = env._compute_prior_mse(d)
        
        print(f"AoI = {d}, Prior MSE = {prior_mse:.4f}")
        
        # Action 0: Idle
        mse_idle = prior_mse
        print(f"   Action 0 (Idle): E[MSE] = {mse_idle:.4f}")
        print(f"      → No update attempted, MSE stays at prior level")
        
        # Action 1: Sensor k4
        sensor_k = 0  # k4
        p_k = params.p[sensor_k]
        R_k = params.R[sensor_k]
        posterior_mse = (prior_mse * R_k) / (prior_mse + R_k)
        mse_sensor1 = p_k * posterior_mse + (1 - p_k) * prior_mse
        
        print(f"   Action 1 (Sensor k4): E[MSE] = {mse_sensor1:.4f}")
        print(f"      → Success prob = {p_k}, Posterior MSE = {posterior_mse:.4f}")
        print(f"      → E[MSE] = {p_k} × {posterior_mse:.4f} + {1-p_k} × {prior_mse:.4f}")
        
        # Action 2: Sensor k8
        sensor_k = 1  # k8
        p_k = params.p[sensor_k]
        R_k = params.R[sensor_k]
        posterior_mse = (prior_mse * R_k) / (prior_mse + R_k)
        mse_sensor2 = p_k * posterior_mse + (1 - p_k) * prior_mse
        
        print(f"   Action 2 (Sensor k8): E[MSE] = {mse_sensor2:.4f}")
        print(f"      → Success prob = {p_k}, Posterior MSE = {posterior_mse:.4f}")
        print(f"      → E[MSE] = {p_k} × {posterior_mse:.4f} + {1-p_k} × {prior_mse:.4f}")
        
        print(f"   ✅ Ranking: Idle ({mse_idle:.4f}) > Sensor k4 ({mse_sensor1:.4f}) > Sensor k8 ({mse_sensor2:.4f})")
        print()

def plot_usage_analysis(lambda_values, usage_vs_lambda):
    """Plot usage analysis."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot 1: Usage vs Lambda
    axes[0].plot(lambda_values, usage_vs_lambda, 'b-o', linewidth=3, markersize=8)
    axes[0].axhline(y=1.0, color='r', linestyle='--', linewidth=2, label='Target Usage = 1.0')
    axes[0].set_xlabel('Lambda (λ)')
    axes[0].set_ylabel('Average Usage per Arm')
    axes[0].set_title('Usage vs Lambda\n(Why Usage < 1.0)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Find lambda where usage ≈ 1.0
    target_usage = 1.0
    closest_idx = np.argmin(np.abs(np.array(usage_vs_lambda) - target_usage))
    optimal_lambda = lambda_values[closest_idx]
    optimal_usage = usage_vs_lambda[closest_idx]
    
    axes[0].plot(optimal_lambda, optimal_usage, 'ro', markersize=12, label=f'λ*≈{optimal_lambda:.3f}')
    axes[0].legend()
    
    # Plot 2: Action Distribution at Different Lambdas
    sample_lambdas = [0.0, 0.3, 0.6, 1.0]
    action_counts = {0: [], 1: [], 2: []}
    
    params = AR1SystemParams(a=0.9, Q=1.0, d_max=6, R=[2.0, 0.5], p=[0.7, 0.9], P_reset=0.1)
    
    for lam in sample_lambdas:
        env = AR1RemoteEstimationEnv(arm_id=0, params=params, lambda_penalty=lam)
        action_count = {0: 0, 1: 0, 2: 0}
        
        for d in [1, 2, 3, 4, 5, 6]:
            costs = []
            for action in [0, 1, 2]:
                if action == 0:
                    expected_mse = env._compute_prior_mse(d)
                else:
                    sensor_k = env.action_to_sensor[action]
                    p_k = params.p[sensor_k]
                    R_k = params.R[sensor_k]
                    prior_mse = env._compute_prior_mse(d)
                    posterior_mse = (prior_mse * R_k) / (prior_mse + R_k)
                    expected_mse = p_k * posterior_mse + (1 - p_k) * prior_mse
                
                cost = expected_mse + lam * env.action_costs[action]
                costs.append(cost)
            
            optimal_action = np.argmin(costs)
            action_count[optimal_action] += 1
        
        for action in [0, 1, 2]:
            action_counts[action].append(action_count[action])
    
    # Stacked bar chart
    width = 0.6
    bottom_1 = action_counts[0]
    bottom_2 = [action_counts[0][i] + action_counts[1][i] for i in range(len(sample_lambdas))]
    
    axes[1].bar(sample_lambdas, action_counts[0], width, label='Action 0 (Idle)', color='red', alpha=0.7)
    axes[1].bar(sample_lambdas, action_counts[1], width, bottom=bottom_1, label='Action 1 (k4)', color='blue', alpha=0.7)
    axes[1].bar(sample_lambdas, action_counts[2], width, bottom=bottom_2, label='Action 2 (k8)', color='green', alpha=0.7)
    
    axes[1].set_xlabel('Lambda (λ)')
    axes[1].set_ylabel('Number of AoI States')
    axes[1].set_title('Action Distribution vs Lambda\n(6 AoI states total)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('usage_analysis.png', dpi=300, bbox_inches='tight')
    print(f"📊 Usage analysis plot saved: usage_analysis.png")
    plt.show()
    
    print(f"\n🎯 OPTIMAL LAMBDA FOR USAGE = 1.0:")
    print(f"   λ* ≈ {optimal_lambda:.3f}")
    print(f"   Actual usage ≈ {optimal_usage:.3f}")

def main():
    """Run usage analysis."""
    print("🚀 USAGE ANALYSIS - WHY USAGE < 1.0")
    print("=" * 60)
    print()
    
    # Explain idle MSE
    explain_idle_mse()
    
    print()
    # Analyze usage vs lambda
    lambda_vals, usage_vals = analyze_optimal_actions_vs_lambda()
    
    print()
    # Create plots
    plot_usage_analysis(lambda_vals, usage_vals)

if __name__ == "__main__":
    main()

