#!/usr/bin/env python3
"""
Fast AR(1) System with Analytical Solution
=========================================

Uses analytical Q-values instead of PPO training for faster execution.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
from ar1_remote_estimation_env import AR1RemoteEstimationEnv, AR1SystemParams

def compute_analytical_q_values(params: AR1SystemParams, lambda_penalty: float, gamma: float = 0.95):
    """
    Compute Q-values analytically using value iteration.
    
    For each AoI state d and action a:
    Q(d,a) = r(d,a) + γ * Σ P(d'|d,a) * V(d')
    
    where V(d') = max_a Q(d',a)
    """
    print(f"🧮 Computing analytical Q-values for λ={lambda_penalty:.4f}")
    
    # State space: AoI from 1 to d_max
    states = list(range(1, params.d_max + 1))
    n_states = len(states)
    n_actions = 3  # [0, 1, 2]
    
    # Initialize Q-values
    Q = np.zeros((n_states, n_actions))
    V = np.zeros(n_states)
    
    # Value iteration
    max_iterations = 1000
    tolerance = 1e-6
    
    for iteration in range(max_iterations):
        Q_old = Q.copy()
        
        for i, d in enumerate(states):
            for action in range(n_actions):
                # Immediate reward
                if action == 0:  # Idle
                    mse_drop = 0.0
                    success_prob = 0.0
                else:  # Use sensor
                    sensor_k = action - 1  # action 1 -> sensor 0, action 2 -> sensor 1
                    mse_drop = compute_expected_mse_drop(d, params, sensor_k)
                    success_prob = params.p[sensor_k]
                
                bandwidth_cost = action  # cost = action index
                immediate_reward = mse_drop - lambda_penalty * bandwidth_cost
                
                # Expected future value
                if action == 0 or success_prob == 0:  # Idle or failed transmission
                    next_d = min(d + 1, params.d_max)
                    next_state_idx = next_d - 1  # Convert to 0-based index
                    future_value = gamma * V[next_state_idx]
                else:  # Successful transmission
                    next_d_success = 1  # Reset AoI to 1
                    next_d_fail = min(d + 1, params.d_max)
                    
                    next_state_success_idx = next_d_success - 1
                    next_state_fail_idx = next_d_fail - 1
                    
                    future_value = gamma * (success_prob * V[next_state_success_idx] + 
                                          (1 - success_prob) * V[next_state_fail_idx])
                
                Q[i, action] = immediate_reward + future_value
        
        # Update value function
        V = np.max(Q, axis=1)
        
        # Check convergence
        if np.max(np.abs(Q - Q_old)) < tolerance:
            print(f"   Converged after {iteration + 1} iterations")
            break
    
    return Q, V

def compute_expected_mse_drop(aoi: int, params: AR1SystemParams, sensor_k: int) -> float:
    """Compute expected MSE drop for sensor k at AoI d."""
    # Prior MSE
    prior_mse = params.P_reset * (params.a ** (2 * aoi)) + params.Q * (1 - params.a ** (2 * aoi)) / (1 - params.a ** 2)
    
    # Posterior MSE after successful observation
    posterior_mse = (prior_mse * params.R[sensor_k]) / (prior_mse + params.R[sensor_k])
    
    # Expected MSE drop
    mse_drop = params.p[sensor_k] * (prior_mse - posterior_mse)
    
    return mse_drop

def find_lambda_star_analytical(params: AR1SystemParams, target_usage: float = 1.0):
    """Find lambda* using analytical Q-values."""
    print(f"🎯 Finding λ* analytically (target usage = {target_usage})")
    
    # Binary search for lambda*
    lambda_low = 0.0
    lambda_high = 2.0
    tolerance = 0.01
    
    for iteration in range(20):
        lambda_mid = (lambda_low + lambda_high) / 2
        
        # Compute Q-values for this lambda
        Q, _ = compute_analytical_q_values(params, lambda_mid)
        
        # Compute average usage
        total_usage = 0
        for d in range(1, params.d_max + 1):
            state_idx = d - 1
            optimal_action = np.argmax(Q[state_idx, :])
            total_usage += optimal_action
        
        avg_usage = total_usage / params.d_max
        gap = avg_usage - target_usage
        
        print(f"   Iteration {iteration + 1}: λ={lambda_mid:.6f}, usage={avg_usage:.4f}, gap={gap:.4f}")
        
        if abs(gap) < tolerance:
            print(f"✅ Converged! λ* = {lambda_mid:.6f}")
            return lambda_mid, Q
        
        # Update search bounds
        if avg_usage > target_usage:
            lambda_low = lambda_mid
        else:
            lambda_high = lambda_mid
    
    return lambda_mid, Q

def plot_analytical_results(params: AR1SystemParams, lambda_star: float, Q_values: np.ndarray):
    """Plot analytical results."""
    print(f"📊 Creating analytical plots...")
    
    states = list(range(1, params.d_max + 1))
    
    # Create plots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot 1: Q-values for each action
    for action in range(3):
        action_name = ['Idle', 'Sensor k4', 'Sensor k8'][action]
        axes[0, 0].plot(states, Q_values[:, action], 'o-', linewidth=2, label=action_name)
    
    axes[0, 0].set_xlabel('AoI (d)')
    axes[0, 0].set_ylabel('Q-value')
    axes[0, 0].set_title(f'Q-values vs AoI (λ*={lambda_star:.4f})')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Optimal policy
    optimal_actions = np.argmax(Q_values, axis=1)
    axes[0, 1].step(states, optimal_actions, where='mid', linewidth=3, color='purple')
    axes[0, 1].set_xlabel('AoI (d)')
    axes[0, 1].set_ylabel('Optimal Action')
    axes[0, 1].set_title(f'Optimal Policy (λ*={lambda_star:.4f})')
    axes[0, 1].set_yticks([0, 1, 2])
    axes[0, 1].set_yticklabels(['Idle', 'Sensor k4', 'Sensor k8'])
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: MSE drops vs AoI
    mse_drops_k4 = []
    mse_drops_k8 = []
    for d in states:
        mse_drop_k4 = compute_expected_mse_drop(d, params, 0)
        mse_drop_k8 = compute_expected_mse_drop(d, params, 1)
        mse_drops_k4.append(mse_drop_k4)
        mse_drops_k8.append(mse_drop_k8)
    
    axes[1, 0].plot(states, mse_drops_k4, 'g-o', linewidth=2, label='Sensor k4 (R=2.0, p=0.7)')
    axes[1, 0].plot(states, mse_drops_k8, 'r-s', linewidth=2, label='Sensor k8 (R=0.5, p=0.9)')
    axes[1, 0].set_xlabel('AoI (d)')
    axes[1, 0].set_ylabel('Expected MSE Drop Δ_k(d)')
    axes[1, 0].set_title('MSE Drop vs AoI')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Rewards vs AoI
    rewards_idle = []
    rewards_k4 = []
    rewards_k8 = []
    
    for d in states:
        reward_idle = 0.0 - lambda_star * 0
        reward_k4 = mse_drops_k4[d-1] - lambda_star * 1
        reward_k8 = mse_drops_k8[d-1] - lambda_star * 2
        
        rewards_idle.append(reward_idle)
        rewards_k4.append(reward_k4)
        rewards_k8.append(reward_k8)
    
    axes[1, 1].plot(states, rewards_idle, 'k-o', linewidth=2, label='Idle (cost=0)')
    axes[1, 1].plot(states, rewards_k4, 'g-s', linewidth=2, label='Sensor k4 (cost=1)')
    axes[1, 1].plot(states, rewards_k8, 'r-^', linewidth=2, label='Sensor k8 (cost=2)')
    axes[1, 1].set_xlabel('AoI (d)')
    axes[1, 1].set_ylabel(f'Reward = Δ_k(d) - λb(a) (λ={lambda_star:.4f})')
    axes[1, 1].set_title('Rewards vs AoI')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.suptitle(f'Analytical AR(1) Remote Estimation Results (a={params.a}, Q={params.Q})', fontsize=14)
    plt.tight_layout()
    
    # Save plot
    plot_path = Path("analytical_ar1_results.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"📊 Analytical results saved to: {plot_path}")
    
    plt.show()
    
    # Print Q-table
    print(f"\n📋 Q-table for λ*={lambda_star:.6f}:")
    print(f"{'AoI':>4} {'Q(d,0)':>10} {'Q(d,1)':>10} {'Q(d,2)':>10} {'Optimal':>8}")
    print("-" * 50)
    for i, d in enumerate(states):
        q_vals = Q_values[i, :]
        optimal_action = np.argmax(q_vals)
        print(f"{d:4d} {q_vals[0]:10.4f} {q_vals[1]:10.4f} {q_vals[2]:10.4f} {optimal_action:8d}")

def main():
    """Run the fast analytical AR(1) system."""
    print("🚀 Fast AR(1) Remote Estimation System (Analytical)")
    print("=" * 60)
    
    # System parameters
    params = AR1SystemParams(
        a=0.9,           # AR coefficient
        Q=1.0,           # Process noise variance
        d_max=10,        # Max AoI
        R=[2.0, 0.5],    # Sensor noise variances [k4, k8]
        p=[0.7, 0.9],    # Success probabilities [k4, k8]
        P_reset=0.1      # Posterior MSE after success
    )
    
    print(f"📋 System Parameters:")
    print(f"   AR coefficient: a = {params.a}")
    print(f"   Process noise: Q = {params.Q}")
    print(f"   Max AoI: d_max = {params.d_max}")
    print(f"   Sensor k4: R = {params.R[0]}, p = {params.p[0]}")
    print(f"   Sensor k8: R = {params.R[1]}, p = {params.p[1]}")
    print(f"   P_reset: {params.P_reset}")
    print()
    
    # Find lambda*
    lambda_star, Q_values = find_lambda_star_analytical(params, target_usage=1.0)
    
    # Plot results
    plot_analytical_results(params, lambda_star, Q_values)
    
    # Save results
    results = {
        'lambda_star': lambda_star,
        'system_params': {
            'a': params.a,
            'Q': params.Q,
            'd_max': params.d_max,
            'R': params.R,
            'p': params.p,
            'P_reset': params.P_reset
        },
        'Q_values': Q_values.tolist(),
        'optimal_policy': np.argmax(Q_values, axis=1).tolist()
    }
    
    results_path = Path("analytical_results.json")
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n💾 Results saved to: {results_path}")
    print(f"\n✅ Fast analytical system complete!")
    print(f"   λ* = {lambda_star:.6f}")
    print(f"   Average usage = {np.mean(np.argmax(Q_values, axis=1)):.3f}")

if __name__ == "__main__":
    main()

