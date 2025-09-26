#!/usr/bin/env python3
"""
Test MSE-based Rewards and Lambda Convergence
=============================================

Simple test to verify the corrected MSE-based reward calculation
and observe lambda convergence behavior.
"""

import numpy as np
import matplotlib.pyplot as plt
from ar1_remote_estimation_env import AR1RemoteEstimationEnv, AR1SystemParams

def test_mse_rewards():
    """Test MSE-based reward calculation."""
    print("🧪 Testing MSE-based Reward Calculation")
    print("=" * 50)
    
    # System parameters
    params = AR1SystemParams(
        a=0.9,
        Q=1.0,
        d_max=10,
        R=[2.0, 0.5],  # Sensor k4 (noisy), k8 (accurate)
        p=[0.7, 0.9]   # Success probabilities
    )
    
    # Create environment
    env = AR1RemoteEstimationEnv(arm_id=0, params=params, lambda_penalty=0.1)
    
    print(f"📋 System Parameters:")
    print(f"   AR coefficient: a = {params.a}")
    print(f"   Process noise: Q = {params.Q}")
    print(f"   Sensor noises: R = {params.R}")
    print(f"   Success probs: p = {params.p}")
    print(f"   Lambda penalty: λ = {env.lambda_penalty}")
    print()
    
    # Test MSE calculations for different AoI values
    print(f"🔍 MSE Drop Analysis:")
    print(f"{'AoI':>4} {'P^-(d)':>10} {'Δ_k4(d)':>10} {'Δ_k8(d)':>10} {'r(s,0)':>8} {'r(s,1)':>8} {'r(s,2)':>8} {'Optimal':>8}")
    print("-" * 70)
    
    aoi_range = range(1, 9)
    mse_data = []
    
    for d in aoi_range:
        # Prior MSE
        prior_mse = env._compute_prior_mse(d)
        
        # MSE drops for each sensor
        mse_drop_k4 = env._compute_expected_mse_drop(d, 0) if len(params.R) > 0 else 0
        mse_drop_k8 = env._compute_expected_mse_drop(d, 1) if len(params.R) > 1 else 0
        
        # Rewards for each action (MSE drop - lambda * cost)
        reward_idle = 0.0 - env.lambda_penalty * 0  # Action 0: idle
        reward_k4 = mse_drop_k4 - env.lambda_penalty * 1  # Action 1: sensor k4
        reward_k8 = mse_drop_k8 - env.lambda_penalty * 2  # Action 2: sensor k8
        
        # Optimal action
        rewards = [reward_idle, reward_k4, reward_k8]
        optimal_action = np.argmax(rewards)
        
        print(f"{d:4d} {prior_mse:10.4f} {mse_drop_k4:10.4f} {mse_drop_k8:10.4f} "
              f"{reward_idle:8.4f} {reward_k4:8.4f} {reward_k8:8.4f} {optimal_action:8d}")
        
        mse_data.append({
            'aoi': d,
            'prior_mse': prior_mse,
            'mse_drop_k4': mse_drop_k4,
            'mse_drop_k8': mse_drop_k8,
            'rewards': rewards,
            'optimal_action': optimal_action
        })
    
    # Plot MSE analysis
    plot_mse_analysis(mse_data, env.lambda_penalty)
    
    print(f"\n✅ MSE reward calculation test complete!")
    return mse_data

def plot_mse_analysis(mse_data, lambda_penalty):
    """Plot MSE analysis results."""
    aoi_vals = [d['aoi'] for d in mse_data]
    prior_mse = [d['prior_mse'] for d in mse_data]
    mse_drop_k4 = [d['mse_drop_k4'] for d in mse_data]
    mse_drop_k8 = [d['mse_drop_k8'] for d in mse_data]
    
    rewards_idle = [d['rewards'][0] for d in mse_data]
    rewards_k4 = [d['rewards'][1] for d in mse_data]
    rewards_k8 = [d['rewards'][2] for d in mse_data]
    
    optimal_actions = [d['optimal_action'] for d in mse_data]
    
    # Create subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot 1: Prior MSE vs AoI
    axes[0, 0].plot(aoi_vals, prior_mse, 'b-o', linewidth=2, markersize=6)
    axes[0, 0].set_xlabel('AoI (d)')
    axes[0, 0].set_ylabel('Prior MSE P^-(d)')
    axes[0, 0].set_title('Prior MSE vs AoI')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: MSE Drops vs AoI
    axes[0, 1].plot(aoi_vals, mse_drop_k4, 'g-s', linewidth=2, label='Sensor k4 (R=2.0, p=0.7)')
    axes[0, 1].plot(aoi_vals, mse_drop_k8, 'r-^', linewidth=2, label='Sensor k8 (R=0.5, p=0.9)')
    axes[0, 1].set_xlabel('AoI (d)')
    axes[0, 1].set_ylabel('Expected MSE Drop Δ_k(d)')
    axes[0, 1].set_title('MSE Drop vs AoI')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Rewards vs AoI
    axes[1, 0].plot(aoi_vals, rewards_idle, 'k-o', linewidth=2, label='Idle (cost=0)')
    axes[1, 0].plot(aoi_vals, rewards_k4, 'g-s', linewidth=2, label='Sensor k4 (cost=1)')
    axes[1, 0].plot(aoi_vals, rewards_k8, 'r-^', linewidth=2, label='Sensor k8 (cost=2)')
    axes[1, 0].set_xlabel('AoI (d)')
    axes[1, 0].set_ylabel(f'Reward = Δ_k(d) - λb(a) (λ={lambda_penalty})')
    axes[1, 0].set_title('Rewards vs AoI')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Optimal Policy
    axes[1, 1].step(aoi_vals, optimal_actions, where='mid', linewidth=3, color='purple')
    axes[1, 1].set_xlabel('AoI (d)')
    axes[1, 1].set_ylabel('Optimal Action')
    axes[1, 1].set_title(f'Optimal Policy (λ={lambda_penalty})')
    axes[1, 1].set_yticks([0, 1, 2])
    axes[1, 1].set_yticklabels(['Idle', 'Sensor k4', 'Sensor k8'])
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.suptitle('MSE-based Reward Analysis for AR(1) Remote Estimation', fontsize=14)
    plt.tight_layout()
    plt.savefig('mse_reward_analysis.png', dpi=300, bbox_inches='tight')
    print(f"📊 MSE analysis plot saved: mse_reward_analysis.png")
    plt.show()

def test_lambda_convergence_simple():
    """Simple test of lambda convergence without full PPO training."""
    print("\n🎯 Testing Lambda Convergence Behavior")
    print("=" * 50)
    
    # System parameters
    params = AR1SystemParams(a=0.9, Q=1.0, d_max=8, R=[2.0, 0.5], p=[0.7, 0.9])
    
    # Test different lambda values
    lambda_values = np.linspace(0.0, 1.0, 21)
    usage_results = []
    reward_results = []
    
    print(f"{'Lambda':>8} {'Avg_Usage':>10} {'Avg_Reward':>12} {'Policy':>20}")
    print("-" * 52)
    
    for lam in lambda_values:
        env = AR1RemoteEstimationEnv(arm_id=0, params=params, lambda_penalty=lam)
        
        # Simulate simple greedy policy for a range of AoI states
        total_usage = 0
        total_reward = 0
        policy_actions = []
        
        for d in range(1, 9):  # AoI from 1 to 8
            # Compute rewards for each action
            rewards = []
            for action in [0, 1, 2]:
                if action == 0:
                    mse_drop = 0.0
                else:
                    sensor_k = env.action_to_sensor[action]
                    mse_drop = env._compute_expected_mse_drop(d, sensor_k)
                
                reward = mse_drop - lam * env.action_costs[action]
                rewards.append(reward)
            
            # Greedy action selection
            optimal_action = np.argmax(rewards)
            policy_actions.append(optimal_action)
            
            # Accumulate usage and reward
            total_usage += env.action_costs[optimal_action]
            total_reward += rewards[optimal_action]
        
        avg_usage = total_usage / 8  # Average over AoI states
        avg_reward = total_reward / 8
        policy_str = ''.join(map(str, policy_actions))
        
        usage_results.append(avg_usage)
        reward_results.append(avg_reward)
        
        if len(lambda_values) <= 11 or lam % 0.2 == 0:  # Print subset for readability
            print(f"{lam:8.3f} {avg_usage:10.3f} {avg_reward:12.4f} {policy_str:>20}")
    
    # Plot lambda vs usage/reward
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    axes[0].plot(lambda_values, usage_results, 'b-o', linewidth=2)
    axes[0].axhline(y=1.0, color='r', linestyle='--', label='Target Budget = 1.0')
    axes[0].set_xlabel('Lambda (λ)')
    axes[0].set_ylabel('Average Usage per Step')
    axes[0].set_title('Usage vs Lambda')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(lambda_values, reward_results, 'g-s', linewidth=2)
    axes[1].set_xlabel('Lambda (λ)')
    axes[1].set_ylabel('Average Reward per Step')
    axes[1].set_title('Reward vs Lambda')
    axes[1].grid(True, alpha=0.3)
    
    plt.suptitle('Lambda Convergence Analysis', fontsize=14)
    plt.tight_layout()
    plt.savefig('lambda_convergence_analysis.png', dpi=300, bbox_inches='tight')
    print(f"📊 Lambda convergence plot saved: lambda_convergence_analysis.png")
    plt.show()
    
    # Find lambda* (where usage ≈ 1.0)
    target_usage = 1.0
    best_idx = np.argmin(np.abs(np.array(usage_results) - target_usage))
    lambda_star = lambda_values[best_idx]
    
    print(f"\n🎯 Estimated λ*: {lambda_star:.4f}")
    print(f"   Usage at λ*: {usage_results[best_idx]:.4f}")
    print(f"   Reward at λ*: {reward_results[best_idx]:.4f}")

if __name__ == "__main__":
    # Test MSE-based rewards
    mse_data = test_mse_rewards()
    
    # Test lambda convergence
    test_lambda_convergence_simple()
    
    print(f"\n✅ All tests completed!")

