#!/usr/bin/env python3
"""
Minimal MSE Test
===============

Test the corrected MSE-based reward calculation without plotting.
"""

import numpy as np
from ar1_remote_estimation_env import AR1RemoteEstimationEnv, AR1SystemParams

def test_mse_calculation():
    """Test MSE calculation following the paper's formulation."""
    print("🧪 Testing MSE-based Reward Calculation")
    print("=" * 60)
    
    # System parameters from the paper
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
    print(f"   P_reset: {params.P_reset}")
    print(f"   Sensor k4: R = {params.R[0]}, p = {params.p[0]}")
    print(f"   Sensor k8: R = {params.R[1]}, p = {params.p[1]}")
    print()
    
    # Test for different lambda values
    lambda_values = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    
    for lam in lambda_values:
        print(f"🔍 Lambda = {lam:.1f}")
        print(f"{'AoI':>4} {'P^-(d)':>10} {'Δ_k4(d)':>10} {'Δ_k8(d)':>10} {'r(0)':>8} {'r(1)':>8} {'r(2)':>8} {'Opt':>4}")
        print("-" * 68)
        
        env = AR1RemoteEstimationEnv(arm_id=0, params=params, lambda_penalty=lam)
        
        avg_usage = 0.0
        
        for d in range(1, 9):  # AoI from 1 to 8
            # Prior MSE: P^-(d) = a^(2d) * P_reset + Q * (1 - a^(2d)) / (1 - a^2)
            prior_mse = env._compute_prior_mse(d)
            
            # MSE drops: Δ_k(d) = p_k * (P^-(d))^2 / (P^-(d) + R_k)
            mse_drop_k4 = env._compute_expected_mse_drop(d, 0)  # Sensor k4
            mse_drop_k8 = env._compute_expected_mse_drop(d, 1)  # Sensor k8
            
            # Rewards: r(s,a) = Δ_k(d) - λ * b(a)
            reward_0 = 0.0 - lam * 0  # Idle action
            reward_1 = mse_drop_k4 - lam * 1  # Sensor k4
            reward_2 = mse_drop_k8 - lam * 2  # Sensor k8
            
            # Optimal action
            rewards = [reward_0, reward_1, reward_2]
            optimal_action = np.argmax(rewards)
            
            # Track usage for this lambda
            avg_usage += [0, 1, 2][optimal_action]
            
            print(f"{d:4d} {prior_mse:10.4f} {mse_drop_k4:10.4f} {mse_drop_k8:10.4f} "
                  f"{reward_0:8.4f} {reward_1:8.4f} {reward_2:8.4f} {optimal_action:4d}")
        
        avg_usage /= 8  # Average over AoI states
        print(f"   → Average usage for λ={lam:.1f}: {avg_usage:.3f}")
        print()
    
    print("✅ MSE calculation test complete!")
    print()
    print("📊 Key Observations:")
    print("   1. Prior MSE P^-(d) increases with AoI (older estimates are less accurate)")
    print("   2. MSE drops Δ_k(d) increase with AoI (more benefit from updating stale estimates)")
    print("   3. As λ increases, optimal policy shifts from expensive to cheap sensors to idle")
    print("   4. λ* should be the value where average usage ≈ target budget (1.0 per arm)")

def find_lambda_star():
    """Find lambda* where usage equals target budget."""
    print("🎯 Finding Lambda* (where usage = 1.0)")
    print("=" * 40)
    
    params = AR1SystemParams(a=0.9, Q=1.0, d_max=10, R=[2.0, 0.5], p=[0.7, 0.9])
    target_usage = 1.0
    
    # Binary search for lambda*
    lambda_low = 0.0
    lambda_high = 1.0
    tolerance = 0.01
    
    print(f"{'Iteration':>10} {'Lambda':>10} {'Usage':>10} {'Gap':>10}")
    print("-" * 42)
    
    for iteration in range(20):
        lambda_mid = (lambda_low + lambda_high) / 2
        
        # Compute usage for this lambda
        env = AR1RemoteEstimationEnv(arm_id=0, params=params, lambda_penalty=lambda_mid)
        total_usage = 0
        
        for d in range(1, 9):
            # Compute optimal action for this AoI state
            rewards = []
            for action in [0, 1, 2]:
                if action == 0:
                    mse_drop = 0.0
                else:
                    sensor_k = env.action_to_sensor[action]
                    mse_drop = env._compute_expected_mse_drop(d, sensor_k)
                
                reward = mse_drop - lambda_mid * env.action_costs[action]
                rewards.append(reward)
            
            optimal_action = np.argmax(rewards)
            total_usage += env.action_costs[optimal_action]
        
        avg_usage = total_usage / 8
        gap = avg_usage - target_usage
        
        print(f"{iteration+1:10d} {lambda_mid:10.6f} {avg_usage:10.4f} {gap:10.4f}")
        
        if abs(gap) < tolerance:
            print(f"\n✅ Converged! λ* ≈ {lambda_mid:.6f}")
            print(f"   Usage: {avg_usage:.4f}")
            print(f"   Gap: {gap:.4f}")
            break
        
        # Update search bounds
        if avg_usage > target_usage:
            lambda_low = lambda_mid
        else:
            lambda_high = lambda_mid
    
    return lambda_mid

if __name__ == "__main__":
    # Test MSE calculations
    test_mse_calculation()
    
    # Find lambda*
    lambda_star = find_lambda_star()
    
    print(f"\n🎉 Test complete! Estimated λ* = {lambda_star:.6f}")

