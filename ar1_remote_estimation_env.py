#!/usr/bin/env python3
"""
AR(1) Remote Estimation Environment
==================================

Environment for the network problem with multiple correlated sources per target.
Each arm n is a scalar AR(1) target with multiple candidate sensors.

System Model:
- x_{n,t+1} = a * x_{n,t} + w_{n,t}, w_{n,t} ~ N(0, Q)
- y_{n,k,t} = x_{n,t} + v_{n,k,t}, v_{n,k,t} ~ N(0, R_k)
- Success probability p_k for sensor k

State Space: s = (d) where d is AoI (Age of Information)
Action Space: {0, 1, 2} mapping to {idle, sensor_k4, sensor_k8}
"""

import numpy as np
import random
from typing import Tuple, Dict, Optional, List
from dataclasses import dataclass

@dataclass
class AR1SystemParams:
    """Parameters for AR(1) system."""
    a: float = 0.9          # AR coefficient (|a| < 1 for stability)
    Q: float = 1.0          # Process noise variance
    P_reset: float = 0.1    # Posterior MSE after successful update
    d_max: int = 20         # Maximum AoI before capping
    
    # Sensor parameters
    K: int = 2              # Number of sensors
    R: List[float] = None   # Sensor noise variances [R_k4, R_k8]
    p: List[float] = None   # Success probabilities [p_k4, p_k8]
    
    def __post_init__(self):
        if self.R is None:
            self.R = [2.0, 0.5]  # Sensor k4 (cheaper, noisier), k8 (expensive, better)
        if self.p is None:
            self.p = [0.7, 0.9]  # Success probabilities

class AR1RemoteEstimationEnv:
    """
    Environment for AR(1) remote estimation with multiple correlated sensors.
    
    This implements the per-arm MDP where:
    - State: AoI d ∈ {1, 2, ..., d_max}
    - Actions: {0, 1, 2} → {idle, sensor_k4, sensor_k8}
    - Rewards: Expected MSE reduction
    """
    
    def __init__(
        self,
        arm_id: int = 0,
        params: AR1SystemParams = None,
        lambda_penalty: float = 0.0,
        seed: Optional[int] = None
    ):
        """
        Initialize AR(1) remote estimation environment.
        
        Args:
            arm_id: Arm/target identifier
            params: System parameters
            lambda_penalty: Lambda penalty for bandwidth cost
            seed: Random seed
        """
        self.arm_id = arm_id
        self.params = params or AR1SystemParams()
        self.lambda_penalty = lambda_penalty
        
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        
        # State and action spaces
        self.state_dim = 1  # Just AoI
        self.action_space = [0, 1, 2]  # idle, sensor_k4, sensor_k8
        self.action_space_n = len(self.action_space)
        
        # Action to sensor mapping
        self.action_to_sensor = {0: None, 1: 0, 2: 1}  # 0=idle, 1=sensor_0, 2=sensor_1
        self.action_costs = [0, 1, 2]  # b(0)=0, b(1)=1, b(2)=2
        
        # Current state
        self.current_aoi = 1
        self.episode_length = 1000
        self.current_step = 0
        
        print(f"🎯 Initialized AR(1) Remote Estimation Environment:")
        print(f"   Arm ID: {arm_id}")
        print(f"   AR coefficient a: {self.params.a}")
        print(f"   Process noise Q: {self.params.Q}")
        print(f"   Sensor noises R: {self.params.R}")
        print(f"   Success probs p: {self.params.p}")
        print(f"   Max AoI: {self.params.d_max}")
        print(f"   Lambda penalty: {lambda_penalty}")
    
    def _compute_prior_mse(self, d: int) -> float:
        """
        Compute prior MSE P^-(d) before acting at AoI d.
        
        P^-(d) = a^(2d) * P_reset + Q * (1 - a^(2d)) / (1 - a^2)
        """
        if abs(self.params.a) >= 1:
            # For |a| >= 1, use simplified formula
            return self.params.P_reset + d * self.params.Q
        
        a2d = self.params.a ** (2 * d)
        prior_mse = (a2d * self.params.P_reset + 
                    self.params.Q * (1 - a2d) / (1 - self.params.a**2))
        return max(prior_mse, 1e-6)  # Avoid numerical issues
    
    def _compute_posterior_mse(self, d: int, sensor_k: int) -> float:
        """
        Compute posterior MSE P_k^+(d) after successful update with sensor k.
        
        P_k^+(d) = P^-(d) * R_k / (P^-(d) + R_k)
        """
        prior_mse = self._compute_prior_mse(d)
        R_k = self.params.R[sensor_k]
        posterior_mse = (prior_mse * R_k) / (prior_mse + R_k)
        return posterior_mse
    
    def _compute_expected_mse_drop(self, d: int, sensor_k: int) -> float:
        """
        Compute expected MSE drop Δ_k(d) when using sensor k at AoI d.
        
        Δ_k(d) = p_k * (P^-(d) - P_k^+(d)) = p_k * (P^-(d))^2 / (P^-(d) + R_k)
        """
        prior_mse = self._compute_prior_mse(d)
        R_k = self.params.R[sensor_k]
        p_k = self.params.p[sensor_k]
        
        mse_drop = p_k * (prior_mse ** 2) / (prior_mse + R_k)
        return mse_drop
    
    def reset(self) -> np.ndarray:
        """Reset environment and return initial state."""
        self.current_aoi = random.randint(1, min(5, self.params.d_max))  # Start with random AoI
        self.current_step = 0
        return np.array([self.current_aoi], dtype=np.float32)
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Take a step in the environment.
        
        Args:
            action: Action index {0, 1, 2}
            
        Returns:
            next_state, reward, done, info
        """
        if action not in self.action_space:
            raise ValueError(f"Invalid action {action}, must be in {self.action_space}")
        
        current_d = self.current_aoi
        
        # Compute reward based on action following the paper's formulation
        if action == 0:  # Idle (action a=0)
            mse_drop = 0.0  # No MSE improvement when idling
            success = False
            sensor_used = None
        else:  # Use sensor (action a=1 maps to sensor k4, action a=2 maps to sensor k8)
            sensor_k = self.action_to_sensor[action]
            mse_drop = self._compute_expected_mse_drop(current_d, sensor_k)
            success = random.random() < self.params.p[sensor_k]
            sensor_used = sensor_k
        
        # Per-arm MDP reward: r(s,a) = Δ_k(d) - λ * b(a)
        # where Δ_k(d) is the expected MSE drop and b(a) is the bandwidth cost
        bandwidth_cost = self.action_costs[action]  # b(0)=0, b(1)=1, b(2)=2
        reward = mse_drop - self.lambda_penalty * bandwidth_cost
        
        # Update AoI based on success/failure
        if action == 0 or not success:
            # Idle or failed transmission
            next_aoi = min(current_d + 1, self.params.d_max)
        else:
            # Successful transmission
            next_aoi = 1
        
        self.current_aoi = next_aoi
        self.current_step += 1
        
        # Episode termination
        done = self.current_step >= self.episode_length
        
        # Info dictionary
        info = {
            'aoi': current_d,
            'action': action,
            'sensor_used': sensor_used,
            'success': success,
            'bandwidth_cost': bandwidth_cost,
            'mse_drop': mse_drop,  # Raw MSE drop before penalty
            'lambda_penalty': self.lambda_penalty * bandwidth_cost,  # λ * b(a)
            'next_aoi': next_aoi,
            'arm_id': self.arm_id
        }
        
        next_state = np.array([next_aoi], dtype=np.float32)
        return next_state, reward, done, info
    
    def get_state_dim(self) -> int:
        """Get state space dimension."""
        return self.state_dim
    
    def sample_action(self) -> int:
        """Sample random action."""
        return random.choice(self.action_space)
    
    def set_lambda(self, lambda_penalty: float):
        """Update lambda penalty."""
        self.lambda_penalty = lambda_penalty
    
    def get_q_table_exact(self, gamma: float = 0.95, max_iter: int = 1000, tol: float = 1e-6) -> Dict:
        """
        Compute exact Q-table using value iteration for small state space.
        This is useful for verification and fast convergence.
        """
        # State space: AoI values {1, 2, ..., d_max}
        states = list(range(1, self.params.d_max + 1))
        n_states = len(states)
        n_actions = len(self.action_space)
        
        # Initialize Q-table
        Q = np.zeros((n_states, n_actions))
        V = np.zeros(n_states)
        
        # Value iteration
        for iteration in range(max_iter):
            Q_old = Q.copy()
            
            for s_idx, d in enumerate(states):
                for a_idx, action in enumerate(self.action_space):
                    if action == 0:  # Idle
                        # Always transition to d+1 (or stay at d_max)
                        next_d = min(d + 1, self.params.d_max)
                        next_s_idx = states.index(next_d)
                        reward = 0.0 - self.lambda_penalty * self.action_costs[action]
                        Q[s_idx, a_idx] = reward + gamma * V[next_s_idx]
                    
                    else:  # Use sensor
                        sensor_k = self.action_to_sensor[action]
                        p_k = self.params.p[sensor_k]
                        
                        # Expected reward
                        mse_drop = self._compute_expected_mse_drop(d, sensor_k)
                        reward = mse_drop - self.lambda_penalty * self.action_costs[action]
                        
                        # Expected next state value
                        # Success: go to AoI=1, Failure: go to d+1
                        next_d_success = 1
                        next_d_failure = min(d + 1, self.params.d_max)
                        
                        next_s_idx_success = states.index(next_d_success)
                        next_s_idx_failure = states.index(next_d_failure)
                        
                        expected_next_value = (p_k * V[next_s_idx_success] + 
                                             (1 - p_k) * V[next_s_idx_failure])
                        
                        Q[s_idx, a_idx] = reward + gamma * expected_next_value
            
            # Update value function
            V = np.max(Q, axis=1)
            
            # Check convergence
            if np.max(np.abs(Q - Q_old)) < tol:
                print(f"   Value iteration converged in {iteration + 1} iterations")
                break
        
        # Extract optimal policy
        optimal_actions = np.argmax(Q, axis=1)
        
        return {
            'states': states,
            'q_values': Q.tolist(),
            'optimal_actions': optimal_actions.tolist(),
            'value_function': V.tolist(),
            'action_space': self.action_space,
            'lambda_value': self.lambda_penalty,
            'arm_id': self.arm_id,
            'converged': iteration < max_iter - 1
        }
    
    def get_statistics(self) -> Dict:
        """Get environment statistics."""
        return {
            'arm_id': self.arm_id,
            'state_space_size': self.params.d_max,
            'action_space_size': self.action_space_n,
            'ar_coefficient': self.params.a,
            'process_noise': self.params.Q,
            'sensor_noises': self.params.R,
            'success_probabilities': self.params.p,
            'lambda_penalty': self.lambda_penalty
        }

def test_ar1_environment():
    """Test the AR(1) environment."""
    print("Testing AR(1) Remote Estimation Environment...")
    
    # Create environment
    params = AR1SystemParams(
        a=0.9,
        Q=1.0,
        d_max=10,
        R=[2.0, 0.5],  # Sensor 0 (cheaper), Sensor 1 (better)
        p=[0.7, 0.9]   # Success probabilities
    )
    
    env = AR1RemoteEstimationEnv(arm_id=0, params=params, lambda_penalty=0.1)
    
    # Test episode
    state = env.reset()
    print(f"Initial state (AoI): {state[0]}")
    
    total_reward = 0
    for step in range(10):
        action = env.sample_action()
        next_state, reward, done, info = env.step(action)
        total_reward += reward
        
        print(f"Step {step}: AoI={info['aoi']}, action={action}, "
              f"sensor={info['sensor_used']}, success={info['success']}, "
              f"reward={reward:.3f}, next_AoI={next_state[0]}")
        
        if done:
            break
    
    print(f"Total reward: {total_reward:.3f}")
    
    # Test exact Q-table computation
    print("\nComputing exact Q-table...")
    q_table = env.get_q_table_exact(gamma=0.95)
    print(f"Q-table shape: {np.array(q_table['q_values']).shape}")
    print(f"Optimal actions for first 5 AoI states: {q_table['optimal_actions'][:5]}")

if __name__ == "__main__":
    test_ar1_environment()
