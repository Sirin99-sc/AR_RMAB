#!/usr/bin/env python3
"""
Real Data VIB Dispatcher Environment
====================================

Environment that uses real data from eta_4_scheduler_input_multi_camera.csv
instead of synthetic HDF5 data. Supports 4D z_hat vectors and real
channel conditions.

Key Changes:
1. Reads from CSV instead of HDF5
2. Handles 4D z_hat latent vectors
3. Uses real channel capacity values
4. Supports multiple eta values from different CSVs
"""

import numpy as np
import pandas as pd
import torch
from typing import List, Dict, Optional, Tuple
from pathlib import Path
import random

class RealDataVIBDispatcherEnv:
    """
    VIB Dispatcher Environment using real CSV data.
    
    State Space (per paper):
    - z_hat: 4D latent vector from VIB encoder
    - aoi: Age of Information  
    - h_fading: Channel fading coefficient
    - capacity: Channel capacity
    
         Action Space:
     - η ∈ {0, 4, 8} symbols to allocate
    """
    
    def __init__(
        self,
        camera_id: int = 0,
        data_path: str = "data/eta_4_scheduler_input_multi_camera.csv",
        lambda_penalty: float = 0.1,
        max_aoi: int = 30,
        gamma: float = 0.95,
        allowed_etas: List[int] = [0, 4, 8],
        eta_data_paths: Optional[Dict[int, str]] = None,  # Future: {0: "eta0.csv", 4: "eta4.csv", ...}
        seed: int = None
    ):
        """
        Initialize real data environment.
        
        Args:
            camera_id: Camera index (0-3 for cam1-cam4)
            data_path: Path to the CSV file
            lambda_penalty: Lambda parameter for bandwidth penalty
            max_aoi: Maximum AoI before reset
            gamma: Discount factor
            allowed_etas: List of allowed symbol allocations
            eta_data_paths: Dict mapping eta values to CSV paths (for multi-eta training)
            seed: Random seed
        """
        self.camera_id = camera_id
        self.camera_name = f"cam{camera_id + 1}"  # cam1, cam2, cam3, cam4
        self.lambda_penalty = lambda_penalty
        self.max_aoi = max_aoi
        self.gamma = gamma
        self.allowed_etas = allowed_etas
        self.action_space_n = len(allowed_etas)
        
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        
        # Load data
        self.data_path = data_path
        self.eta_data_paths = eta_data_paths or {4: data_path}  # Default to current CSV for eta=4
        self.data = self._load_data()
        
        # State tracking
        self.current_step = 0
        self.current_episode_data = []
        # State dimension depends on z_hat dimensionality from CSV
        z_hat_cols = [col for col in self.data.columns if col.startswith('z_hat_')]
        self.z_hat_dim = len(z_hat_cols)
        self.state_dim = self.z_hat_dim + 3  # z_hat + aoi + h_fading + capacity
        
        # Episode tracking
        self.episode_length = 2000  # Number of steps per episode (increased for long simulations)
        
        print(f"🎯 Initialized RealDataVIBDispatcherEnv:")
        print(f"   Camera: {self.camera_name} (ID: {camera_id})")
        print(f"   Data samples: {len(self.data):,}")
        print(f"   z_hat dimensions: {self.z_hat_dim}D (η-dependent)")
        print(f"   Total state dimension: {self.state_dim}")
        print(f"   Action space: {self.allowed_etas}")
        print(f"   Lambda penalty: {lambda_penalty}")
    
    def _load_data(self) -> pd.DataFrame:
        """Load and preprocess the real data."""
        # For now, load the single CSV (eta=4)
        # TODO: Extend to handle multiple CSVs for different eta values
        
        if not Path(self.data_path).exists():
            raise FileNotFoundError(f"Data file not found: {self.data_path}")
        
        df = pd.read_csv(self.data_path)
        
        # Filter for this camera
        camera_data = df[df['cam'] == self.camera_name].copy()
        
        if len(camera_data) == 0:
            raise ValueError(f"No data found for camera {self.camera_name}")
        
        # Sort by frame time for proper temporal order
        camera_data = camera_data.sort_values('frame_t').reset_index(drop=True)
        
        print(f"📊 Loaded {len(camera_data):,} samples for {self.camera_name}")
        print(f"   Frame range: {camera_data['frame_t'].min()} to {camera_data['frame_t'].max()}")
        print(f"   AoI range: {camera_data['aoi'].min()} to {camera_data['aoi'].max()}")
        print(f"   Total frames: {camera_data['frame_t'].nunique()}")
        
        return camera_data
    
    def _get_state_from_row(self, row: pd.Series) -> np.ndarray:
        """Extract state vector from data row with variable z_hat dimensions."""
        # Extract all z_hat dimensions dynamically
        z_hat_values = []
        for i in range(self.z_hat_dim):
            z_hat_values.append(row[f'z_hat_{i}'])
        
        # Combine z_hat with other state components
        state_values = z_hat_values + [row['aoi'], row['h_fading'], row['capacity']]
        state = np.array(state_values, dtype=np.float32)
        
        # Normalize AoI to [0, 1] range (AoI is at index z_hat_dim)
        aoi_idx = self.z_hat_dim
        state[aoi_idx] = min(state[aoi_idx] / self.max_aoi, 1.0)
        
        return state
    
    def reset(self) -> np.ndarray:
        """Reset environment and return initial state."""
        # Randomly sample a starting point in the data
        self.current_step = 0
        start_idx = random.randint(0, max(0, len(self.data) - self.episode_length))
        self.current_episode_data = self.data.iloc[start_idx:start_idx + self.episode_length].copy()
        
        if len(self.current_episode_data) == 0:
            # Fallback to first available sample
            self.current_episode_data = self.data.iloc[:1].copy()
        
        # Get initial state
        initial_row = self.current_episode_data.iloc[0]
        state = self._get_state_from_row(initial_row)
        
        return state
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Take a step in the environment.
        
        Args:
            action: Action index (corresponding to allowed_etas)
            
        Returns:
            next_state, reward, done, info
        """
        if action < 0 or action >= self.action_space_n:
            raise ValueError(f"Invalid action {action}, must be in [0, {self.action_space_n})")
        
        # Get current state info - ensure we don't go out of bounds
        if self.current_step >= len(self.current_episode_data):
            # Episode is done, return terminal state
            done = True
            next_state = np.zeros(self.state_dim, dtype=np.float32)
            info = {
                'eta_used': 0,
                'information_gain': 0.0,
                'bandwidth_penalty': 0.0,
                'z_hat_norm': 0.0,
                'capacity': 0.0,
                'aoi': 0,
                'camera': self.camera_name,
                'frame_t': 0
            }
            return next_state, 0.0, done, info
        
        current_row = self.current_episode_data.iloc[self.current_step]
        eta_used = self.allowed_etas[action]
        
        # Calculate reward using paper's objective function
        # Reward = I_L - λ * η (Equation 39)
        
        # Information available to transmit (from state) - variable dimensions
        z_hat_values = []
        for i in range(self.z_hat_dim):
            z_hat_values.append(current_row[f'z_hat_{i}'])
        z_hat = np.array(z_hat_values)
        z_hat_norm = np.linalg.norm(z_hat)
        capacity = current_row['capacity']
        current_aoi = current_row['aoi']
        
        # Paper's exact reward formulation: I_L - λ*η
        # I_L = information gain from transmission (scales with η through channel capacity)
        # λ = lambda penalty parameter
        # η = symbols allocated
        
        if eta_used == 0:
            # η=0: Don't transmit anything
            information_gain = 0.0  # No information transmitted
            bandwidth_penalty = 0.0  # No bandwidth used
        else:
            # η > 0: Transmit with eta_used symbols
            # I_L should scale with η through channel capacity (Paper Eq. 19-20)
            # Channel capacity = η * log2(1 + SNR)
            # Higher η = more channel capacity = better transmission = higher I_L
            channel_capacity = eta_used * np.log2(1 + capacity/100.0)  # Simplified SNR calculation
            max_capacity = max(self.allowed_etas) * np.log2(1 + capacity/100.0)  # Normalization factor
            capacity_efficiency = min(channel_capacity / max_capacity, 1.0) if max_capacity > 0 else 0.0
            
            # Information gain scales with η through capacity efficiency
            information_gain = z_hat_norm * capacity_efficiency
            bandwidth_penalty = self.lambda_penalty * eta_used
        
        # Paper's reward: I_L - λ*η
        reward = information_gain - bandwidth_penalty
        
        # Move to next step
        self.current_step += 1
        done = (self.current_step >= len(self.current_episode_data) or 
                self.current_step >= self.episode_length)
        
        # Get next state
        if not done and self.current_step < len(self.current_episode_data):
            next_row = self.current_episode_data.iloc[self.current_step]
            next_state = self._get_state_from_row(next_row)
        else:
            # Terminal state - return zeros
            next_state = np.zeros(self.state_dim, dtype=np.float32)
        
        # Info dictionary
        info = {
            'eta_used': eta_used,
            'information_gain': information_gain,
            'bandwidth_penalty': bandwidth_penalty,
            'z_hat_norm': z_hat_norm,
            'capacity': capacity,
            'aoi': current_aoi,
            'camera': self.camera_name,
            'frame_t': current_row['frame_t']
        }
        
        return next_state, reward, done, info
    
    def get_state_dim(self) -> int:
        """Get the dimension of the state space."""
        return self.state_dim
    
    def sample_action(self) -> int:
        """Sample a random action."""
        return random.randint(0, self.action_space_n - 1)
    
    def set_lambda(self, lambda_penalty: float):
        """Update lambda penalty parameter."""
        self.lambda_penalty = lambda_penalty
    
    def get_data_statistics(self) -> Dict:
        """Get statistics about the loaded data."""
        z_cols = ['z_hat_0', 'z_hat_1', 'z_hat_2', 'z_hat_3']
        z_data = self.data[z_cols].values
        z_norms = np.linalg.norm(z_data, axis=1)
        
        return {
            'total_samples': len(self.data),
            'camera': self.camera_name,
            'frame_range': (self.data['frame_t'].min(), self.data['frame_t'].max()),
            'aoi_range': (self.data['aoi'].min(), self.data['aoi'].max()),
            'z_hat_norm_stats': {
                'mean': z_norms.mean(),
                'std': z_norms.std(),
                'min': z_norms.min(),
                'max': z_norms.max(),
                'non_zero_pct': (z_norms > 1e-6).mean() * 100
            },
            'capacity_stats': {
                'mean': self.data['capacity'].mean(),
                'std': self.data['capacity'].std(),
                'min': self.data['capacity'].min(),
                'max': self.data['capacity'].max(),
                'zero_pct': (self.data['capacity'] == 0).mean() * 100
            }
        }

def create_multi_eta_environment(
    camera_id: int = 0,
    eta_data_paths: Dict[int, str] = None,
    **kwargs
) -> RealDataVIBDispatcherEnv:
    """
    Create environment that can handle multiple eta values.
    
    This is for future use when you have CSV files for all eta values.
    
    Args:
        camera_id: Camera to use
        eta_data_paths: Dictionary mapping eta values to CSV paths
        **kwargs: Additional environment parameters
        
    Returns:
        Configured environment
    """
    if eta_data_paths is None:
        # Default to current data for eta=4
        eta_data_paths = {4: "data/eta_4_scheduler_input_multi_camera.csv"}
    
    env = RealDataVIBDispatcherEnv(
        camera_id=camera_id,
        eta_data_paths=eta_data_paths,
        **kwargs
    )
    
    return env

if __name__ == "__main__":
    # Test the environment
    print("Testing RealDataVIBDispatcherEnv...")
    
    # Test each camera
    for camera_id in range(4):
        print(f"\n🎥 Testing Camera {camera_id}:")
        
        try:
            env = RealDataVIBDispatcherEnv(camera_id=camera_id)
            
            # Get statistics
            stats = env.get_data_statistics()
            print(f"   Data samples: {stats['total_samples']:,}")
            print(f"   Z_hat norm: {stats['z_hat_norm_stats']['mean']:.3f} ± {stats['z_hat_norm_stats']['std']:.3f}")
            print(f"   Non-zero z_hat: {stats['z_hat_norm_stats']['non_zero_pct']:.1f}%")
            
            # Test episode
            state = env.reset()
            print(f"   Initial state shape: {state.shape}")
            print(f"   Initial state: {state}")
            
            # Take a few steps
            total_reward = 0
            for step in range(5):
                action = env.sample_action()
                next_state, reward, done, info = env.step(action)
                total_reward += reward
                
                print(f"   Step {step}: action={action} (η={info['eta_used']}), reward={reward:.3f}, done={done}")
                
                if done:
                    break
            
            print(f"   Episode reward: {total_reward:.3f}")
            
        except Exception as e:
            print(f"   ❌ Error: {e}")
    
    print("\n✅ Environment testing complete!")