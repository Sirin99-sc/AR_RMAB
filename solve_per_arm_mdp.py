#!/usr/bin/env python3
"""
Per-Arm MDP Solver for Equation 39
==================================

Implements the paper's equation 39 for per-arm MDP optimization:
sup E[∑_{t=0}^∞ γ^t (I_L_n(Y_{n,t}, V_{n,t}; Z̃_{n,t-Δn(t)}, Δn(t)) - λη_{n,t})]

Key Features:
- Trains only cam1 and cam3 (camera IDs 0 and 2)
- Budget constraint: 12 symbols total (non-discounted)
- Action space: [0, 4, 8] symbols
- Pre-trains PPO agents, then fine-tunes λ
- Saves Q-tables and model weights at each λ iteration
- Plots convergence and usage rate
"""

import sys
import os
sys.path.append('src')

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import json
import pickle
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import datetime
import logging

# Import our modules
from src.rl.ppo_core import PPOConfig
from src.rl.ppo_models import PPODispatcherModel
from src.rl.env_real_data_dispatcher import RealDataVIBDispatcherEnv
from src.rl.train_real_data_dispatcher import train_real_data_dispatcher

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class PerArmMDPConfig:
    """Configuration for per-arm MDP solver."""
    
    # Problem setup from paper
    cameras: List[int] = None  # Will be set to [0, 2] for cam1, cam3
    action_space: List[int] = None  # Will be set to [0, 4, 8]
    budget_total: float = 8.0  # κBτ = 12 symbols per slot (total across cameras)
    gamma: float = 0.95  # Discount factor from paper
    
    # VIB parameters from paper
    beta_values: Dict[int, float] = None  # Beta values for each camera (should be 0.01)
    
    # Data and environment - USE BOTH DATASETS
    data_paths: Dict[int, str] = None  # Will map eta values to dataset paths
    max_aoi: int = 30
    
    # PPO pre-training configuration
    ppo_pretrain_iters: int = 100  # Thorough pre-training
    ppo_lr: float = 1e-3
    ppo_clip_ratio: float = 0.15
    ppo_entropy_coef: float = 0.05
    ppo_steps_per_rollout: int = 2048
    ppo_minibatch_size: int = 512
    
    # Lambda optimization
    lambda_init: float = 0.0
    lambda_max_iters: int = 20
    lambda_lr: float = 0.05  # Higher ADAM learning rate for faster λ convergence
    lambda_tolerance: float = 0.05  # Budget tolerance
    
    # Evaluation
    eval_episodes: int = 10
    eval_steps_per_episode: int = 200
    
    # Saving
    save_dir: str = "results/per_arm_mdp"
    save_every_iteration: bool = True
    
    # Optimization mode
    use_fast_interpolation: bool = False  # Use Q-table interpolation instead of PPO training
    
    def __post_init__(self):
        """Set default values after initialization."""
        if self.cameras is None:
            self.cameras = [0, 2]  # cam1, cam3
        if self.action_space is None:
            self.action_space = [0, 4, 8]
        if self.data_paths is None:
            # Map eta values to their corresponding datasets
            self.data_paths = {
                4: "data/eta_4_scheduler_input_multi_camera.csv",
                8: "data/eta_8_scheduler_input_multi_camera.csv",
                0: "data/eta_4_scheduler_input_multi_camera.csv"  # Use eta_4 for eta=0 (no transmission)
            }
        if self.beta_values is None:
            # Set beta=0.01 for both cameras as specified in the paper
            self.beta_values = {camera_id: 0.01 for camera_id in self.cameras}

class PerArmMDPSolver:
    """
    Solves the per-arm MDP problem from equation 39.
    
    Each camera solves: sup E[∑_{t=0}^∞ γ^t (I_L - λη)]
    Subject to: ∑_cameras η_per_slot ≤ budget
    """
    
    def __init__(self, config: PerArmMDPConfig):
        self.config = config
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # Results tracking
        self.optimization_results = {
            'lambda_history': [],
            'usage_history': [],
            'budget_gaps': [],
            'camera_usage': {f'cam{cid+1}': [] for cid in config.cameras},
            'rewards': [],
            'converged': False,
            'final_lambda': 0.0
        }
        
        # Create save directory
        self.save_dir = Path(config.save_dir)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = self.save_dir / f"run_{timestamp}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"🎯 Initialized Per-Arm MDP Solver")
        logger.info(f"   Cameras: {[f'cam{c+1}' for c in config.cameras]}")
        logger.info(f"   Action space: {config.action_space}")
        logger.info(f"   Budget: {config.budget_total} symbols/slot")
        logger.info(f"   Beta values: {config.beta_values} (VIB parameters)")
        logger.info(f"   Save directory: {self.run_dir}")
    
    def create_ppo_config(self) -> PPOConfig:
        """Create PPO configuration for training."""
        return PPOConfig(
            lr=self.config.ppo_lr,
            gamma=self.config.gamma,
            clip_ratio=self.config.ppo_clip_ratio,
            train_iters=self.config.ppo_pretrain_iters,
            minibatch_size=self.config.ppo_minibatch_size,
            steps_per_rollout=self.config.ppo_steps_per_rollout,
            entropy_coef=self.config.ppo_entropy_coef,
            value_coef=0.5,
            max_grad_norm=0.5,
            device=self.device
        )
    
    def pretrain_ppo_agents(self, lambda_value: float = 0.0) -> Dict[int, PPODispatcherModel]:
        """
        Pre-train PPO agents for each camera with given λ.
        
        When λ=0: Agents should learn to prefer η=8 (max reward, no penalty)
        When λ>0: Agents balance reward vs bandwidth cost
        """
        logger.info(f"🏋️ Pre-training PPO agents with λ = {lambda_value:.6f}")
        
        agents = {}
        ppo_config = self.create_ppo_config()
        
        # DEBUG: Show actual config values
        print(f"   🔍 PPO Config: train_iters={ppo_config.train_iters}, lr={ppo_config.lr}")
        print(f"   🔍 Expected: train_iters={self.config.ppo_pretrain_iters}")
        
        for i, camera_id in enumerate(self.config.cameras):
            logger.info(f"   Training cam{camera_id+1} (camera_id={camera_id})...")
            
            # Train PPO agent for this camera with multi-eta support
            # We use eta_4 dataset as the primary training data
            model = train_real_data_dispatcher(
                camera_id=camera_id,
                lambda_penalty=lambda_value,
                ppo_config=ppo_config,
                data_path=self.config.data_paths[4],  # Primary dataset
                max_aoi=self.config.max_aoi,
                gamma=self.config.gamma,
                seed=42 + i
            )
            
            agents[camera_id] = model
            
            # Test the agent quickly
            test_usage = self._quick_test_agent(model, camera_id, lambda_value)
            logger.info(f"   cam{camera_id+1} avg usage: {test_usage:.2f} symbols/slot")
        
        return agents
    
    def _quick_test_agent(self, model: PPODispatcherModel, camera_id: int, lambda_value: float) -> float:
        """Quick test of an agent to see its usage pattern."""
        env = RealDataVIBDispatcherEnv(
            camera_id=camera_id,
            data_path=self.config.data_paths[4],  # Use eta_4 as default
            lambda_penalty=lambda_value,
            max_aoi=self.config.max_aoi,
            gamma=self.config.gamma,
            allowed_etas=self.config.action_space,
            eta_data_paths=self.config.data_paths,  # Pass all datasets
            seed=42
        )
        
        total_usage = 0
        num_steps = 50
        
        obs = env.reset()
        for _ in range(num_steps):
            action = model.act(obs)
            obs, _, done, _ = env.step(action)
            total_usage += env.allowed_etas[action]
            if done:
                obs = env.reset()
        
        return total_usage / num_steps
    
    def evaluate_agents(self, agents: Dict[int, PPODispatcherModel], 
                       lambda_value: float) -> Dict[str, float]:
        """
        Evaluate agents to compute usage following equation (17): ∑_{n=1}^N η_{n,t} ≤ κBτ, ∀t
        
        This implements the NON-DISCOUNTED per-slot budget constraint from the paper.
        """
        slot_usage_violations = 0  # Count slots that exceed budget
        total_slot_usage = 0  # Sum of usage across all slots
        camera_usage = {cid: 0 for cid in self.config.cameras}
        total_rewards = 0
        total_slots = 0
        
        for episode in range(self.config.eval_episodes):
            # Create environments for each camera with multi-eta support
            envs = {}
            observations = {}
            
            for camera_id in self.config.cameras:
                env = RealDataVIBDispatcherEnv(
                    camera_id=camera_id,
                    data_path=self.config.data_paths[4],  # Use eta_4 as default
                    lambda_penalty=lambda_value,
                    max_aoi=self.config.max_aoi,
                    gamma=self.config.gamma,
                    allowed_etas=self.config.action_space,
                    eta_data_paths=self.config.data_paths,  # Pass all datasets
                    seed=42 + episode * 100 + camera_id
                )
                envs[camera_id] = env
                observations[camera_id] = env.reset()
            
            # Run episode
            episode_camera_usage = {cid: 0 for cid in self.config.cameras}
            episode_rewards = 0
            
            for step in range(self.config.eval_steps_per_episode):
                # EQUATION (17): Check per-slot constraint ∑_{n=1}^N η_{n,t} ≤ κBτ
                slot_usage = 0  # Total usage in this time slot across all cameras
                step_camera_usage = {cid: 0 for cid in self.config.cameras}
                
                # Each camera acts independently (per-arm MDP from equation 39)
                for camera_id in self.config.cameras:
                    # Get action from agent
                    action = agents[camera_id].act(observations[camera_id])
                    eta_used = self.config.action_space[action]
                    
                    # Step environment
                    obs, reward, done, info = envs[camera_id].step(action)
                    observations[camera_id] = obs
                    
                    # Track this camera's usage in this slot
                    step_camera_usage[camera_id] = eta_used
                    slot_usage += eta_used  # Total usage in this slot
                    
                    # Equation (39): Discounted reward for this camera
                    gamma_t = self.config.gamma ** step
                    episode_rewards += gamma_t * reward
                    
                    if done:
                        observations[camera_id] = envs[camera_id].reset()
                
                # Check equation (17) constraint for this slot
                if slot_usage > self.config.budget_total:
                    slot_usage_violations += 1
                
                total_slot_usage += slot_usage
                total_slots += 1
                
                # Accumulate per-camera usage
                for camera_id in self.config.cameras:
                    episode_camera_usage[camera_id] += step_camera_usage[camera_id]
            
            # Accumulate across episodes
            for camera_id in self.config.cameras:
                camera_usage[camera_id] += episode_camera_usage[camera_id]
            
            total_rewards += episode_rewards
        
        # Calculate averages
        avg_slot_usage = total_slot_usage / total_slots
        avg_camera_usage_per_step = {
            cid: camera_usage[cid] / total_slots 
            for cid in self.config.cameras
        }
        violation_rate = slot_usage_violations / total_slots
        avg_total_rewards = total_rewards / self.config.eval_episodes
        
        return {
            'total_usage_per_step': avg_slot_usage,  # Average usage per slot
            'camera_usage_per_step': avg_camera_usage_per_step,
            'total_rewards': avg_total_rewards,
            'budget_gap': avg_slot_usage - self.config.budget_total,  # Gap from equation (17)
            'violation_rate': violation_rate,  # Fraction of slots exceeding budget
            'total_slots_evaluated': total_slots
        }
    
    def extract_and_save_qtables(self, agents: Dict[int, PPODispatcherModel], 
                                lambda_value: float, iteration: int):
        """Extract Q-tables from PPO agents and save them."""
        qtables_dir = self.run_dir / "qtables"
        qtables_dir.mkdir(exist_ok=True)
        
        for camera_id, model in agents.items():
            # Extract Q-table approximation from PPO model
            qtable = self._extract_qtable_from_ppo(model, camera_id, lambda_value)
            
            # Save Q-table
            filename = f"qtable_cam{camera_id+1}_lambda{lambda_value:.6f}_iter{iteration:03d}.pkl"
            filepath = qtables_dir / filename
            
            with open(filepath, 'wb') as f:
                pickle.dump(qtable, f)
            
            logger.info(f"💾 Saved Q-table: {filename}")
    
    def _extract_qtable_from_ppo(self, model: PPODispatcherModel, camera_id: int, 
                                lambda_value: float) -> Dict:
        """Extract Q-table approximation from trained PPO model."""
        env = RealDataVIBDispatcherEnv(
            camera_id=camera_id,
            data_path=self.config.data_paths[4],  # Use eta_4 as default
            lambda_penalty=lambda_value,
            max_aoi=self.config.max_aoi,
            gamma=self.config.gamma,
            allowed_etas=self.config.action_space,
            eta_data_paths=self.config.data_paths,  # Pass all datasets
            seed=42
        )
        
        # Sample states and compute Q-values
        num_states = 500
        states = []
        q_values = []
        optimal_actions = []
        
        for _ in range(num_states):
            state = env.reset()
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(model.device)
            
            with torch.no_grad():
                # Get action probabilities
                logits = model.actor(state_tensor)
                action_probs = torch.softmax(logits, dim=-1)
                
                # Get state value
                state_value = model.critic(state_tensor).item()
                
                # Approximate Q-values using value function and policy
                q_vals = []
                for action_idx in range(len(self.config.action_space)):
                    # Q(s,a) ≈ V(s) + log π(a|s)
                    q_val = state_value + torch.log(action_probs[0, action_idx] + 1e-8).item()
                    q_vals.append(q_val)
                
                optimal_action = int(torch.argmax(logits, dim=-1).item())
            
            states.append(state.tolist())
            q_values.append(q_vals)
            optimal_actions.append(optimal_action)
        
        return {
            'lambda_value': lambda_value,
            'camera_id': camera_id,
            'beta_value': self.config.beta_values[camera_id],  # Include beta=0.01
            'states': states,
            'q_values': q_values,
            'optimal_actions': optimal_actions,
            'action_space': self.config.action_space,
            'num_states': num_states,
            'camera_name': f'cam{camera_id+1}'
        }
    
    def save_model_weights(self, agents: Dict[int, PPODispatcherModel], 
                          lambda_value: float, iteration: int):
        """Save PPO model weights."""
        models_dir = self.run_dir / "models"
        models_dir.mkdir(exist_ok=True)
        
        for camera_id, model in agents.items():
            filename = f"ppo_cam{camera_id+1}_lambda{lambda_value:.6f}_iter{iteration:03d}.pth"
            filepath = models_dir / filename
            
            torch.save({
                'actor_state_dict': model.actor.state_dict(),
                'critic_state_dict': model.critic.state_dict(),
                'lambda_value': lambda_value,
                'beta_value': self.config.beta_values[camera_id],  # Include beta=0.01
                'iteration': iteration,
                'camera_id': camera_id,
                'camera_name': f'cam{camera_id+1}'
            }, filepath)
            
            logger.info(f"💾 Saved model weights: {filename}")
    
    def load_existing_qtables(self) -> Dict[int, Dict[float, Dict]]:
        """Load all existing Q-tables from previous runs for interpolation."""
        print("🔍 Loading existing Q-tables for interpolation...")
        
        qtable_data = {camera_id: {} for camera_id in self.config.cameras}
        
        # Scan all previous runs
        results_dir = Path(self.config.save_dir)
        if not results_dir.exists():
            print("   ⚠️  No previous runs found")
            return qtable_data
        
        qtable_count = 0
        for run_dir in results_dir.glob("run_*"):
            qtables_dir = run_dir / "qtables"
            if not qtables_dir.exists():
                continue
                
            for qtable_file in qtables_dir.glob("qtable_*.pkl"):
                try:
                    with open(qtable_file, 'rb') as f:
                        qtable = pickle.load(f)
                    
                    camera_id = qtable['camera_id']
                    lambda_value = qtable['lambda_value']
                    
                    if camera_id in self.config.cameras:
                        qtable_data[camera_id][lambda_value] = qtable
                        qtable_count += 1
                        
                except Exception as e:
                    print(f"   ⚠️  Failed to load {qtable_file}: {e}")
        
        # Print summary
        for camera_id in self.config.cameras:
            lambdas = sorted(qtable_data[camera_id].keys())
            print(f"   📊 cam{camera_id+1}: {len(lambdas)} Q-tables (λ: {min(lambdas) if lambdas else 'N/A':.3f} to {max(lambdas) if lambdas else 'N/A':.3f})")
        
        print(f"   ✅ Loaded {qtable_count} Q-tables total")
        return qtable_data
    
    def interpolate_qtable(self, qtable_data: Dict[float, Dict], target_lambda: float) -> Dict:
        """Interpolate Q-table for target lambda value using logarithmic interpolation."""
        available_lambdas = sorted(qtable_data.keys())
        
        if not available_lambdas:
            raise ValueError("No Q-tables available for interpolation")
        
        # Exact match
        if target_lambda in available_lambdas:
            return qtable_data[target_lambda]
        
        # Find bounding lambda values
        lower_lambda = None
        upper_lambda = None
        
        for lam in available_lambdas:
            if lam <= target_lambda:
                lower_lambda = lam
            if lam >= target_lambda and upper_lambda is None:
                upper_lambda = lam
                break
        
        # Extrapolation cases
        if lower_lambda is None:
            print(f"   📉 Extrapolating below λ={available_lambdas[0]:.6f}")
            return qtable_data[available_lambdas[0]]
        
        if upper_lambda is None:
            print(f"   📈 Extrapolating above λ={available_lambdas[-1]:.6f}")
            return qtable_data[available_lambdas[-1]]
        
        # Logarithmic interpolation (better for exponential λ effects)
        # Lambda has exponential effects on policy: small Δλ → large policy changes
        # Log-space interpolation captures this non-linear behavior better than linear
        epsilon = 1e-8  # Small value to handle λ=0
        log_lower = np.log(lower_lambda + epsilon)
        log_upper = np.log(upper_lambda + epsilon) 
        log_target = np.log(target_lambda + epsilon)
        
        alpha = (log_target - log_lower) / (log_upper - log_lower)
        print(f"   🔄 Log-interpolating between λ={lower_lambda:.6f} and λ={upper_lambda:.6f} (α={alpha:.3f})")
        
        lower_qtable = qtable_data[lower_lambda]
        upper_qtable = qtable_data[upper_lambda]
        
        # Interpolate Q-values
        interpolated_q_values = []
        for i in range(len(lower_qtable['q_values'])):
            lower_q = lower_qtable['q_values'][i]
            upper_q = upper_qtable['q_values'][i]
            
            interpolated_q = [
                (1 - alpha) * lower_q[j] + alpha * upper_q[j]
                for j in range(len(lower_q))
            ]
            interpolated_q_values.append(interpolated_q)
        
        # Create interpolated Q-table
        interpolated_qtable = lower_qtable.copy()
        interpolated_qtable.update({
            'lambda_value': target_lambda,
            'q_values': interpolated_q_values,
            'optimal_actions': [
                int(np.argmax(q_vals)) for q_vals in interpolated_q_values
            ],
            'interpolated': True,
            'source_lambdas': [lower_lambda, upper_lambda],
            'interpolation_weight': alpha
        })
        
        return interpolated_qtable
    
    def evaluate_interpolated_policy(self, qtable_data: Dict[int, Dict[float, Dict]], 
                                   lambda_value: float) -> Dict:
        """Evaluate policies using logarithmically interpolated Q-tables instead of PPO agents."""
        print(f"   🎯 Evaluating interpolated policies for λ={lambda_value:.6f}")
        
        # Interpolate Q-tables for each camera
        interpolated_qtables = {}
        for camera_id in self.config.cameras:
            interpolated_qtables[camera_id] = self.interpolate_qtable(
                qtable_data[camera_id], lambda_value
            )
        
        # Run evaluation episodes
        total_usage_per_step = 0.0
        camera_usage_per_step = {cam_id: 0.0 for cam_id in self.config.cameras}
        total_rewards = 0.0
        violation_count = 0
        total_steps = 0
        
        for episode in range(self.config.eval_episodes):
            # Create environments for each camera
            envs = {}
            for camera_id in self.config.cameras:
                envs[camera_id] = RealDataVIBDispatcherEnv(
                    camera_id=camera_id,
                    data_path=self.config.data_paths[4],
                    lambda_penalty=lambda_value,
                    max_aoi=self.config.max_aoi,
                    gamma=self.config.gamma,
                    allowed_etas=self.config.action_space,
                    eta_data_paths=self.config.data_paths,
                    seed=42 + episode
                )
            
            # Reset environments
            states = {cam_id: envs[cam_id].reset() for cam_id in self.config.cameras}
            
            episode_usage = 0.0
            episode_camera_usage = {cam_id: 0.0 for cam_id in self.config.cameras}
            episode_rewards = 0.0
            
            for step in range(self.config.eval_steps_per_episode):
                step_usage = 0.0
                step_rewards = 0.0
                
                for camera_id in self.config.cameras:
                    # Get action from interpolated Q-table
                    state = states[camera_id]
                    action_idx = self._get_action_from_qtable(
                        state, interpolated_qtables[camera_id]
                    )
                    eta_value = self.config.action_space[action_idx]
                    
                    # Take action in environment
                    next_state, reward, done, info = envs[camera_id].step(action_idx)
                    
                    step_usage += eta_value
                    episode_camera_usage[camera_id] += eta_value
                    step_rewards += reward
                    
                    states[camera_id] = next_state
                    
                    if done:
                        states[camera_id] = envs[camera_id].reset()
                
                # Check budget violation
                if step_usage > self.config.budget_total:
                    violation_count += 1
                
                episode_usage += step_usage
                episode_rewards += step_rewards
                total_steps += 1
            
            total_usage_per_step += episode_usage / self.config.eval_steps_per_episode
            total_rewards += episode_rewards
            
            for camera_id in self.config.cameras:
                camera_usage_per_step[camera_id] += (
                    episode_camera_usage[camera_id] / self.config.eval_steps_per_episode
                )
        
        # Average across episodes
        avg_total_usage = total_usage_per_step / self.config.eval_episodes
        avg_camera_usage = {
            cam_id: usage / self.config.eval_episodes 
            for cam_id, usage in camera_usage_per_step.items()
        }
        avg_rewards = total_rewards / self.config.eval_episodes
        violation_rate = violation_count / total_steps
        
        return {
            'total_usage_per_step': avg_total_usage,
            'camera_usage_per_step': avg_camera_usage,
            'budget_gap': avg_total_usage - self.config.budget_total,
            'violation_rate': violation_rate,
            'total_rewards': avg_rewards,
            'interpolated': True
        }
    
    def _get_action_from_qtable(self, state: np.ndarray, qtable: Dict) -> int:
        """Get action from Q-table by finding closest state."""
        # Find closest state in Q-table
        min_distance = float('inf')
        best_action = 0
        
        for i, saved_state in enumerate(qtable['states']):
            distance = np.linalg.norm(np.array(state) - np.array(saved_state))
            if distance < min_distance:
                min_distance = distance
                best_action = qtable['optimal_actions'][i]
        
        return best_action
    
    def save_interpolated_qtables(self, qtable_data: Dict[int, Dict[float, Dict]], 
                                  lambda_value: float, iteration: int):
        """Save interpolated Q-tables from fast optimization mode."""
        qtables_dir = self.run_dir / "qtables"
        qtables_dir.mkdir(exist_ok=True)
        
        for camera_id in self.config.cameras:
            # Generate interpolated Q-table for this camera
            interpolated_qtable = self.interpolate_qtable(
                qtable_data[camera_id], lambda_value
            )
            
            # Save interpolated Q-table
            filename = f"qtable_cam{camera_id+1}_lambda{lambda_value:.6f}_iter{iteration:03d}_interp.pkl"
            filepath = qtables_dir / filename
            
            with open(filepath, 'wb') as f:
                pickle.dump(interpolated_qtable, f)
            
            logger.info(f"💾 Saved interpolated Q-table: {filename}")
    
    def optimize_lambda_fast(self) -> Tuple[float, None]:
        """
        Fast λ optimization using Q-table interpolation (no PPO training).
        
        Uses pre-computed Q-tables from previous runs and interpolates
        between them for much faster optimization.
        """
        logger.info(f"🚀 Starting FAST λ optimization using Q-table interpolation")
        logger.info(f"🎯 Target: ∑_cameras η_per_slot ≤ {self.config.budget_total}")
        
        # Load existing Q-tables
        qtable_data = self.load_existing_qtables()
        
        # Check if we have enough data
        min_qtables_per_camera = 2
        for camera_id in self.config.cameras:
            if len(qtable_data[camera_id]) < min_qtables_per_camera:
                print(f"❌ Insufficient Q-tables for cam{camera_id+1}: {len(qtable_data[camera_id])} < {min_qtables_per_camera}")
                print("   Need to run regular PPO training first to generate Q-tables")
                return self.optimize_lambda()  # Fall back to regular training
        
        print("✅ Sufficient Q-tables found - proceeding with interpolation")
        
        # Initialize
        lambda_current = self.config.lambda_init
        
        # ADAM optimizer state for λ
        adam_m = 0.0
        adam_v = 0.0
        beta1, beta2 = 0.9, 0.999
        epsilon = 1e-8
        
        print(f"\n{'='*80}")
        print(f"FAST PER-ARM MDP OPTIMIZATION (Q-table Log-Interpolation)")
        print(f"{'='*80}")
        print(f"Budget: {self.config.budget_total} symbols/slot | Cameras: {[f'cam{c+1}' for c in self.config.cameras]}")
        print(f"Action space: {self.config.action_space} | Mode: Logarithmic Q-table interpolation")
        print(f"Constraint: Equation (17) ∑_n η_n,t ≤ κBτ ∀t (per-slot, non-discounted)")
        print(f"{'Iter':>4} {'Lambda':>10} {'Usage':>8} {'Budget':>8} {'Gap':>8} {'Cam1':>6} {'Cam3':>6} {'Violate%':>8} {'Status':>10}")
        print(f"{'-'*4} {'-'*10} {'-'*8} {'-'*8} {'-'*8} {'-'*6} {'-'*6} {'-'*8} {'-'*10}")
        
        for iteration in range(self.config.lambda_max_iters):
            # Step 1: Evaluate using interpolated Q-tables (much faster than PPO!)
            eval_results = self.evaluate_interpolated_policy(qtable_data, lambda_current)
            
            total_usage = eval_results['total_usage_per_step']
            budget_gap = eval_results['budget_gap']
            camera_usage = eval_results['camera_usage_per_step']
            violation_rate = eval_results['violation_rate']
            
            # Step 2: Save interpolated Q-tables (for reference and analysis)
            if self.config.save_every_iteration:
                self.save_interpolated_qtables(qtable_data, lambda_current, iteration)
            
            # Step 3: Track results
            self.optimization_results['lambda_history'].append(lambda_current)
            self.optimization_results['usage_history'].append(total_usage)
            self.optimization_results['budget_gaps'].append(budget_gap)
            self.optimization_results['rewards'].append(eval_results['total_rewards'])
            
            for camera_id in self.config.cameras:
                cam_name = f'cam{camera_id+1}'
                self.optimization_results['camera_usage'][cam_name].append(
                    camera_usage[camera_id]
                )
            
            # Step 4: Check convergence
            converged = abs(budget_gap) < self.config.lambda_tolerance
            status = "CONVERGED" if converged else "INTERP"
            
            # Print progress
            cam1_usage = camera_usage[0] if 0 in camera_usage else 0
            cam3_usage = camera_usage[2] if 2 in camera_usage else 0
            
            print(f"{iteration:4d} {lambda_current:10.6f} {total_usage:8.2f} "
                  f"{self.config.budget_total:8.1f} {budget_gap:8.2f} "
                  f"{cam1_usage:6.2f} {cam3_usage:6.2f} {violation_rate*100:8.1f} {status:>10}")
            
            # Show reward analysis (why agents still choose high η)
            if iteration % 3 == 0:  # Every 3rd iteration
                self._show_reward_analysis(lambda_current)
            
            if converged:
                self.optimization_results['converged'] = True
                self.optimization_results['final_lambda'] = lambda_current
                logger.info(f"✅ Converged at λ* = {lambda_current:.6f}")
                break
            
            # Step 5: Update λ using ADAM
            # Gradient: ∂L/∂λ = usage - budget
            gradient = budget_gap  # If usage > budget, increase λ
            
            # ADAM update
            adam_m = beta1 * adam_m + (1 - beta1) * gradient
            adam_v = beta2 * adam_v + (1 - beta2) * (gradient ** 2)
            
            # Bias correction
            m_hat = adam_m / (1 - beta1 ** (iteration + 1))
            v_hat = adam_v / (1 - beta2 ** (iteration + 1))
            
            # Update λ with projection to [0, ∞)
            lambda_current = max(0.0, lambda_current + self.config.lambda_lr * m_hat / (np.sqrt(v_hat) + epsilon))
        
        self.optimization_results['final_lambda'] = lambda_current
        return lambda_current, None  # No agents since we used interpolation
    
    def optimize_lambda(self) -> Tuple[float, Dict[int, PPODispatcherModel]]:
        """
        Optimize λ using gradient ascent to satisfy budget constraint.
        
        The dual problem: min_λ L(λ) where L(λ) = max_π J(π,λ)
        """
        logger.info(f"🚀 Starting λ optimization for per-arm MDP")
        logger.info(f"🎯 Target: ∑_cameras η_per_slot ≤ {self.config.budget_total}")
        
        # Initialize
        lambda_current = self.config.lambda_init
        agents = None
        
        # ADAM optimizer state for λ
        adam_m = 0.0
        adam_v = 0.0
        beta1, beta2 = 0.9, 0.999
        epsilon = 1e-8
        
        print(f"\n{'='*80}")
        print(f"PER-ARM MDP OPTIMIZATION (Equation 39)")
        print(f"{'='*80}")
        print(f"Budget: {self.config.budget_total} symbols/slot | Cameras: {[f'cam{c+1}' for c in self.config.cameras]}")
        print(f"Action space: {self.config.action_space} | Expected at λ=0: both cameras choose η=8")
        print(f"Constraint: Equation (17) ∑_n η_n,t ≤ κBτ ∀t (per-slot, non-discounted)")
        print(f"{'Iter':>4} {'Lambda':>10} {'Usage':>8} {'Budget':>8} {'Gap':>8} {'Cam1':>6} {'Cam3':>6} {'Violate%':>8} {'Status':>10}")
        print(f"{'-'*4} {'-'*10} {'-'*8} {'-'*8} {'-'*8} {'-'*6} {'-'*6} {'-'*8} {'-'*10}")
        
        for iteration in range(self.config.lambda_max_iters):
            # Step 1: Train/update PPO agents with current λ
            if iteration == 0:
                # Initial pre-training
                agents = self.pretrain_ppo_agents(lambda_current)
            else:
                # Fine-tune existing agents with new λ
                agents = self._finetune_agents(agents, lambda_current)
            
            # Step 2: Evaluate performance
            eval_results = self.evaluate_agents(agents, lambda_current)
            
            total_usage = eval_results['total_usage_per_step']
            budget_gap = eval_results['budget_gap']
            camera_usage = eval_results['camera_usage_per_step']
            violation_rate = eval_results['violation_rate']
            
            # Step 3: Save Q-tables and model weights
            if self.config.save_every_iteration:
                self.extract_and_save_qtables(agents, lambda_current, iteration)
                self.save_model_weights(agents, lambda_current, iteration)
            
            # Step 4: Track results
            self.optimization_results['lambda_history'].append(lambda_current)
            self.optimization_results['usage_history'].append(total_usage)
            self.optimization_results['budget_gaps'].append(budget_gap)
            self.optimization_results['rewards'].append(eval_results['total_rewards'])
            
            for camera_id in self.config.cameras:
                cam_name = f'cam{camera_id+1}'
                self.optimization_results['camera_usage'][cam_name].append(
                    camera_usage[camera_id]
                )
            
            # Step 5: Check convergence
            converged = abs(budget_gap) < self.config.lambda_tolerance
            status = "CONVERGED" if converged else "TRAINING"
            
            # Print progress
            cam1_usage = camera_usage[0] if 0 in camera_usage else 0
            cam3_usage = camera_usage[2] if 2 in camera_usage else 0
            
            print(f"{iteration:4d} {lambda_current:10.6f} {total_usage:8.2f} "
                  f"{self.config.budget_total:8.1f} {budget_gap:8.2f} "
                  f"{cam1_usage:6.2f} {cam3_usage:6.2f} {violation_rate*100:8.1f} {status:>10}")
            
            # Show reward analysis (why agents still choose high η)
            if iteration % 3 == 0:  # Every 3rd iteration
                self._show_reward_analysis(lambda_current)
            
            if converged:
                self.optimization_results['converged'] = True
                self.optimization_results['final_lambda'] = lambda_current
                logger.info(f"✅ Converged at λ* = {lambda_current:.6f}")
                break
            
            # Step 6: Update λ using ADAM
            # Gradient: ∂L/∂λ = usage - budget
            gradient = budget_gap  # If usage > budget, increase λ
            
            # ADAM update
            adam_m = beta1 * adam_m + (1 - beta1) * gradient
            adam_v = beta2 * adam_v + (1 - beta2) * (gradient ** 2)
            
            # Bias correction
            m_hat = adam_m / (1 - beta1 ** (iteration + 1))
            v_hat = adam_v / (1 - beta2 ** (iteration + 1))
            
            # Update λ with projection to [0, ∞)
            lambda_current = max(0.0, lambda_current + self.config.lambda_lr * m_hat / (np.sqrt(v_hat) + epsilon))
        
        self.optimization_results['final_lambda'] = lambda_current
        return lambda_current, agents
    
    def _finetune_agents(self, agents: Dict[int, PPODispatcherModel], 
                        lambda_value: float) -> Dict[int, PPODispatcherModel]:
        """Fine-tune existing agents with new λ value (more training for convergence)."""
        
        # Create a separate config for fine-tuning (don't modify the original)
        finetune_config = PPOConfig(
            lr=self.config.ppo_lr,
            gamma=self.config.gamma,
            clip_ratio=self.config.ppo_clip_ratio,
            train_iters=40,  # Fine-tuning iterations
            minibatch_size=self.config.ppo_minibatch_size,
            steps_per_rollout=self.config.ppo_steps_per_rollout,
            entropy_coef=self.config.ppo_entropy_coef,
            value_coef=0.5,
            max_grad_norm=0.5,
            device=self.device
        )
        
        for i, camera_id in enumerate(self.config.cameras):
            # Fine-tune this agent
            model = train_real_data_dispatcher(
                camera_id=camera_id,
                lambda_penalty=lambda_value,
                ppo_config=finetune_config,
                data_path=self.config.data_paths[4],  # Use eta_4 as primary
                max_aoi=self.config.max_aoi,
                gamma=self.config.gamma,
                seed=42 + i + 1000  # Different seed for fine-tuning
            )
            agents[camera_id] = model
        
        return agents
    
    def _show_reward_analysis(self, lambda_value: float):
        """Show why agents are choosing their current actions."""
        print(f"   💡 Reward Analysis (λ={lambda_value:.6f}):")
        
        # Estimate typical rewards for different η values
        typical_info_gain = 1.5  # Estimated from debug_reward_function.py
        
        rewards = {}
        for eta in self.config.action_space:
            if eta == 0:
                info_gain = 0.0
            else:
                # Scale information gain by eta (rough approximation)
                info_gain = typical_info_gain * (eta / max(self.config.action_space))
            
            penalty = lambda_value * eta
            net_reward = info_gain - penalty
            rewards[eta] = net_reward
            
            print(f"      η={eta}: I_L≈{info_gain:.3f} - λη≈{penalty:.3f} = {net_reward:.3f}")
        
        best_eta = max(rewards.keys(), key=lambda k: rewards[k])
        print(f"      → Best choice: η={best_eta} (agents should prefer this)")
        
        # Check if λ is high enough to matter
        penalty_ratio = (lambda_value * 8) / typical_info_gain
        if penalty_ratio < 0.3:
            print(f"      ⚠️  λ penalty only {penalty_ratio:.1%} of reward - too small to change behavior!")
        print()
    
    def plot_results(self):
        """Plot optimization convergence and usage patterns."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        iterations = range(len(self.optimization_results['lambda_history']))
        
        # Plot 1: Lambda evolution
        axes[0, 0].plot(iterations, self.optimization_results['lambda_history'], 'b-o', linewidth=2)
        axes[0, 0].set_xlabel('Iteration')
        axes[0, 0].set_ylabel('λ')
        axes[0, 0].set_title('Lambda Evolution')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Usage vs Budget
        axes[0, 1].plot(iterations, self.optimization_results['usage_history'], 'g-o', 
                       linewidth=2, label='Total Usage')
        axes[0, 1].axhline(y=self.config.budget_total, color='r', linestyle='--', 
                          linewidth=2, label=f'Budget = {self.config.budget_total}')
        axes[0, 1].set_xlabel('Iteration')
        axes[0, 1].set_ylabel('Symbols/slot')
        axes[0, 1].set_title('Usage vs Budget')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Budget Gap
        axes[1, 0].plot(iterations, self.optimization_results['budget_gaps'], 'r-o', linewidth=2)
        axes[1, 0].axhline(y=0, color='k', linestyle='-', alpha=0.5)
        axes[1, 0].axhline(y=self.config.lambda_tolerance, color='g', linestyle='--', alpha=0.7)
        axes[1, 0].axhline(y=-self.config.lambda_tolerance, color='g', linestyle='--', alpha=0.7)
        axes[1, 0].set_xlabel('Iteration')
        axes[1, 0].set_ylabel('Budget Gap')
        axes[1, 0].set_title('Budget Constraint Violation')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 4: Per-camera usage
        for camera_id in self.config.cameras:
            cam_name = f'cam{camera_id+1}'
            axes[1, 1].plot(iterations, self.optimization_results['camera_usage'][cam_name], 
                           '-o', linewidth=2, label=cam_name)
        axes[1, 1].set_xlabel('Iteration')
        axes[1, 1].set_ylabel('Symbols/slot per camera')
        axes[1, 1].set_title('Per-Camera Usage')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.suptitle(f'Per-Arm MDP Optimization Results\n'
                    f'Final λ* = {self.optimization_results["final_lambda"]:.6f}, '
                    f'Converged: {self.optimization_results["converged"]}', fontsize=14)
        
        plt.tight_layout()
        
        # Save plot
        plot_path = self.run_dir / "optimization_results.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        logger.info(f"📊 Plot saved: {plot_path}")
        
        plt.show()
    
    def save_results(self):
        """Save optimization results to JSON."""
        results_path = self.run_dir / "optimization_results.json"
        
        # Convert numpy types for JSON serialization
        results_copy = {}
        for key, value in self.optimization_results.items():
            if isinstance(value, dict):
                results_copy[key] = {k: v for k, v in value.items()}
            else:
                results_copy[key] = value
        
        with open(results_path, 'w') as f:
            json.dump(results_copy, f, indent=2)
        
        logger.info(f"💾 Results saved: {results_path}")

def main():
    """Main function to run the per-arm MDP solver."""
    
    print("🎯 SINGLE PER-ARM MDP SOLVER FROM EQUATION 39")
    print("=" * 60)
    print("📋 Implementation Details:")
    print("   • Equation (39): sup E[∑_{t=0}^∞ γ^t (I_L_n - λη_{n,t})]")
    print("   • Constraint (17): ∑_{n=1}^N η_{n,t} ≤ κBτ, ∀t (per-slot)")
    print("   • Using both eta_4 and eta_8 datasets for multi-eta training")
    print("   • Cameras: cam1 and cam3 only (camera_ids 0, 2)")
    print("   • Beta values: 0.01 for both cameras (VIB parameters)")
    print("   • Expected behavior: λ=0 → both choose η=8")
    print("   • 🚀 FAST MODE: Uses logarithmic Q-table interpolation (no PPO training!)")
    print()
    
    # Configuration
    config = PerArmMDPConfig(
        cameras=[0, 2],  # cam1 and cam3 (camera_ids 0, 2)
        action_space=[0, 4, 8],  # As specified in paper
        budget_total=8.0,  # κBτ = 12 symbols per slot
        lambda_max_iters=20,
        lambda_tolerance=0.05,  # Budget tolerance (matches class default)
        eval_episodes=10,  # Evaluation episodes (matches class default)
        ppo_pretrain_iters=100,  # Thorough initial training
        use_fast_interpolation=False  # 🚀 Use Q-table interpolation (much faster!)
    )
    
    # Verify datasets exist
    for eta, path in config.data_paths.items():
        if not Path(path).exists():
            print(f"❌ Missing dataset: {path}")
            return
        else:
            print(f"✅ Found dataset for η={eta}: {path}")
    print()
    
    # Create solver
    solver = PerArmMDPSolver(config)
    
    # Run optimization
    if config.use_fast_interpolation:
        print("🚀 Using FAST Q-table interpolation mode")
        final_lambda, final_agents = solver.optimize_lambda_fast()
    else:
        print("🐌 Using standard PPO training mode")
        final_lambda, final_agents = solver.optimize_lambda()
    
    # Plot and save results
    solver.plot_results()
    solver.save_results()
    
    print(f"\n{'='*80}")
    print(f"🎉 PER-ARM MDP OPTIMIZATION COMPLETE")
    print(f"{'='*80}")
    print(f"Final λ*: {final_lambda:.6f}")
    print(f"Converged: {solver.optimization_results['converged']}")
    print(f"Final usage: {solver.optimization_results['usage_history'][-1]:.2f} symbols/slot")
    print(f"Budget: {config.budget_total} symbols/slot")
    print(f"Results saved to: {solver.run_dir}")

if __name__ == "__main__":
    main()