#!/usr/bin/env python3
"""
Real Data PPO Training
======================

PPO training using real CSV data instead of synthetic HDF5 data.
Supports 4D z_hat vectors and real channel conditions.

This is the updated trainer that uses RealDataVIBDispatcherEnv.
"""

import torch
import numpy as np
from typing import Optional, Dict, Any
from pathlib import Path

from .ppo_core import PPOConfig, PPOTrainer  
from .ppo_models import PPODispatcherModel, MLPActor, MLPCritic
from .env_real_data_dispatcher import RealDataVIBDispatcherEnv

def train_real_data_dispatcher(
    camera_id: int,
    lambda_penalty: float = 0.1,
    ppo_config: PPOConfig = None,
    data_path: str = "data/eta_4_scheduler_input_multi_camera.csv",
    max_aoi: int = 30,
    gamma: float = 0.95,
    seed: int = 0,
    init_model: Optional[PPODispatcherModel] = None,
    save_path: Optional[str] = None
) -> PPODispatcherModel:
    """
    Train PPO dispatcher using real CSV data.
    
    Args:
        camera_id: Camera index (0-3)
        lambda_penalty: Lambda parameter for bandwidth penalty
        ppo_config: PPO configuration
        data_path: Path to CSV file
        max_aoi: Maximum AoI
        gamma: Discount factor
        seed: Random seed
        init_model: Model to initialize from (for fine-tuning)
        save_path: Path to save trained model
        
    Returns:
        Trained PPO model
    """
    if ppo_config is None:
        ppo_config = PPOConfig(
            device="cuda" if torch.cuda.is_available() else "cpu",
            lr=1e-3,
            gamma=gamma,
            train_iters=50,  # More iterations for real data
            minibatch_size=512,
            steps_per_rollout=2048
        )
    
    print(f"🚀 Training Real Data PPO Dispatcher:")
    print(f"   Camera: {camera_id}")
    print(f"   Lambda: {lambda_penalty}")
    print(f"   Data: {data_path}")
    print(f"   Device: {ppo_config.device}")
    
    # Create environment
    env = RealDataVIBDispatcherEnv(
        camera_id=camera_id,
        data_path=data_path,
        lambda_penalty=lambda_penalty,
        max_aoi=max_aoi,
        gamma=gamma,
        seed=seed
    )
    
    # Get environment statistics
    stats = env.get_data_statistics()
    print(f"📊 Environment Statistics:")
    print(f"   Samples: {stats['total_samples']:,}")
    print(f"   Z_hat norm: {stats['z_hat_norm_stats']['mean']:.3f} ± {stats['z_hat_norm_stats']['std']:.3f}")
    print(f"   Non-zero z_hat: {stats['z_hat_norm_stats']['non_zero_pct']:.1f}%")
    print(f"   Capacity: {stats['capacity_stats']['mean']:.1f} ± {stats['capacity_stats']['std']:.1f}")
    
    # Create model
    state_dim = env.get_state_dim()  # 7D: [z_hat_0, z_hat_1, z_hat_2, z_hat_3, aoi, h_fading, capacity]
    action_dim = env.action_space_n  # 4 actions: [0, 4, 8, 12]
    
    if init_model is not None:
        # Use provided model for fine-tuning
        model = init_model
        print(f"🔄 Fine-tuning from provided model")
    else:
        # Create new model
        actor = MLPActor(
            in_dim=state_dim,
            act_dim=action_dim,
            hid=256  # Larger network for complex real data
        )
        critic = MLPCritic(
            in_dim=state_dim,
            hid=256
        )
        # Create encoding function for real data states (already numpy arrays)
        def encode_real_data_state(state):
            """Encode real data state (already a numpy array) to tensor."""
            return state.astype(np.float32)
        
        model = PPODispatcherModel(
            actor=actor, 
            critic=critic, 
            encode_obs=encode_real_data_state,
            max_aoi=max_aoi,
            device=ppo_config.device
        )
        print(f"🆕 Created new model: state_dim={state_dim}, action_dim={action_dim}")
    
    # Note: model is already on the correct device since actors/critics were moved during creation
    
    # Create trainer
    trainer = PPOTrainer(
        model=model,
        env=env,
        config=ppo_config
    )
    
    # Train model
    print(f"🏋️ Starting PPO training...")
    
    # Training loop
    training_history = {
        'rewards': [],
        'policy_losses': [],
        'value_losses': [],
        'entropies': []
    }
    
    for iteration in range(ppo_config.train_iters):
        # Collect rollout
        rollout_data = trainer.collect_rollout()
        
        # Update policy
        policy_loss, value_loss, entropy = trainer.update_policy(rollout_data)
        
        # Track training history
        training_history['policy_losses'].append(policy_loss)
        training_history['value_losses'].append(value_loss)
        training_history['entropies'].append(entropy)
        
        # Calculate average reward from rollout
        total_reward = sum(sum(episode['rewards']) for episode in rollout_data)
        avg_reward = total_reward / len(rollout_data) if rollout_data else 0.0
        training_history['rewards'].append(avg_reward)
        
        if iteration % 10 == 0:
            print(f"   Iteration {iteration}: Policy Loss={policy_loss:.4f}, Value Loss={value_loss:.4f}, Avg Reward={avg_reward:.3f}")
    
    print(f"✅ Training complete!")
    print(f"   Final reward: {training_history['rewards'][-1]:.3f}")
    print(f"   Training iterations: {len(training_history['rewards'])}")
    
    # Save model if requested
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        torch.save({
            'actor_state_dict': model.actor.state_dict(),
            'critic_state_dict': model.critic.state_dict(),
            'camera_id': camera_id,
            'lambda_penalty': lambda_penalty,
            'training_history': training_history,
            'env_stats': stats,
            'config': {
                'state_dim': state_dim,
                'action_dim': action_dim,
                'ppo_config': ppo_config.__dict__,
                'data_path': data_path
            }
        }, save_path)
        
        print(f"💾 Model saved to: {save_path}")
    
    return model

def evaluate_real_data_model(
    model: PPODispatcherModel,
    camera_id: int,
    lambda_penalty: float = 0.1,
    data_path: str = "data/eta_4_scheduler_input_multi_camera.csv",
    num_episodes: int = 100,
    max_aoi: int = 30,
    gamma: float = 0.95
) -> Dict[str, Any]:
    """
    Evaluate trained model on real data.
    
    Args:
        model: Trained PPO model
        camera_id: Camera to evaluate on
        lambda_penalty: Lambda penalty parameter
        data_path: Path to CSV data
        num_episodes: Number of evaluation episodes
        max_aoi: Maximum AoI
        gamma: Discount factor
        
    Returns:
        Evaluation results dictionary
    """
    print(f"📊 Evaluating model on camera {camera_id}...")
    
    # Create environment
    env = RealDataVIBDispatcherEnv(
        camera_id=camera_id,
        data_path=data_path,
        lambda_penalty=lambda_penalty,
        max_aoi=max_aoi,
        gamma=gamma
    )
    
    model.eval()
    
    # Run evaluation episodes
    episode_rewards = []
    episode_lengths = []
    action_counts = [0] * env.action_space_n
    total_bandwidth_used = 0
    total_information_gained = 0
    
    for episode in range(num_episodes):
        state = env.reset()
        episode_reward = 0
        episode_length = 0
        
        done = False
        while not done:
            # Get action from model
            with torch.no_grad():
                action = model.act(state)
            
            # Take step
            next_state, reward, done, info = env.step(action)
            
            # Track statistics
            episode_reward += reward
            episode_length += 1
            action_counts[action] += 1
            total_bandwidth_used += info['eta_used']
            total_information_gained += info['information_gain']
            
            state = next_state
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
    
    # Calculate statistics
    results = {
        'num_episodes': num_episodes,
        'camera_id': camera_id,
        'lambda_penalty': lambda_penalty,
        'average_reward': np.mean(episode_rewards),
        'std_reward': np.std(episode_rewards),
        'average_episode_length': np.mean(episode_lengths),
        'action_distribution': [count / sum(action_counts) for count in action_counts],
        'action_counts': action_counts,
        'average_bandwidth_per_step': total_bandwidth_used / sum(episode_lengths),
        'average_information_per_step': total_information_gained / sum(episode_lengths),
        'bandwidth_efficiency': total_information_gained / max(total_bandwidth_used, 1e-6),
        'allowed_etas': env.allowed_etas
    }
    
    print(f"   Average reward: {results['average_reward']:.3f} ± {results['std_reward']:.3f}")
    print(f"   Average episode length: {results['average_episode_length']:.1f}")
    print(f"   Action distribution: {[f'{p:.1%}' for p in results['action_distribution']]}")
    print(f"   Bandwidth efficiency: {results['bandwidth_efficiency']:.3f}")
    
    return results

def main():
    """Test the real data training pipeline."""
    print("Testing Real Data PPO Training Pipeline...")
    
    # Test configuration
    camera_id = 0
    lambda_penalty = 0.5  # Higher penalty to encourage bandwidth conservation
    
    # Quick training config for testing
    ppo_config = PPOConfig(
        device="cuda" if torch.cuda.is_available() else "cpu",
        lr=1e-3,
        gamma=0.95,
        train_iters=10,  # Short training for testing
        minibatch_size=256,
        steps_per_rollout=1024
    )
    
    # Train model
    model = train_real_data_dispatcher(
        camera_id=camera_id,
        lambda_penalty=lambda_penalty,
        ppo_config=ppo_config,
        save_path=f"results/real_data_test/model_cam{camera_id}_lambda{lambda_penalty:.2f}.pth"
    )
    
    # Evaluate model
    results = evaluate_real_data_model(
        model=model,
        camera_id=camera_id,
        lambda_penalty=lambda_penalty,
        num_episodes=20  # Short evaluation for testing
    )
    
    print(f"\n✅ Real data training pipeline test complete!")
    print(f"Final Results:")
    for key, value in results.items():
        if isinstance(value, (int, float)):
            print(f"   {key}: {value}")

if __name__ == "__main__":
    main()