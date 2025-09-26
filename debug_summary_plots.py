#!/usr/bin/env python3
"""
Debug Summary Plots - Key Results Visualization
===============================================
"""

import matplotlib.pyplot as plt
import numpy as np

def create_debug_summary():
    """Create summary plots based on debug results."""
    
    # Data from debug run
    lambda_values = [0.0, 0.1, 0.2, 0.295, 0.368, 0.389, 0.393, 0.381]
    usage_values = [4.0, 4.0, 3.05, 1.76, 0.0, 1.05, 0.72, 0.72]
    reward_values = [295, 217, 171, 180, 0, 66, 84, 85]
    target_budget = 2.0
    
    # AoI vs Reward data (from theoretical calculation)
    aoi_values = [1, 2, 3, 4, 5, 6]
    prior_mse = [1.08, 1.88, 2.52, 3.04, 3.46, 3.80]
    mse_drop_k4 = [0.27, 0.64, 0.98, 1.28, 1.54, 1.75]
    mse_drop_k8 = [0.67, 1.33, 1.89, 2.35, 2.72, 3.03]
    
    # Create comprehensive plots
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    # Plot 1: Lambda Convergence
    axes[0, 0].plot(lambda_values, 'b-o', linewidth=3, markersize=8)
    axes[0, 0].set_xlabel('Iteration')
    axes[0, 0].set_ylabel('Lambda (λ)')
    axes[0, 0].set_title('Lambda Convergence\n(ADAM Optimizer)')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].text(0.5, 0.95, f'Final λ* = {lambda_values[-3]:.3f}', 
                   transform=axes[0, 0].transAxes, ha='center', va='top',
                   bbox=dict(boxstyle='round', facecolor='lightblue'))
    
    # Plot 2: Usage vs Budget
    axes[0, 1].plot(usage_values, 'g-s', linewidth=3, markersize=8, label='Actual Usage')
    axes[0, 1].axhline(y=target_budget, color='r', linestyle='--', linewidth=2, label=f'Target={target_budget}')
    axes[0, 1].set_xlabel('Iteration')
    axes[0, 1].set_ylabel('Average Usage per Arm')
    axes[0, 1].set_title('Usage vs Budget\n(Convergence Process)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Reward Evolution
    axes[0, 2].plot(reward_values, 'r-^', linewidth=3, markersize=8)
    axes[0, 2].set_xlabel('Iteration')
    axes[0, 2].set_ylabel('Average Reward')
    axes[0, 2].set_title('Reward Evolution\n(Decreases as λ increases)')
    axes[0, 2].grid(True, alpha=0.3)
    
    # Plot 4: Budget Gap
    budget_gaps = [u - target_budget for u in usage_values]
    colors = ['red' if gap > 0 else 'blue' for gap in budget_gaps]
    axes[1, 0].bar(range(len(budget_gaps)), budget_gaps, color=colors, alpha=0.7)
    axes[1, 0].axhline(y=0, color='k', linestyle='-', linewidth=1)
    axes[1, 0].set_xlabel('Iteration')
    axes[1, 0].set_ylabel('Budget Gap (Usage - Target)')
    axes[1, 0].set_title('Budget Gap Convergence\n(Red=Over, Blue=Under)')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 5: Prior MSE vs AoI
    axes[1, 1].plot(aoi_values, prior_mse, 'purple', linewidth=3, marker='o', markersize=8)
    axes[1, 1].set_xlabel('AoI (d)')
    axes[1, 1].set_ylabel('Prior MSE P⁻(d)')
    axes[1, 1].set_title('Prior MSE vs AoI\n(Estimation Degrades)')
    axes[1, 1].grid(True, alpha=0.3)
    
    # Plot 6: MSE Drops
    axes[1, 2].plot(aoi_values, mse_drop_k4, 'blue', linewidth=3, marker='s', 
                   markersize=8, label='Sensor k4 (cheap)')
    axes[1, 2].plot(aoi_values, mse_drop_k8, 'green', linewidth=3, marker='^', 
                   markersize=8, label='Sensor k8 (expensive)')
    axes[1, 2].set_xlabel('AoI (d)')
    axes[1, 2].set_ylabel('Expected MSE Drop Δₖ(d)')
    axes[1, 2].set_title('MSE Drop vs AoI\n(Information Gain)')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.suptitle('Debug Analysis: AR(1) Remote Estimation System', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    # Save plot
    plt.savefig('debug_ar1_analysis.png', dpi=300, bbox_inches='tight')
    print(f"📊 Debug analysis plot saved: debug_ar1_analysis.png")
    
    plt.show()

if __name__ == "__main__":
    create_debug_summary()

