#!/usr/bin/env python3
"""Test the ASCII training chart functionality."""

import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

from src.utils.training_chart import generate_ascii_training_chart

def test_training_chart():
    """Test the training chart with mock data."""
    
    print("Testing ASCII Training Chart Generation")
    print("=" * 50)
    
    # Test 1: Typical converging loss
    print("\n1. TYPICAL CONVERGING LOSS:")
    epochs = 1000
    # Start high, decay exponentially
    loss_history = [0.8 * np.exp(-i/200) + 0.1 for i in range(epochs)]
    # Add some noise
    loss_history = [loss + np.random.normal(0, 0.01) for loss in loss_history]
    
    chart = generate_ascii_training_chart(loss_history, "CONVERGING LOSS EXAMPLE")
    print(chart)
    
    # Test 2: Zero learning rate (flat)
    print("\n\n2. ZERO LEARNING RATE (FLAT):")
    flat_loss = [0.693] * 500  # ln(2) ≈ 0.693, typical for random binary classifier
    
    chart = generate_ascii_training_chart(flat_loss, "FLAT LOSS (ZERO LEARNING RATE)")
    print(chart)
    
    # Test 3: Oscillating/unstable
    print("\n\n3. OSCILLATING/UNSTABLE TRAINING:")
    oscillating_loss = []
    for i in range(200):
        base_loss = 0.5 + 0.1 * np.sin(i / 10)  # Oscillation
        noise = np.random.normal(0, 0.05)
        oscillating_loss.append(base_loss + noise)
    
    chart = generate_ascii_training_chart(oscillating_loss, "OSCILLATING LOSS (HIGH LR)")
    print(chart)
    
    # Test 4: Good training with improvement
    print("\n\n4. GOOD TRAINING WITH STEADY IMPROVEMENT:")
    good_loss = []
    for i in range(500):
        # Exponential decay with floor
        loss = max(0.1, 0.7 * np.exp(-i/100))
        # Add small amount of noise
        loss += np.random.normal(0, 0.005)
        good_loss.append(loss)
    
    chart = generate_ascii_training_chart(good_loss, "GOOD TRAINING CONVERGENCE")
    print(chart)
    
    # Test 5: Empty/no history
    print("\n\n5. NO TRAINING HISTORY:")
    chart = generate_ascii_training_chart([], "NO TRAINING HISTORY")
    print(chart)

if __name__ == "__main__":
    test_training_chart()