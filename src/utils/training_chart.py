"""Utility functions for generating ASCII training charts."""

import numpy as np


def generate_ascii_training_chart(loss_history, title="TRAINING LOSS CONVERGENCE"):
    """
    Generate ASCII training chart showing loss by deciles plus final value.
    
    Parameters:
    -----------
    loss_history : list or array-like
        Loss values from training epochs
    title : str
        Chart title
        
    Returns:
    --------
    chart : str
        ASCII representation of the training chart
    """
    if not loss_history or len(loss_history) == 0:
        return f"\n📈 {title}\n" + "=" * 60 + "\n❌ No training history available\n"
    
    loss_history = np.array(loss_history)
    total_epochs = len(loss_history)
    
    # Calculate decile indices
    decile_indices = []
    for i in range(1, 11):  # 10 deciles (10%, 20%, ..., 100%)
        idx = int(i * total_epochs / 10) - 1
        idx = max(0, min(idx, total_epochs - 1))
        decile_indices.append(idx)
    
    # Add final epoch if not already included
    if decile_indices[-1] != total_epochs - 1:
        decile_indices.append(total_epochs - 1)
    
    # Get loss values at deciles
    decile_losses = [loss_history[idx] for idx in decile_indices]
    decile_epochs = [idx + 1 for idx in decile_indices]  # 1-indexed epochs
    
    lines = []
    # lines.append(f"\n📈 {title}")
    # lines.append("=" * 70)
    lines.append("Epoch   | Loss     | Change   | Progress | Chart")
    lines.append("--------|----------|----------|----------|" + "-" * 25)
    
    # Calculate chart parameters
    min_loss = min(decile_losses)
    max_loss = max(decile_losses)
    loss_range = max_loss - min_loss if max_loss > min_loss else 1
    chart_width = 20
    
    # Track previous loss for change calculation
    prev_loss = None
    
    for i, (epoch, loss) in enumerate(zip(decile_epochs, decile_losses)):
        # Calculate change from previous
        if prev_loss is not None:
            change = loss - prev_loss
            change_str = f"{change:+7.4f}"
            if change < -0.01:
                change_str = f"🟢{change:+6.4f}"  # Good - loss decreasing
            elif change > 0.01:
                change_str = f"🔴{change:+6.4f}"  # Bad - loss increasing  
            else:
                change_str = f"🟡{change:+6.4f}"  # Stable
        else:
            change_str = "   --   "
        
        # Progress percentage
        if i < len(decile_epochs) - 1:
            progress = f"{(i + 1) * 10:3d}%"
        else:
            progress = "Final"
        
        # Create bar chart (inverted - lower loss = longer bar)
        if loss_range > 0:
            normalized_loss = (max_loss - loss) / loss_range
            bar_length = int(normalized_loss * chart_width)
        else:
            bar_length = chart_width // 2
        
        bar_length = max(0, min(bar_length, chart_width))
        bar = "█" * bar_length
        
        # Color code the loss value
        if loss < 0.5:
            loss_str = f"🟢 {loss:.6f}"
        elif loss < 0.6:
            loss_str = f"🟡 {loss:.6f}"
        else:
            loss_str = f"🔴 {loss:.6f}"
        
        lines.append(f"{epoch:7,} | {loss_str} | {change_str} | {progress:8s} | {bar}")
        prev_loss = loss
    
    # Summary statistics and analysis (combined)
    initial_loss = decile_losses[0]
    final_loss = decile_losses[-1]
    total_reduction = initial_loss - final_loss
    percent_reduction = (total_reduction / initial_loss * 100) if initial_loss > 0 else 0

    lines.append("--------|----------|----------|----------|" + "-" * 25)
    lines.append(f"Summary & Analysis:")
    lines.append(f"  Total Epochs:     {total_epochs:,}")
    lines.append(f"  Initial Loss:     {initial_loss:.6f}")
    lines.append(f"  Final Loss:       {final_loss:.6f}")
    lines.append(f"  Total Reduction:  {total_reduction:.6f} ({percent_reduction:+.1f}%)")

    # Convergence status
    if len(decile_losses) >= 3:
        last_third = decile_losses[-3:]
        if max(last_third) - min(last_third) < 0.001:
            lines.append(f"  Status:           ✅ Converged (stable in final 30%)")
        elif final_loss < initial_loss * 0.9:
            lines.append(f"  Status:           🟡 Still improving")
        elif percent_reduction < 1.0:
            lines.append(f"  Status:           ✅ Converged (loss plateau — model has learned available signal)")
        else:
            lines.append(f"  Status:           ⚠️  Slow convergence — consider adjusting learning rate or iterations")

    return "\n".join(lines)


def generate_dual_training_chart(train_history, val_history=None, title="TRAINING & VALIDATION LOSS"):
    """
    Generate ASCII chart showing both training and validation loss.
    
    Parameters:
    -----------
    train_history : list or array-like
        Training loss values from epochs
    val_history : list or array-like, optional
        Validation loss values from epochs
    title : str
        Chart title
        
    Returns:
    --------
    chart : str
        ASCII representation of the dual training chart
    """
    if not train_history or len(train_history) == 0:
        return f"\n📈 {title}\n" + "=" * 60 + "\n❌ No training history available\n"
    
    train_history = np.array(train_history)
    total_epochs = len(train_history)
    
    # Handle validation history
    has_val = val_history is not None and len(val_history) > 0
    if has_val:
        val_history = np.array(val_history)
        # Ensure same length or truncate
        min_len = min(len(train_history), len(val_history))
        train_history = train_history[:min_len]
        val_history = val_history[:min_len]
        total_epochs = min_len
    
    # Calculate decile indices
    decile_indices = []
    for i in range(1, 11):  # 10 deciles
        idx = int(i * total_epochs / 10) - 1
        idx = max(0, min(idx, total_epochs - 1))
        decile_indices.append(idx)
    
    # Add final epoch if not already included
    if decile_indices[-1] != total_epochs - 1:
        decile_indices.append(total_epochs - 1)
    
    lines = []
    lines.append(f"\n📈 {title}")
    lines.append("=" * 80)
    
    if has_val:
        lines.append("Epoch   | Train Loss | Val Loss | Gap      | Progress | Chart")
        lines.append("--------|------------|----------|----------|----------|" + "-" * 20)
    else:
        return generate_ascii_training_chart(train_history, title)
    
    # Calculate chart parameters
    all_losses = np.concatenate([train_history[decile_indices], val_history[decile_indices]])
    min_loss = min(all_losses)
    max_loss = max(all_losses)
    loss_range = max_loss - min_loss if max_loss > min_loss else 1
    chart_width = 15
    
    for i, idx in enumerate(decile_indices):
        epoch = idx + 1
        train_loss = train_history[idx]
        val_loss = val_history[idx] if has_val else None
        
        # Progress percentage
        if i < len(decile_indices) - 1:
            progress = f"{(i + 1) * 10:3d}%"
        else:
            progress = "Final"
        
        # Gap calculation
        if has_val:
            gap = val_loss - train_loss
            gap_str = f"{gap:+8.4f}"
            if gap < 0.01:
                gap_str = f"🟢{gap:+7.4f}"  # Good generalization
            elif gap < 0.05:
                gap_str = f"🟡{gap:+7.4f}"  # OK generalization
            else:
                gap_str = f"🔴{gap:+7.4f}"  # Possible overfitting
        else:
            gap_str = "   --   "
        
        # Create dual bar chart
        if loss_range > 0:
            train_normalized = (max_loss - train_loss) / loss_range
            train_bar_length = int(train_normalized * chart_width)
            if has_val:
                val_normalized = (max_loss - val_loss) / loss_range  
                val_bar_length = int(val_normalized * chart_width)
            else:
                val_bar_length = 0
        else:
            train_bar_length = val_bar_length = chart_width // 2
            
        train_bar_length = max(0, min(train_bar_length, chart_width))
        val_bar_length = max(0, min(val_bar_length, chart_width))
        
        train_bar = "█" * train_bar_length
        val_bar = "▓" * val_bar_length if has_val else ""
        
        chart = f"T:{train_bar:<{chart_width}} V:{val_bar}" if has_val else train_bar
        
        # Format loss values
        train_str = f"{train_loss:.6f}"
        val_str = f"{val_loss:.6f}" if has_val else "   --   "
        
        lines.append(f"{epoch:7,} | {train_str} | {val_str} | {gap_str} | {progress:8s} | {chart}")
    
    lines.append("--------|------------|----------|----------|----------|" + "-" * 20)
    lines.append("Legend: T=Training (█), V=Validation (▓)")
    
    return "\n".join(lines)