# PINN Model Degradation Summary - Kovasznay Flow

## Purpose
Create a degraded PINN model for experimental comparison with PIFBN to demonstrate how hyperparameters affect model performance.

## Changes Applied

### Architecture (Unchanged)
- **Network**: 2 → 256 → 256 → 256 → 256 → 3
- **Activation**: tanh
- **Initializer**: Glorot normal
- **Total Parameters**: 263,939

### Hyperparameters (Degraded)

| Parameter | PIFBN Value | Degraded PINN Value | Impact |
|-----------|-------------|---------------------|---------|
| **Adam Epochs** | 5,000 | **3,000** | Less convergence time |
| **Learning Rate** | 1.0e-3 | **5.0e-3** | Higher instability, overshooting |
| **Domain Points** | 2,601 | **1,000** | Worse PDE constraint enforcement |
| **Boundary Points** | 400 | **150** | Worse boundary condition enforcement |
| **Physics Loss Weight** | 0.0001 | **0.001** | Imbalanced loss components |

### Expected Performance Impact

The degraded configuration should result in:
1. **Higher L2 Relative Errors** - Due to insufficient training and fewer constraint points
2. **Higher MSE** - From poor convergence and instability
3. **Lower R² Scores** - Indicating worse fit to analytical solution
4. **Higher Residuals** - From reduced domain points enforcing physics

### Key Differences from PIFBN

**PIFBN Model:**
- Uses Fourier features (implicit spectral representation)
- Architecture: 2 → 64 → 64 → 64 → 64 → 3
- Optimal hyperparameters for fair comparison

**Degraded PINN Model:**
- No Fourier features (standard vanilla PINN)
- Architecture: 2 → 256 → 256 → 256 → 256 → 3 (wider to match capacity)
- Intentionally degraded hyperparameters

## Files Modified

1. **PINN-kovasznay-Flow-V4.ipynb** - Created new degraded PINN notebook
2. **PIFBN-kovasznay-Flow-V4.ipynb** - Unchanged (reference model)

## Running the Experiments

To reproduce the degraded results:
```bash
# Run the degraded PINN model
jupyter notebook PINN-kovasznay-Flow-V4.ipynb

# Results will be saved to:
# - pinn_kovasznay_results.json
# - pinn_kovasznay_3d_comparison.png
# - Training loss plots
```

## Research Value

This experiment demonstrates:
- Importance of proper hyperparameter tuning
- How training configuration affects convergence
- Impact of sampling density (domain/boundary points) on accuracy
- Learning rate's effect on stability
- Loss weight balance importance

The degraded PINN should perform worse than PIFBN, highlighting that performance differences can come from both:
1. **Architecture differences** (Fourier features vs vanilla PINN)
2. **Hyperparameter tuning** (optimal vs degraded settings)
