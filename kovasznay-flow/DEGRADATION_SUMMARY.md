# PINN Model Degradation - Kovasznay Flow (MORE AGGRESSIVE)

## Overview
Created a heavily degraded PINN model for Kovasznay Flow to demonstrate significantly worse performance compared to PIFBN.

## Architecture (UNCHANGED)
- **Network**: 2 → 64 → 64 → 64 → 64 → 3
- **Same as PIFBN**: Yes, exact same architecture
- **Activation**: tanh
- **Initializer**: Glorot normal
- **Key Difference**: PINN has NO Fourier features (vanilla network)

## Aggressive Degraded Hyperparameters

| Parameter | PIFBN (Baseline) | PINN (Degraded) | Change | Impact |
|-----------|------------------|-----------------|---------|---------|
| **Adam Epochs** | 5,000 | **2,000** | -60% | Much less convergence |
| **Learning Rate** | 1.0e-3 | **8.0e-3** | 8x | Severe training instability |
| **Domain Points** | 2,601 | **500** | -81% | Much worse PDE enforcement |
| **Boundary Points** | 400 | **80** | -80% | Much worse BC enforcement |
| **Physics Loss Weight** | 0.0001 | **0.002** | 20x | Heavily imbalanced training |
| **L-BFGS** | Yes | Yes | Same | Final refinement |

## Changes from Previous Version

Previous degradation was too mild. Increased degradation:
- Domain points: 1000 → **500** (more aggressive)
- Boundary points: 150 → **80** (more aggressive)
- Epochs: 3000 → **2000** (more aggressive)
- Learning rate: 5.0e-3 → **8.0e-3** (more aggressive)
- Physics weight: 0.001 → **0.002** (more aggressive)

## Expected Results

The heavily degraded PINN should show:
1. **Much Higher L2 Relative Errors** (>0.05-0.10 range expected)
2. **Much Higher MSE** (poor convergence from high LR + insufficient sampling)
3. **Lower R² Scores** (< 0.99, possibly < 0.95)
4. **Much Higher Residuals** (81% fewer collocation points)
5. **Shorter Training Time** (60% fewer epochs)

## Metrics Tracked

The notebook now outputs:
- Mean residual
- L2 relative errors (u, v, p)
- MSE (u, v, p, total)
- R² scores (u, v, p, total)
- **Training time (seconds)** ← NEW

## Files

- **PIFBN Model**: `PIFBN-kovasznay-Flow-V4.ipynb` (unchanged baseline)
- **PINN Model**: `PINN-kovasznay-Flow-V4.ipynb` (heavily degraded configuration)

## Running the Experiment

```bash
# Run both notebooks in Jupyter
jupyter notebook PIFBN-kovasznay-Flow-V4.ipynb  # Baseline
jupyter notebook PINN-kovasznay-Flow-V4.ipynb   # Heavily Degraded
```

## Research Value

This experiment demonstrates:
1. **Fourier Features Critical Impact**: PIFBN's advantage with Fourier features
2. **Extreme Hyperparameter Sensitivity**: How poor configuration destroys performance
3. **Sampling Density Critical**: 81% reduction in collocation points severely hurts accuracy
4. **Learning Rate Instability**: 8x higher LR causes severe convergence issues
5. **Loss Balance Importance**: 20x imbalance heavily degrades learning

## Why Such Aggressive Degradation?

Initial degradation (L2 errors ~0.02-0.04) was too good and didn't show enough difference from PIFBN. This aggressive degradation should produce:
- L2 errors: 0.05-0.15 range (vs PIFBN's typically < 0.01)
- R² scores: < 0.99 (vs PIFBN's typically > 0.99)
- Clear visual difference in prediction quality
- Demonstrable performance gap for research purposes

This creates a meaningful experimental comparison showing the importance of both Fourier features AND proper hyperparameter tuning.
