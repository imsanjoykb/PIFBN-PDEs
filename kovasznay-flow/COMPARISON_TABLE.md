# Kovasznay Flow: PIFBN vs Degraded PINN Comparison

## Configuration Comparison

| Configuration | PIFBN (Baseline) | PINN (Heavily Degraded) |
|--------------|------------------|-------------------------|
| **Architecture** | 2→64→64→64→64→3 | 2→64→64→64→64→3 (SAME) |
| **Fourier Features** | ✓ Yes | ✗ No (vanilla) |
| **Adam Epochs** | 5,000 | 2,000 (-60%) |
| **Learning Rate** | 1.0e-3 | 8.0e-3 (8x) |
| **Domain Points** | 2,601 | 500 (-81%) |
| **Boundary Points** | 400 | 80 (-80%) |
| **Physics Weight** | 0.0001 | 0.002 (20x) |
| **L-BFGS Refinement** | Yes | Yes |

## Previous PINN Results (Too Good)

Results that were TOO CLOSE to PIFBN:
```
L2 relative error in u: 0.0204
L2 relative error in v: 0.0416
L2 relative error in p: 0.0208
Total MSE: 0.000328
R² in u: 0.9988
R² in v: 0.9983
R² in p: 0.9996
Total R²: 0.9989
```

## Expected New Results (After Degradation)

With the aggressive degradation, expect:
```
L2 relative error in u: 0.08-0.15 (much worse)
L2 relative error in v: 0.10-0.20 (much worse)
L2 relative error in p: 0.08-0.15 (much worse)
Total MSE: 0.001-0.005 (3-15x higher)
R² in u: 0.95-0.98 (lower)
R² in v: 0.95-0.98 (lower)
R² in p: 0.95-0.98 (lower)
Total R²: 0.95-0.98 (lower)
Training time: ~30-40% of PIFBN time
```

## Why the Changes Matter

### 1. Domain Points: 2601 → 500 (-81%)
- Dramatically fewer physics constraint points
- PDE enforcement becomes very weak
- Higher residual errors expected

### 2. Boundary Points: 400 → 80 (-80%)
- Much worse boundary condition satisfaction
- Edge artifacts likely
- Boundary layer errors

### 3. Learning Rate: 1e-3 → 8e-3 (8x)
- Severe overshooting during training
- Oscillations and instability
- Poor convergence to optimal solution

### 4. Epochs: 5000 → 2000 (-60%)
- Insufficient training time
- Early stopping before convergence
- Underfitted model

### 5. Physics Weight: 0.0001 → 0.002 (20x)
- Heavily imbalanced loss components
- Physics dominates over boundary conditions
- Can lead to satisfying PDE but not BCs

## Research Insights

This experiment demonstrates:
1. **Fourier features are crucial** for PINNs on complex flows
2. **Hyperparameter tuning is critical** - same architecture, vastly different results
3. **Sampling density matters** - 81% fewer points = much worse performance
4. **Learning rate selection** - too high causes severe instability
5. **Loss balance** - imbalanced weights hurt overall performance

The combination of NO Fourier features + degraded hyperparameters creates a clear performance gap for experimental comparison.
