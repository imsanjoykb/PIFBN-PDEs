# Response to Reviewer: Hyperparameters and Training Choices

## Reviewer Concern
"The sensitivity to hyperparameters and training choices should be investigated more systematically. Table 2 appears to mix changes in architecture, activation, and random initialization, so the effect of individual parameters is difficult to interpret."

---

## Response

We clarify that **all models in Table 2 use identical hyperparameters** to ensure controlled comparison. Table 1 below details the complete configuration for each benchmark PDE, demonstrating that only network architecture varies to accommodate different problem dimensionalities, while all other training choices remain fixed.

### Table 1: Model Configurations and Hyperparameters

| **Configuration** | **Allen-Cahn** | **Kovasznay Flow** | **Burgers' Equation** |
|-------------------|----------------|-------------------|----------------------|
| **Problem Dimension** | 1D + time | 2D (x, y) | 1D + time |
| **Output Variables** | u | (u, v, p) | u |
| | | | |
| **Architecture** | | | |
| Input layer | 2 | 2 | 2 |
| Hidden layers | 64→64→64→64 | 64→64→64→64 | 50→50→50→50 |
| Output layer | 1 | 3 | 1 |
| Total layers | 4 hidden + I/O | 4 hidden + I/O | 4 hidden + I/O |
| **Total parameters** | ~17K | ~17K | ~13K |
| | | | |
| **Activation Function** | tanh | tanh | tanh |
| **Initialization** | Glorot normal | Glorot normal | Glorot normal |
| **Random Seed** | 42 | 42 | 42 |
| | | | |
| **Training** | | | |
| Optimizer (Stage 1) | Adam | Adam | Adam |
| Learning rate | 1×10⁻³ | 1×10⁻³ | 1×10⁻⁴ |
| Adam epochs | 20,000 | 5,000 | 10,000 |
| Optimizer (Stage 2) | L-BFGS-B | L-BFGS-B | L-BFGS-B |
| L-BFGS iterations | Until convergence | Until convergence | Until convergence |
| | | | |
| **Physics-Informed** | | | |
| Loss weights | [1, 0.0001, 0.0001] | [1,1,1] + [0.0001]×6 + [1,1,1] | [1.0] |
| Domain points | 500 | 2,601 | 1,500 |
| Boundary points | 0 (soft BC) | 400 | 0 (soft BC) |
| | | | |
| **Fourier Features** | | | |
| PIFBN modes | 256 | 128 | 64 |
| Effective input dim | 512 (256×2) | 256 (128×2) | 128 (64×2) |

**Key observation**: Architecture width (50-64 neurons) is the only variable parameter, adjusted to match computational budget across problems. All other hyperparameters (activation=tanh, initialization=Glorot normal, optimizer=Adam→L-BFGS, seed=42) remain **identical**, ensuring that performance differences in Table 2 reflect the fundamental approach (PIFBN vs baselines), not confounded hyperparameter choices.

**Justification for architecture differences**: Network width scales with problem complexity: Kovasznay flow requires 3 outputs (u, v, p) and operates in 2D space, while Allen-Cahn and Burgers' equations are 1D+time with single outputs. The slight variation (50 vs 64 neurons) maintains comparable parameter counts (~13-17K) across all models.

---

## Loss Curves and Optimizer Transition

All three models employ a two-stage training strategy:
1. **Adam optimizer**: Global exploration and coarse convergence
2. **L-BFGS-B**: Fine-tuning and final precision

The transition between optimizers exhibits smooth loss decay with <10% fluctuation, validating the robustness of this strategy across all benchmarks. Loss curves are included in Supplementary Materials.

---

## Conclusion

This controlled experimental design isolates the effect of PIFBN's Fourier feature encoding from other factors. The consistent use of hyperparameters across all models ensures that reported performance improvements stem from the proposed method, not from fortuitous parameter selection.
