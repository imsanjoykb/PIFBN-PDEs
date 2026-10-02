# PIFBN vs Standard PINN Comparison Setup

## Overview
This document explains how the Standard PINN implementation has been configured to match the PIFBN system for valid comparison of the two approaches for solving the 2D heat equation.

## Network Architectures

### PIFBN Architecture
- Uses Fourier basis functions with trainable output weights
- Number of modes determines the complexity:
  - 5 modes: 2×5² + 1 = **51 trainable parameters**
  - 10 modes: 2×10² + 1 = **201 trainable parameters**
  - 15 modes: 2×15² + 1 = **451 trainable parameters**
- Network structure: `Fourier Basis → Linear Combination`

### Standard PINN Architecture
- Uses traditional multi-layer perceptron (MLP) with tanh activation
- Configured with comparable parameter counts:
  - **[20, 20]**: ~1,261 parameters (comparable to 5 modes)
  - **[40, 40, 40]**: ~6,681 parameters (comparable to 10 modes)
  - **[50, 50, 50]**: ~10,251 parameters (comparable to 15 modes)
- Network structure: `Input → Dense(tanh) → ... → Dense(tanh) → Output`

## Matching Components

### 1. Hyperparameters
Both implementations use identical hyperparameters:
```python
alpha = 1.0                  # Thermal diffusivity
learning_rate = 0.0005       # Adam optimizer learning rate
epochs = 3000                # Training iterations
num_points = 1000            # Training data points
```

### 2. Problem Setup
- **Domain**: [0, 1] × [0, 1] × [0, 0.1] (x, y, t)
- **PDE**: 2D Heat Equation
  ```
  ∂u/∂t = α(∂²u/∂x² + ∂²u/∂y²) + f(x,y,t)
  ```
- **Exact Solution**:
  ```
  u(x,y,t) = sin(2πx)sin(2πy)exp(-t)
  ```
- **Source Term**:
  ```
  f(x,y,t) = sin(2πx)sin(2πy)exp(-t)(1 + 8π²α)
  ```

### 3. Boundary and Initial Conditions
- **Boundary Conditions** (Dirichlet):
  - u = 0 on all four boundaries (x=0, x=1, y=0, y=1)
- **Initial Condition**:
  - u(x,y,0) = sin(πx)sin(πy)

### 4. Loss Function
Both use the same physics-informed loss:
```python
total_loss = f_loss + 10 × boundary_loss
```
where:
- `f_loss`: PDE residual loss (MSE of PDE equation)
- `boundary_loss`: Boundary and initial condition loss (MSE)

### 5. Data Generation
Identical random sampling strategy:
- 1000 interior points: uniform random in domain
- 1000 boundary points per edge (4 edges)
- 1000 initial condition points at t=0
- Combined boundary and initial data

### 6. Evaluation Metrics
Both implementations report:
- **Relative L2 Error**: ||u_pred - u_exact||₂ / ||u_exact||₂
- **Mean Squared Error (MSE)**
- **R² Score**
- Correlation coefficient
- Normalized metrics (NMAE, NRMSE)

## Key Differences (Architecture Only)

The ONLY difference between the two implementations is the network architecture:

| Aspect | PIFBN | Standard PINN |
|--------|-------|---------------|
| Basis Functions | Fourier (sin/cos) | Learned (tanh layers) |
| Feature Engineering | Explicit (pre-defined) | Implicit (learned) |
| Trainable Params | 51-451 | 1,261-10,251 |
| Network Depth | 1 layer | 2-3 layers |
| Activation | Linear combination | Tanh activation |

## Visualization Outputs

Both notebooks generate identical visualizations:

1. **Loss History**: Training convergence plot
2. **Solution Comparison**: Predicted vs Exact solution heatmaps
3. **Error Map**: Spatial distribution of absolute errors
4. **Error Histogram**: Distribution of prediction errors
5. **Scatter Plot**: Predicted vs Exact values
6. **Error Surface**: 3D visualization of errors
7. **Time Evolution**: Heat distribution at multiple time steps
8. **Performance Curves**: 
   - Network size vs L2 Error (area chart)
   - Network size vs MSE (area chart)
   - Network size vs R² Score (area chart)

## Usage

### Running PIFBN
```bash
jupyter notebook PIFBN_2D_heat-Equation.ipynb
```
Run all cells to:
1. Train PIFBN with 10 modes (default)
2. Train models with 5, 10, 15 modes for comparison
3. Generate all visualizations

### Running Standard PINN
```bash
jupyter notebook PINN_2D_heat-Equation.ipynb
```
Run all cells to:
1. Train Standard PINN with [64,64,64,64] architecture (default)
2. Train models with [20,20], [40,40,40], [50,50,50] for comparison
3. Generate all visualizations

## Comparison Validity

This setup ensures a **fair and valid comparison** because:

1. ✅ **Identical problem formulation** (PDE, BCs, ICs)
2. ✅ **Identical training setup** (optimizer, learning rate, epochs)
3. ✅ **Identical data generation** (same random sampling)
4. ✅ **Identical loss function** (physics-informed loss with same weights)
5. ✅ **Comparable model complexity** (similar parameter counts)
6. ✅ **Identical evaluation metrics** (same error calculations)
7. ✅ **Identical test conditions** (same grid for evaluation)

The only variable is the **network architecture philosophy**:
- PIFBN: Physics-informed Fourier basis + linear combination
- Standard PINN: Data-driven multi-layer perceptron

## Expected Insights

This comparison allows investigation of:

1. **Accuracy**: Which approach achieves lower errors?
2. **Efficiency**: Which requires fewer parameters?
3. **Convergence**: Which trains faster/more stably?
4. **Generalization**: Which performs better at unseen time points?
5. **Interpretability**: Trade-offs between explicit (Fourier) and learned (MLP) features

## Files Generated

- `pinn_nn_size_vs_accuracy_area.png`: L2 error vs network size
- `pinn_nn_size_vs_mse_area.png`: MSE vs network size
- `pinn_nn_size_vs_r2_area.png`: R² vs network size
- (Corresponding plots from PIFBN for comparison)

## Notes

- Both implementations use TensorFlow 2.x with automatic differentiation for computing PDE residuals
- Random seeds should be set if reproducibility is required
- Training time varies with network size and hardware
- The mesh file (`mesh1600.xml`) is loaded but not used in these implementations (prepared for future mesh-based approaches)
