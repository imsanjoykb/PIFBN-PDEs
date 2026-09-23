"""
Allen-Cahn: PIFBN (deterministic Fourier basis) vs. standard PINN baseline

Fixed version addressing the shape mismatch issue in DeterministicFourierFNN.
"""

import os
os.environ["DDE_BACKEND"] = "tensorflow.compat.v1"

import numpy as np
import deepxde as dde
from deepxde.backend import tf
from sklearn.metrics import mean_squared_error, r2_score
import time
import json
from scipy.io import loadmat

SEED = 0
np.random.seed(SEED)
if hasattr(tf, "random") and hasattr(tf.random, "set_seed"):
    tf.random.set_seed(SEED)

HIDDEN_LAYERS = [64, 64, 64, 64]
ADAM_EPOCHS = 20000
FOURIER_MODES = 64  # M in the paper


def gen_testdata():
    data = loadmat("usol_D_0.001_k_5.mat")
    t = data["t"]
    x = data["x"]
    u = data["u"]
    xx, tt = np.meshgrid(x, t)
    X = np.vstack((np.ravel(xx), np.ravel(tt))).T
    y = u.flatten()[:, None]
    return X, y


def deterministic_frequency_vector(modes):
    """B = [1, 2, ..., M], matching the paper's Section 4.2 construction."""
    return np.arange(1, modes + 1, dtype=np.float32).reshape(-1, 1)  # shape (M, 1)


class DeterministicFourierFNN(dde.maps.FNN):
    """PIFBN network: deterministic Fourier features on x, raw t, then MLP."""

    def __init__(self, layer_sizes, activation, initializer, B):
        """
        layer_sizes[0] should be 2*M + 1 (size after Fourier transform).
        B is the frequency matrix of shape (M, 1).
        """
        self.B = B
        # Store activation and initializer for building dense layers
        super().__init__(layer_sizes, activation, initializer)

    def build(self, input_shape):
        """Override build to ensure proper layer construction."""
        # The first layer should expect Fourier-transformed input
        super().build((input_shape[0], self.layer_sizes[0]))

    def call(self, inputs, training=False):
        """Apply Fourier features then pass through MLP."""
        # Transform inputs: (batch, 2) -> (batch, 2*M + 1)
        x_coord = inputs[:, 0:1]
        t_coord = inputs[:, 1:2]
        
        # Convert B to tensor if needed
        B_tensor = tf.constant(self.B, dtype=tf.float32)
        
        # Compute Fourier features for x only
        x_proj = 2.0 * np.pi * tf.matmul(x_coord, tf.transpose(B_tensor))
        x_transformed = tf.concat([tf.sin(x_proj), tf.cos(x_proj), t_coord], axis=-1)
        
        # Pass through dense layers
        y = x_transformed
        if self._input_transform is not None:
            y = self._input_transform(y)
        
        for layer in self.denses:
            y = layer(y)
            
        if self._output_transform is not None:
            y = self._output_transform(inputs, y)
            
        return y


def output_transform(x, y):
    x_in = x[:, 0:1]
    t_in = x[:, 1:2]
    return t_in * (1 + x_in) * (1 - x_in) * y + tf.square(x_in) * tf.cos(np.pi * x_in)


def pifbn_pde(x, y):
    u = y
    du_xx = dde.grad.hessian(y, x, i=0, j=0)
    du_t = dde.grad.jacobian(y, x, j=1)
    du_tx = dde.grad.hessian(y, x, i=0, j=1)
    du_xxx = dde.grad.jacobian(du_xx, x, j=0)
    du_x = dde.grad.jacobian(y, x, j=0)
    du_tt = dde.grad.hessian(y, x, i=1, j=1)
    du_xxt = dde.grad.jacobian(du_xx, x, j=1)
    return [
        du_t - 0.001 * du_xx + 5 * (u ** 3 - u),
        du_tx - 0.001 * du_xxx + 5 * (3 * u ** 2 * du_x - du_x),
        du_tt - 0.001 * du_xxt + 5 * (3 * u ** 2 * du_t - du_t),
    ]


def build_model(use_fourier, modes=FOURIER_MODES, hidden_layers=None):
    hidden_layers = hidden_layers or HIDDEN_LAYERS
    geom = dde.geometry.Interval(-1, 1)
    timedomain = dde.geometry.TimeDomain(0, 1)
    geomtime = dde.geometry.GeometryXTime(geom, timedomain)
    data = dde.data.TimePDE(geomtime, pifbn_pde, [], num_domain=500)

    if use_fourier:
        B = deterministic_frequency_vector(modes)
        input_size = 2 * modes + 1  # sin + cos of x, plus raw t
        net = DeterministicFourierFNN([input_size] + hidden_layers + [1], "tanh", "Glorot normal", B)
    else:
        net = dde.maps.FNN([2] + hidden_layers + [1], "tanh", "Glorot normal")

    net.apply_output_transform(output_transform)
    model = dde.Model(data, net)
    return model


def train_and_evaluate(use_fourier, label, x_true, y_true, adam_epochs=ADAM_EPOCHS):
    print(f"\n{'='*60}\nTraining: {label}\n{'='*60}")
    model = build_model(use_fourier)

    start = time.time()
    model.compile("adam", lr=1.0e-3, loss_weights=[1, 0.0001, 0.0001])
    model.train(epochs=adam_epochs, display_every=adam_epochs // 10)
    model.compile("L-BFGS-B", loss_weights=[1, 0.0001, 0.0001])
    model.train()
    training_time = time.time() - start

    y_pred = model.predict(x_true)
    l2_error = float(dde.metrics.l2_relative_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))

    print(f"\n{label} results:")
    print(f"  L2 relative error : {l2_error:.10f}")
    print(f"  MSE               : {mse:.10f}")
    print(f"  R2 score          : {r2:.10f}")
    print(f"  Training time (s) : {training_time:.2f}")

    return {
        "label": label,
        "l2_error": l2_error,
        "mse": mse,
        "r2": r2,
        "training_time_s": training_time,
    }


if __name__ == "__main__":
    x_true, y_true = gen_testdata()

    pifbn_result = train_and_evaluate(True, "PIFBN (deterministic Fourier basis, M=64)", x_true, y_true)
    pinn_result = train_and_evaluate(False, "Standard PINN (no Fourier features)", x_true, y_true)

    print("\n" + "=" * 60)
    print("LaTeX table row (copy into tab:allen-comparison):")
    print("=" * 60)
    print(
        f"PIFBN & {pifbn_result['mse']:.10f} & {pifbn_result['l2_error']:.10f} & "
        f"{pifbn_result['r2']:.10f} & {pifbn_result['training_time_s']:.2f} \\\\"
    )
    print(
        f"PINN  & {pinn_result['mse']:.10f} & {pinn_result['l2_error']:.10f} & "
        f"{pinn_result['r2']:.10f} & {pinn_result['training_time_s']:.2f} \\\\"
    )

    with open("allen_cahn_pifbn_vs_pinn_results.json", "w") as f:
        json.dump({"pifbn": pifbn_result, "pinn": pinn_result}, f, indent=2)
    print("\nSaved raw results to allen_cahn_pifbn_vs_pinn_results.json")
