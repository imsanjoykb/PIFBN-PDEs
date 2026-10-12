import numpy as np
import matplotlib.pyplot as plt
import deepxde as dde
from deepxde.backend import tf
from sklearn.metrics import mean_squared_error, r2_score
import time
from scipy.stats import wilcoxon
import pandas as pd

# Load and prepare the test data
def gen_testdata():
    data = np.load("Burgers.npz")
    t, x, exact = data["t"], data["x"], data["usol"].T
    xx, tt = np.meshgrid(x, t)
    X = np.vstack((np.ravel(xx), np.ravel(tt))).T
    y = exact.flatten()[:, None]
    return X, y

# Define the PDE for the Burgers' equation
def pde(x, y):
    dy_x = dde.grad.jacobian(y, x, i=0, j=0)
    dy_t = dde.grad.jacobian(y, x, i=0, j=1)
    dy_xx = dde.grad.hessian(y, x, i=0, j=0)
    return dy_t + y * dy_x - 0.01 / np.pi * dy_xx

# Output transform function
def output_transform(x, y):
    x_in = x[:, 0:1]
    t_in = x[:, 1:2]
    return (1 - x_in) * (1 + x_in) * (1 - tf.exp(-t_in)) * y - tf.sin(np.pi * x_in)

# Geometry and temporal domain
geom = dde.geometry.Interval(-1, 1)
timedomain = dde.geometry.TimeDomain(0, 1)
geomtime = dde.geometry.GeometryXTime(geom, timedomain)

# Data setup
data = dde.data.TimePDE(geomtime, pde, [], num_domain=1500)

# Fourier basis layer
def fourier_layer(x, num_frequencies=5):
    frequencies = np.linspace(1, num_frequencies, num_frequencies)
    frequencies = frequencies[None, :]
    x = x[..., None]
    features = np.cos(2 * np.pi * frequencies * x)
    return features

# Define Physics-Informed Fourier Basis Network (PIFBN)
class FourierNet(dde.maps.FNN):
    def __init__(self, layer_sizes, activation, initializer, num_frequencies=5):
        super().__init__(layer_sizes, activation, initializer)
        self.num_frequencies = num_frequencies

    def forward(self, x):
        x_fourier = fourier_layer(x, self.num_frequencies)
        return super().forward(tf.convert_to_tensor(x_fourier))

def train_model_with_loss_tracking(net, epochs_adam=10000, epochs_lbfgs=None, seed=42, verbose=True, track_losses=True):
    """Enhanced training function that tracks loss curves across optimization phases"""
    
    # Set seed for reproducibility
    np.random.seed(seed)
    tf.random.set_seed(seed)
    
    model = dde.Model(data, net)
    loss_history = {'iteration': [], 'total_loss': [], 'phase': [], 'epoch': []}
    
    start_time = time.time()
    
    # Phase 1: Adam optimization
    if verbose:
        print(f"Phase 1: Adam optimization (Seed: {seed})")
    
    model.compile("adam", lr=1e-4)
    
    # Track losses during Adam phase
    class LossCallback(dde.callbacks.Callback):
        def __init__(self, period=100):
            self.period = period
            self.epoch_count = 0
        
        def on_epoch_end(self):
            self.epoch_count += 1
            if track_losses and self.epoch_count % self.period == 0:
                total_loss = self.model.train_state.loss_train
                loss_history['iteration'].append(len(loss_history['iteration']))
                loss_history['total_loss'].append(total_loss)
                loss_history['phase'].append('Adam')
                loss_history['epoch'].append(self.epoch_count)
    
    callback = LossCallback(period=100)
    losshistory_adam, train_state_adam = model.train(epochs=epochs_adam, callbacks=[callback])
    
    adam_final_iteration = len(loss_history['iteration'])
    adam_final_epoch = epochs_adam
    
    # Phase 2: L-BFGS optimization
    if verbose:
        print(f"Phase 2: L-BFGS optimization (Seed: {seed})")
    
    model.compile("L-BFGS-B")
    
    # Track L-BFGS losses
    class LBFGSCallback(dde.callbacks.Callback):
        def __init__(self):
            self.iteration_count = 0
        
        def on_epoch_end(self):
            self.iteration_count += 1
            if track_losses and self.iteration_count % 10 == 0:  # L-BFGS converges faster
                total_loss = self.model.train_state.loss_train
                loss_history['iteration'].append(adam_final_iteration + len(loss_history['iteration'][adam_final_iteration:]))
                loss_history['total_loss'].append(total_loss)
                loss_history['phase'].append('L-BFGS')
                loss_history['epoch'].append(adam_final_epoch + self.iteration_count)
    
    lbfgs_callback = LBFGSCallback()
    losshistory_lbfgs, train_state_lbfgs = model.train(callbacks=[lbfgs_callback] if track_losses else [])
    
    training_time = time.time() - start_time

    # Get predictions and calculate metrics
    X_true, y_true = gen_testdata()
    y_pred = model.predict(X_true)

    # Calculate metrics
    mse = mean_squared_error(y_true, y_pred)
    l2_error = dde.metrics.l2_relative_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    if verbose:
        print(f"Seed {seed}: MSE={mse:.4e}, L2 Error={l2_error:.4f}, R²={r2:.4f}, Time={training_time:.2f}s")

    return {
        'model': model,
        'mse': mse,
        'l2_error': l2_error,
        'r2_score': r2,
        'training_time': training_time,
        'loss_history': loss_history,
        'predictions': y_pred,
        'seed': seed
    }

# Fixed configuration for controlled study
FIXED_CONFIG = {
    'network_architecture': [2] + [64] * 4 + [1],
    'activation': 'tanh',
    'initializer': 'Glorot normal',
    'learning_rate_adam': 1e-4,
    'adam_epochs': 10000,
    'fourier_modes': 14,  # Optimal from your convergence study
    'num_domain_points': 1500
}

# Test seeds for statistical significance
SEED_VALUES = [42, 123, 456, 789, 1011, 1213, 1415, 1617, 1819, 2021,
               2223, 2425, 2627, 2829, 3031, 3233, 3435, 3637, 3839, 4041]

def controlled_seed_study():
    """Perform controlled seed-only study"""
    print("="*80)
    print("CONTROLLED SEED-ONLY SENSITIVITY ANALYSIS")
    print("="*80)
    print(f"Fixed configuration: {FIXED_CONFIG}")
    print(f"Testing {len(SEED_VALUES)} different seeds")
    print("-"*80)
    
    results = {
        'seeds': [], 'mse_pifbn': [], 'l2_pifbn': [], 'r2_pifbn': [], 'time_pifbn': [],
        'mse_pinn': [], 'l2_pinn': [], 'r2_pinn': [], 'time_pinn': [],
        'loss_histories_pifbn': [], 'loss_histories_pinn': []
    }
    
    for i, seed in enumerate(SEED_VALUES):
        print(f"Experiment {i+1}/{len(SEED_VALUES)}: Seed = {seed}")
        
        # Create PIFBN network
        net_pifbn = FourierNet(
            FIXED_CONFIG['network_architecture'], 
            FIXED_CONFIG['activation'], 
            FIXED_CONFIG['initializer'], 
            num_frequencies=FIXED_CONFIG['fourier_modes']
        )
        net_pifbn.apply_output_transform(output_transform)
        
        # Train PIFBN
        pifbn_result = train_model_with_loss_tracking(
            net_pifbn, 
            epochs_adam=FIXED_CONFIG['adam_epochs'], 
            seed=seed, 
            verbose=False, 
            track_losses=(i < 5)  # Track detailed losses for first 5 runs only
        )
        
        # Create standard PINN network (same architecture, no Fourier features)
        net_pinn = dde.maps.FNN(
            FIXED_CONFIG['network_architecture'], 
            FIXED_CONFIG['activation'], 
            FIXED_CONFIG['initializer']
        )
        net_pinn.apply_output_transform(output_transform)
        
        # Train PINN
        pinn_result = train_model_with_loss_tracking(
            net_pinn, 
            epochs_adam=FIXED_CONFIG['adam_epochs'], 
            seed=seed, 
            verbose=False, 
            track_losses=(i < 5)
        )
        
        # Store results
        results['seeds'].append(seed)
        results['mse_pifbn'].append(pifbn_result['mse'])
        results['l2_pifbn'].append(pifbn_result['l2_error'])
        results['r2_pifbn'].append(pifbn_result['r2_score'])
        results['time_pifbn'].append(pifbn_result['training_time'])
        results['mse_pinn'].append(pinn_result['mse'])
        results['l2_pinn'].append(pinn_result['l2_error'])
        results['r2_pinn'].append(pinn_result['r2_score'])
        results['time_pinn'].append(pinn_result['training_time'])
        
        if i < 5:  # Store loss histories for first 5 runs
            results['loss_histories_pifbn'].append(pifbn_result['loss_history'])
            results['loss_histories_pinn'].append(pinn_result['loss_history'])
        
        print(f"  PIFBN: MSE={pifbn_result['mse']:.4e}, L2={pifbn_result['l2_error']:.4f}")
        print(f"  PINN:  MSE={pinn_result['mse']:.4e}, L2={pinn_result['l2_error']:.4f}")
        print(f"  Improvement: MSE={pinn_result['mse']/pifbn_result['mse']:.2f}x, L2={pinn_result['l2_error']/pifbn_result['l2_error']:.2f}x")
        print()
    
    return results

def statistical_analysis(results):
    """Perform comprehensive statistical analysis"""
    
    # Convert to numpy arrays
    pifbn_mse = np.array(results['mse_pifbn'])
    pinn_mse = np.array(results['mse_pinn'])
    pifbn_l2 = np.array(results['l2_pifbn'])
    pinn_l2 = np.array(results['l2_pinn'])
    pifbn_r2 = np.array(results['r2_pifbn'])
    pinn_r2 = np.array(results['r2_pinn'])
    
    # Calculate statistics
    stats = {
        'n_experiments': len(results['seeds']),
        
        # MSE statistics
        'pifbn_mse_mean': np.mean(pifbn_mse),
        'pifbn_mse_std': np.std(pifbn_mse),
        'pifbn_mse_min': np.min(pifbn_mse),
        'pifbn_mse_max': np.max(pifbn_mse),
        'pinn_mse_mean': np.mean(pinn_mse),
        'pinn_mse_std': np.std(pinn_mse),
        'pinn_mse_min': np.min(pinn_mse),
        'pinn_mse_max': np.max(pinn_mse),
        
        # L2 error statistics
        'pifbn_l2_mean': np.mean(pifbn_l2),
        'pifbn_l2_std': np.std(pifbn_l2),
        'pifbn_l2_min': np.min(pifbn_l2),
        'pifbn_l2_max': np.max(pifbn_l2),
        'pinn_l2_mean': np.mean(pinn_l2),
        'pinn_l2_std': np.std(pinn_l2),
        'pinn_l2_min': np.min(pinn_l2),
        'pinn_l2_max': np.max(pinn_l2),
        
        # R² statistics
        'pifbn_r2_mean': np.mean(pifbn_r2),
        'pifbn_r2_std': np.std(pifbn_r2),
        'pinn_r2_mean': np.mean(pinn_r2),
        'pinn_r2_std': np.std(pinn_r2),
        
        # Coefficient of Variation (relative variability)
        'pifbn_mse_cv': np.std(pifbn_mse) / np.mean(pifbn_mse),
        'pinn_mse_cv': np.std(pinn_mse) / np.mean(pinn_mse),
        'pifbn_l2_cv': np.std(pifbn_l2) / np.mean(pifbn_l2),
        'pinn_l2_cv': np.std(pinn_l2) / np.mean(pinn_l2),
    }
    
    # Statistical significance tests
    mse_statistic, mse_pvalue = wilcoxon(pifbn_mse, pinn_mse, alternative='less')
    l2_statistic, l2_pvalue = wilcoxon(pifbn_l2, pinn_l2, alternative='less')
    r2_statistic, r2_pvalue = wilcoxon(pifbn_r2, pinn_r2, alternative='greater')
    
    stats['mse_wilcoxon_statistic'] = mse_statistic
    stats['mse_wilcoxon_pvalue'] = mse_pvalue
    stats['l2_wilcoxon_statistic'] = l2_statistic
    stats['l2_wilcoxon_pvalue'] = l2_pvalue
    stats['r2_wilcoxon_statistic'] = r2_statistic
    stats['r2_wilcoxon_pvalue'] = r2_pvalue
    
    # Improvement ratios
    stats['mse_improvement_mean'] = np.mean(pinn_mse / pifbn_mse)
    stats['mse_improvement_std'] = np.std(pinn_mse / pifbn_mse)
    stats['l2_improvement_mean'] = np.mean(pinn_l2 / pifbn_l2)
    stats['l2_improvement_std'] = np.std(pinn_l2 / pifbn_l2)
    
    return stats

def create_comprehensive_visualizations(results, stats):
    """Create publication-quality visualizations"""
    
    fig = plt.figure(figsize=(20, 15))
    
    # Subplot 1: Box plots for MSE
    ax1 = plt.subplot(3, 3, 1)
    bp1 = ax1.boxplot([results['mse_pifbn'], results['mse_pinn']], 
                      labels=['PIFBN', 'PINN'], patch_artist=True,
                      boxprops=dict(linewidth=2),
                      whiskerprops=dict(linewidth=2),
                      capprops=dict(linewidth=2),
                      medianprops=dict(linewidth=3))
    bp1['boxes'][0].set_facecolor('lightblue')
    bp1['boxes'][1].set_facecolor('lightcoral')
    ax1.set_ylabel('MSE', fontsize=14)
    ax1.set_title('Seed Sensitivity: MSE', fontsize=16, fontweight='bold')
    ax1.set_yscale('log')
    ax1.grid(True, alpha=0.3)
    
    # Add statistical annotation
    pvalue_text = f"p-value: {stats['mse_wilcoxon_pvalue']:.2e}" if stats['mse_wilcoxon_pvalue'] < 0.01 else f"p-value: {stats['mse_wilcoxon_pvalue']:.3f}"
    ax1.text(0.05, 0.95, pvalue_text, transform=ax1.transAxes, fontsize=12, 
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # Subplot 2: Box plots for L2 Error
    ax2 = plt.subplot(3, 3, 2)
    bp2 = ax2.boxplot([results['l2_pifbn'], results['l2_pinn']], 
                      labels=['PIFBN', 'PINN'], patch_artist=True,
                      boxprops=dict(linewidth=2),
                      whiskerprops=dict(linewidth=2),
                      capprops=dict(linewidth=2),
                      medianprops=dict(linewidth=3))
    bp2['boxes'][0].set_facecolor('lightblue')
    bp2['boxes'][1].set_facecolor('lightcoral')
    ax2.set_ylabel('L2 Relative Error', fontsize=14)
    ax2.set_title('Seed Sensitivity: L2 Error', fontsize=16, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    pvalue_text = f"p-value: {stats['l2_wilcoxon_pvalue']:.2e}" if stats['l2_wilcoxon_pvalue'] < 0.01 else f"p-value: {stats['l2_wilcoxon_pvalue']:.3f}"
    ax2.text(0.05, 0.95, pvalue_text, transform=ax2.transAxes, fontsize=12, 
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # Subplot 3: Coefficient of Variation comparison
    ax3 = plt.subplot(3, 3, 3)
    cv_metrics = ['MSE', 'L2 Error']
    pifbn_cv = [stats['pifbn_mse_cv'], stats['pifbn_l2_cv']]
    pinn_cv = [stats['pinn_mse_cv'], stats['pinn_l2_cv']]
    
    x = np.arange(len(cv_metrics))
    width = 0.35
    
    bars1 = ax3.bar(x - width/2, pifbn_cv, width, label='PIFBN', color='lightblue', edgecolor='black', linewidth=1.5)
    bars2 = ax3.bar(x + width/2, pinn_cv, width, label='PINN', color='lightcoral', edgecolor='black', linewidth=1.5)
    
    ax3.set_ylabel('Coefficient of Variation', fontsize=14)
    ax3.set_title('Variability Comparison', fontsize=16, fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels(cv_metrics)
    ax3.legend(fontsize=12)
    ax3.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax3.annotate(f'{height:.3f}', xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=10)
    for bar in bars2:
        height = bar.get_height()
        ax3.annotate(f'{height:.3f}', xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=10)
    
    # Subplot 4-6: Loss curves across optimization phases
    if results['loss_histories_pifbn']:
        colors = ['blue', 'green', 'red', 'purple', 'orange']
        
        # PIFBN loss curves
        ax4 = plt.subplot(3, 3, 4)
        for i, loss_hist in enumerate(results['loss_histories_pifbn']):
            if loss_hist['total_loss']:
                iterations = loss_hist['iteration']
                losses = loss_hist['total_loss']
                ax4.semilogy(iterations, losses, color=colors[i], alpha=0.7, 
                           label=f'Seed {results["seeds"][i]}', linewidth=2)
        
        # Mark Adam-L-BFGS transition
        ax4.axvline(x=FIXED_CONFIG['adam_epochs']/100, color='red', linestyle='--', 
                   linewidth=3, alpha=0.8, label='Adam→L-BFGS')
        ax4.set_xlabel('Iteration (×100)', fontsize=14)
        ax4.set_ylabel('Loss (log scale)', fontsize=14)
        ax4.set_title('PIFBN: Loss Evolution', fontsize=16, fontweight='bold')
        ax4.legend(fontsize=10)
        ax4.grid(True, alpha=0.3)
        
        # PINN loss curves
        ax5 = plt.subplot(3, 3, 5)
        for i, loss_hist in enumerate(results['loss_histories_pinn']):
            if loss_hist['total_loss']:
                iterations = loss_hist['iteration']
                losses = loss_hist['total_loss']
                ax5.semilogy(iterations, losses, color=colors[i], alpha=0.7, 
                           label=f'Seed {results["seeds"][i]}', linewidth=2)
        
        ax5.axvline(x=FIXED_CONFIG['adam_epochs']/100, color='red', linestyle='--', 
                   linewidth=3, alpha=0.8, label='Adam→L-BFGS')
        ax5.set_xlabel('Iteration (×100)', fontsize=14)
        ax5.set_ylabel('Loss (log scale)', fontsize=14)
        ax5.set_title('PINN: Loss Evolution', fontsize=16, fontweight='bold')
        ax5.legend(fontsize=10)
        ax5.grid(True, alpha=0.3)
        
        # Convergence comparison
        ax6 = plt.subplot(3, 3, 6)
        # Average loss curves
        if results['loss_histories_pifbn'] and results['loss_histories_pinn']:
            # This would require more sophisticated averaging - simplified version shown
            ax6.text(0.5, 0.5, 'Convergence\nComparison\n(Implementation\nDependent)', 
                    transform=ax6.transAxes, ha='center', va='center', fontsize=14,
                    bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
        ax6.set_title('Average Convergence', fontsize=16, fontweight='bold')
    
    # Subplot 7: Improvement ratios
    ax7 = plt.subplot(3, 3, 7)
    improvement_ratios_mse = np.array(results['mse_pinn']) / np.array(results['mse_pifbn'])
    improvement_ratios_l2 = np.array(results['l2_pinn']) / np.array(results['l2_pifbn'])
    
    ax7.hist(improvement_ratios_mse, bins=10, alpha=0.7, label='MSE Improvement', color='lightblue', edgecolor='black')
    ax7.axvline(x=np.mean(improvement_ratios_mse), color='blue', linestyle='--', linewidth=2, 
               label=f'Mean: {np.mean(improvement_ratios_mse):.1f}×')
    ax7.set_xlabel('Improvement Ratio (PINN/PIFBN)', fontsize=14)
    ax7.set_ylabel('Frequency', fontsize=14)
    ax7.set_title('MSE Improvement Distribution', fontsize=16, fontweight='bold')
    ax7.legend(fontsize=12)
    ax7.grid(True, alpha=0.3)
    
    # Subplot 8: L2 improvement ratios
    ax8 = plt.subplot(3, 3, 8)
    ax8.hist(improvement_ratios_l2, bins=10, alpha=0.7, label='L2 Improvement', color='lightcoral', edgecolor='black')
    ax8.axvline(x=np.mean(improvement_ratios_l2), color='red', linestyle='--', linewidth=2, 
               label=f'Mean: {np.mean(improvement_ratios_l2):.1f}×')
    ax8.set_xlabel('Improvement Ratio (PINN/PIFBN)', fontsize=14)
    ax8.set_ylabel('Frequency', fontsize=14)
    ax8.set_title('L2 Error Improvement Distribution', fontsize=16, fontweight='bold')
    ax8.legend(fontsize=12)
    ax8.grid(True, alpha=0.3)
    
    # Subplot 9: Training time comparison
    ax9 = plt.subplot(3, 3, 9)
    bp3 = ax9.boxplot([results['time_pifbn'], results['time_pinn']], 
                      labels=['PIFBN', 'PINN'], patch_artist=True,
                      boxprops=dict(linewidth=2),
                      whiskerprops=dict(linewidth=2),
                      capprops=dict(linewidth=2),
                      medianprops=dict(linewidth=3))
    bp3['boxes'][0].set_facecolor('lightblue')
    bp3['boxes'][1].set_facecolor('lightcoral')
    ax9.set_ylabel('Training Time (s)', fontsize=14)
    ax9.set_title('Training Time Comparison', fontsize=16, fontweight='bold')
    ax9.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('controlled_ablation_study_results.png', dpi=300, bbox_inches='tight')
    plt.show()

def print_statistical_summary(stats):
    """Print comprehensive statistical summary"""
    
    print("="*80)
    print("STATISTICAL ANALYSIS SUMMARY")
    print("="*80)
    print(f"Number of experiments: {stats['n_experiments']}")
    print()
    
    print("MSE ANALYSIS:")
    print(f"  PIFBN: {stats['pifbn_mse_mean']:.4e} ± {stats['pifbn_mse_std']:.4e} (CV: {stats['pifbn_mse_cv']:.3f})")
    print(f"  PINN:  {stats['pinn_mse_mean']:.4e} ± {stats['pinn_mse_std']:.4e} (CV: {stats['pinn_mse_cv']:.3f})")
    print(f"  Improvement: {stats['mse_improvement_mean']:.2f}× ± {stats['mse_improvement_std']:.2f}×")
    print(f"  Wilcoxon p-value: {stats['mse_wilcoxon_pvalue']:.2e}")
    print(f"  Significant improvement: {'YES' if stats['mse_wilcoxon_pvalue'] < 0.05 else 'NO'}")
    print()
    
    print("L2 ERROR ANALYSIS:")
    print(f"  PIFBN: {stats['pifbn_l2_mean']:.4f} ± {stats['pifbn_l2_std']:.4f} (CV: {stats['pifbn_l2_cv']:.3f})")
    print(f"  PINN:  {stats['pinn_l2_mean']:.4f} ± {stats['pinn_l2_std']:.4f} (CV: {stats['pinn_l2_cv']:.3f})")
    print(f"  Improvement: {stats['l2_improvement_mean']:.2f}× ± {stats['l2_improvement_std']:.2f}×")
    print(f"  Wilcoxon p-value: {stats['l2_wilcoxon_pvalue']:.2e}")
    print(f"  Significant improvement: {'YES' if stats['l2_wilcoxon_pvalue'] < 0.05 else 'NO'}")
    print()
    
    print("R² SCORE ANALYSIS:")
    print(f"  PIFBN: {stats['pifbn_r2_mean']:.6f} ± {stats['pifbn_r2_std']:.6f}")
    print(f"  PINN:  {stats['pinn_r2_mean']:.6f} ± {stats['pinn_r2_std']:.6f}")
    print(f"  Wilcoxon p-value: {stats['r2_wilcoxon_pvalue']:.2e}")
    print(f"  Significant improvement: {'YES' if stats['r2_wilcoxon_pvalue'] < 0.05 else 'NO'}")
    print()
    
    print("VARIABILITY COMPARISON:")
    print(f"  PIFBN shows {'LOWER' if stats['pifbn_mse_cv'] < stats['pinn_mse_cv'] else 'HIGHER'} MSE variability")
    print(f"  PIFBN shows {'LOWER' if stats['pifbn_l2_cv'] < stats['pinn_l2_cv'] else 'HIGHER'} L2 error variability")
    print("="*80)

def create_paper_table(stats):
    """Create properly formatted table for paper"""
    
    print("="*80)
    print("TABLE FOR PAPER (Replace Table 3)")
    print("="*80)
    
    table_data = f"""
Table X: Controlled seed-only sensitivity analysis for Burgers' equation.
Fixed hyperparameters: Network=[2,64,64,64,64,1], Learning rate=1e-4, 
Fourier modes=14, Domain points=1500. Results over {stats['n_experiments']} seeds.

Model          | MSE (Mean ± Std)              | L2 Error (Mean ± Std)        | CV_MSE | CV_L2
PIFBN          | {stats['pifbn_mse_mean']:.2e} ± {stats['pifbn_mse_std']:.2e} | {stats['pifbn_l2_mean']:.4f} ± {stats['pifbn_l2_std']:.4f} | {stats['pifbn_mse_cv']:.3f} | {stats['pifbn_l2_cv']:.3f}
PINN           | {stats['pinn_mse_mean']:.2e} ± {stats['pinn_mse_std']:.2e} | {stats['pinn_l2_mean']:.4f} ± {stats['pinn_l2_std']:.4f} | {stats['pinn_mse_cv']:.3f} | {stats['pinn_l2_cv']:.3f}
Improvement    | {stats['mse_improvement_mean']:.1f}× ± {stats['mse_improvement_std']:.1f}×               | {stats['l2_improvement_mean']:.1f}× ± {stats['l2_improvement_std']:.1f}×              | -     | -
p-value        | {stats['mse_wilcoxon_pvalue']:.2e}                      | {stats['l2_wilcoxon_pvalue']:.2e}                    | -     | -

CV = Coefficient of Variation (σ/μ). Lower values indicate better stability.
p-values from Wilcoxon signed-rank test (H₁: PIFBN < PINN).
"""
    
    print(table_data)
    print("="*80)

# Main execution function
def run_complete_ablation_study():
    """Run the complete controlled ablation study"""
    
    print("Starting Controlled Ablation Study for PIFBN vs PINN")
    print(f"This will run {len(SEED_VALUES)} experiments...")
    
    # Run the controlled study
    results = controlled_seed_study()
    
    # Perform statistical analysis
    stats = statistical_analysis(results)
    
    # Print summary
    print_statistical_summary(stats)
    
    # Create table for paper
    create_paper_table(stats)
    
    # Create visualizations
    create_comprehensive_visualizations(results, stats)
    
    # Save results to file
    import pickle
    with open('controlled_ablation_results.pkl', 'wb') as f:
        pickle.dump({'results': results, 'stats': stats, 'config': FIXED_CONFIG}, f)
    
    print("\nResults saved to 'controlled_ablation_results.pkl'")
    print("Visualization saved as 'controlled_ablation_study_results.png'")
    
    return results, stats

if __name__ == "__main__":
    results, stats = run_complete_ablation_study()