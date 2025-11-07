# Multi
# 0050 to 0010 - Compare training accuracy performance of three models

import pickle
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import RobustScaler
from sklearn.feature_selection import SelectKBest, f_classif
import warnings
warnings.filterwarnings('ignore')
import os

# Set matplotlib backend to non-interactive (Linux environment)
import matplotlib
matplotlib.use('Agg')

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Set matplotlib fonts (Linux environment)
try:
    plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'DejaVu Sans', 'Liberation Sans']
except:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# Set random seed
torch.manual_seed(42)
np.random.seed(42)

# 1. Load data
print("Loading data...")
with open("extracted_features.pkl", "rb") as f:
    data = pickle.load(f)

# Extract features and labels
X = data["result_2D"]
y_original = data["labels_codes"]
original_categories = data["labels_categories"]

# Split data for 0030 and 0050 materials
X_0030 = np.array(X[:160], dtype=np.float32)
X_0050 = np.array(X[160:], dtype=np.float32)

y_orig_0030 = np.array(y_original[:160])
y_orig_0050 = np.array(y_original[160:])

print(f"0030 material sample count: {len(X_0030)}")
print(f"0050 material sample count: {len(X_0050)}")
print(f"Feature dimension: {X_0030.shape[1]}")
print(f"Number of classes: {len(np.unique(y_original))}")

# -------------------------------------------------------------------------
# Data augmentation functions
# -------------------------------------------------------------------------

def extreme_data_augmentation(X, y, target_samples_per_class=20):
    """Strong data augmentation for extremely few samples"""
    
    unique_classes = np.unique(y)
    X_aug_list = []
    y_aug_list = []
    
    print(f"\nPerforming data augmentation, target samples per class: {target_samples_per_class}")
    
    for cls in unique_classes:
        cls_mask = (y == cls)
        X_cls = X[cls_mask]
        
        current_count = len(X_cls)
        if current_count == 0:
            continue
            
        # Calculate number of samples to generate
        needed = max(0, target_samples_per_class - current_count)
        
        print(f"  Class {cls}: original {current_count} samples, need to generate {needed} samples")
        
        # Original samples
        X_aug_list.append(X_cls)
        y_aug_list.append(np.full(len(X_cls), cls))
        
        if needed > 0:
            # 1. Noise augmentation
            noise_samples = needed // 3
            if noise_samples > 0:
                for i in range(noise_samples):
                    base_idx = i % len(X_cls)
                    noise_std = np.std(X_cls, axis=0) * 0.05  # 5% noise
                    noisy_sample = X_cls[base_idx] + np.random.normal(0, noise_std)
                    X_aug_list.append(noisy_sample.reshape(1, -1))
                    y_aug_list.append([cls])
            
            # 2. Interpolation augmentation
            interp_samples = needed // 3
            if interp_samples > 0 and len(X_cls) >= 2:
                for i in range(interp_samples):
                    idx1, idx2 = np.random.choice(len(X_cls), 2, replace=False)
                    alpha = np.random.uniform(0.2, 0.8)
                    interpolated = alpha * X_cls[idx1] + (1 - alpha) * X_cls[idx2]
                    X_aug_list.append(interpolated.reshape(1, -1))
                    y_aug_list.append([cls])
            
            # 3. Rotation/scaling augmentation
            remaining = needed - noise_samples - interp_samples
            if remaining > 0:
                for i in range(remaining):
                    base_idx = i % len(X_cls)
                    # Random scaling
                    scale_factor = np.random.uniform(0.95, 1.05)
                    scaled_sample = X_cls[base_idx] * scale_factor
                    X_aug_list.append(scaled_sample.reshape(1, -1))
                    y_aug_list.append([cls])
    
    # Merge all augmented data
    X_augmented = np.vstack(X_aug_list)
    y_augmented = np.hstack(y_aug_list)
    
    print(f"Data augmentation completed: {len(X)} -> {len(X_augmented)} samples")
    
    return X_augmented, y_augmented

# -------------------------------------------------------------------------
# Feature processing and selection
# -------------------------------------------------------------------------

# Standardization using RobustScaler
scaler = RobustScaler()
X_0050_scaled = scaler.fit_transform(X_0050)

# Feature selection
n_features = min(50, X_0050.shape[1])  # Select top 50 most important features
feature_selector = SelectKBest(f_classif, k=n_features)
X_0050_selected = feature_selector.fit_transform(X_0050_scaled, y_orig_0050)

# Apply same processing to 0030 material
X_0030_scaled = scaler.transform(X_0030)
X_0030_selected = feature_selector.transform(X_0030_scaled)

print(f"\nFeature selection completed: {X_0050_scaled.shape[1]} -> {X_0050_selected.shape[1]} features")

# -------------------------------------------------------------------------
# 2. Model definitions (including all three models)
# -------------------------------------------------------------------------

class ImprovedMLP(nn.Module):
    """Improved MLP"""
    def __init__(self, input_dim, num_classes, dropout=0.5):
        super(ImprovedMLP, self).__init__()
        
        hidden_dims = [256, 128, 64]
        self.feature_extractor = nn.ModuleList()
        
        # Input projection
        self.feature_extractor.append(nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            nn.LayerNorm(hidden_dims[0]),
            nn.ReLU(),
            nn.Dropout(dropout)
        ))
        
        # Hidden layers
        for i in range(len(hidden_dims) - 1):
            self.feature_extractor.append(nn.Sequential(
                nn.Linear(hidden_dims[i], hidden_dims[i+1]),
                nn.LayerNorm(hidden_dims[i+1]),
                nn.ReLU(),
                nn.Dropout(dropout)
            ))
        
        # Classifier
        self.classifier = nn.Linear(hidden_dims[-1], num_classes)
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x):
        for layer in self.feature_extractor:
            x = layer(x)
        out = self.classifier(x)
        return out

class ImprovedCNN1D(nn.Module):
    """Improved 1D CNN"""
    def __init__(self, input_dim, num_classes, dropout=0.5):
        super(ImprovedCNN1D, self).__init__()
        
        self.conv_blocks = nn.ModuleList([
            self._make_conv_block(1, 32, kernel_size=7, stride=1, padding=3),
            self._make_conv_block(32, 64, kernel_size=5, stride=1, padding=2),
            self._make_conv_block(64, 128, kernel_size=3, stride=1, padding=1),
            self._make_conv_block(128, 256, kernel_size=3, stride=1, padding=1)
        ])
        
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )
        
        self._initialize_weights()
    
    def _make_conv_block(self, in_channels, out_channels, kernel_size, stride, padding):
        return nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
            nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
            nn.MaxPool1d(2)
        )
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        x = x.unsqueeze(1)
        for conv_block in self.conv_blocks:
            x = conv_block(x)
        x = self.global_pool(x)
        x = x.squeeze(-1)
        out = self.classifier(x)
        return out

class TransformerEncoder(nn.Module):
    """Transformer Encoder"""
    def __init__(self, input_dim, num_classes, hidden_dim=128, num_heads=4, 
                 num_layers=3, dropout=0.5):
        super(TransformerEncoder, self).__init__()
        
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.positional_encoding = nn.Parameter(torch.randn(1, 1, hidden_dim))
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )
    
    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.input_projection(x)
        x = x + self.positional_encoding
        x = self.transformer(x)
        x = x.mean(dim=1)
        out = self.classifier(x)
        return out

# -------------------------------------------------------------------------
# 3. Training accuracy comparison experiment
# -------------------------------------------------------------------------

class TrainingAccuracyExperiment:
    """Experiment specifically for comparing training accuracy"""
    
    def __init__(self, save_dir="./training_accuracy_comparison"):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
    
    def train_and_compare(self, models_config, X_source, y_source, 
                         X_target_train, y_target_train, X_target_test, y_target_test,
                         num_epochs=200, batch_size=32, learning_rate=0.001):
        """Train all models and compare training accuracy"""
        
        all_results = {}
        
        for model_config in models_config:
            model_name = model_config["name"]
            model_class = model_config["class"]
            model_kwargs = model_config["kwargs"]
            
            print(f"\n{'='*80}")
            print(f"Training model: {model_name}")
            print(f"{'='*80}")
            
            # Create model
            model = model_class(**model_kwargs).to(device)
            
            # Prepare data
            X_combined = np.vstack([X_source, X_target_train])
            y_combined = np.hstack([y_source, y_target_train])
            
            train_dataset = TensorDataset(torch.FloatTensor(X_combined), torch.LongTensor(y_combined))
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                                    num_workers=2 if torch.cuda.is_available() else 0,
                                    pin_memory=torch.cuda.is_available())
            
            # Validation set (use part of training data)
            val_size = int(0.2 * len(X_combined))
            val_indices = np.random.choice(len(X_combined), val_size, replace=False)
            train_indices = np.setdiff1d(np.arange(len(X_combined)), val_indices)
            
            val_dataset = TensorDataset(
                torch.FloatTensor(X_combined[val_indices]), 
                torch.LongTensor(y_combined[val_indices])
            )
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
            
            # Training setup
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
            scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)
            
            # Record history
            train_acc_history = []
            val_acc_history = []
            test_acc_history = []
            train_loss_history = []
            
            # Training loop
            for epoch in range(num_epochs):
                # Training phase
                model.train()
                train_loss = 0
                train_correct = 0
                train_total = 0
                
                for inputs, targets in train_loader:
                    inputs, targets = inputs.to(device), targets.to(device)
                    
                    optimizer.zero_grad()
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    
                    train_loss += loss.item()
                    _, predicted = torch.max(outputs.data, 1)
                    train_total += targets.size(0)
                    train_correct += (predicted == targets).sum().item()
                
                train_acc = train_correct / train_total
                avg_train_loss = train_loss / len(train_loader)
                
                # Validation phase
                model.eval()
                val_correct = 0
                val_total = 0
                
                with torch.no_grad():
                    for inputs, targets in val_loader:
                        inputs, targets = inputs.to(device), targets.to(device)
                        outputs = model(inputs)
                        _, predicted = torch.max(outputs.data, 1)
                        val_total += targets.size(0)
                        val_correct += (predicted == targets).sum().item()
                
                val_acc = val_correct / val_total
                
                # Test set evaluation
                test_dataset = TensorDataset(
                    torch.FloatTensor(X_target_test), 
                    torch.LongTensor(y_target_test)
                )
                test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
                
                test_predictions = []
                test_targets = []
                
                with torch.no_grad():
                    for inputs, targets in test_loader:
                        inputs, targets = inputs.to(device), targets.to(device)
                        outputs = model(inputs)
                        _, predicted = torch.max(outputs.data, 1)
                        test_predictions.extend(predicted.cpu().numpy())
                        test_targets.extend(targets.cpu().numpy())
                
                test_acc = accuracy_score(test_targets, test_predictions)
                
                # Record history
                train_acc_history.append(train_acc)
                val_acc_history.append(val_acc)
                test_acc_history.append(test_acc)
                train_loss_history.append(avg_train_loss)
                
                scheduler.step()
                
                if (epoch + 1) % 20 == 0:
                    print(f"Epoch [{epoch+1}/{num_epochs}], "
                          f"Train Acc: {train_acc:.4f}, "
                          f"Val Acc: {val_acc:.4f}, "
                          f"Test Acc: {test_acc:.4f}, "
                          f"Loss: {avg_train_loss:.4f}")
            
            all_results[model_name] = {
                'train_acc_history': train_acc_history,
                'val_acc_history': val_acc_history,
                'test_acc_history': test_acc_history,
                'train_loss_history': train_loss_history,
                'final_train_acc': train_acc_history[-1],
                'final_val_acc': val_acc_history[-1],
                'final_test_acc': test_acc_history[-1],
                'best_val_acc': max(val_acc_history),
                'best_val_epoch': val_acc_history.index(max(val_acc_history)) + 1
            }
        
        return all_results
    
    def plot_training_accuracy_comparison(self, all_results, num_epochs):
        """Plot training accuracy comparison chart"""
        
        # Create large figure with multiple subplots
        fig = plt.figure(figsize=(20, 15))
        
        # Color scheme
        colors = {'ImprovedMLP': '#FF6B6B', 'ImprovedCNN1D': '#4ECDC4', 'Transformer': '#45B7D1'}
        
        # Subplot 1: Training accuracy curves
        ax1 = plt.subplot(2, 3, 1)
        for model_name, results in all_results.items():
            epochs = range(1, len(results['train_acc_history']) + 1)
            ax1.plot(epochs, results['train_acc_history'], 
                    label=f"{model_name}", 
                    color=colors[model_name], linewidth=2.5)
        
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Training Accuracy', fontsize=12)
        ax1.set_title('Training Accuracy Comparison', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=11)
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim(0, 1.05)
        
        # Subplot 2: Validation accuracy curves
        ax2 = plt.subplot(2, 3, 2)
        for model_name, results in all_results.items():
            epochs = range(1, len(results['val_acc_history']) + 1)
            ax2.plot(epochs, results['val_acc_history'], 
                    label=f"{model_name}", 
                    color=colors[model_name], linewidth=2.5)
        
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('Validation Accuracy', fontsize=12)
        ax2.set_title('Validation Accuracy Comparison', fontsize=14, fontweight='bold')
        ax2.legend(fontsize=11)
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim(0, 1.05)
        
        # Subplot 3: Test accuracy curves
        ax3 = plt.subplot(2, 3, 3)
        for model_name, results in all_results.items():
            epochs = range(1, len(results['test_acc_history']) + 1)
            ax3.plot(epochs, results['test_acc_history'], 
                    label=f"{model_name}", 
                    color=colors[model_name], linewidth=2.5)
        
        ax3.set_xlabel('Epoch', fontsize=12)
        ax3.set_ylabel('Test Accuracy', fontsize=12)
        ax3.set_title('Test Accuracy Comparison', fontsize=14, fontweight='bold')
        ax3.legend(fontsize=11)
        ax3.grid(True, alpha=0.3)
        ax3.set_ylim(0, 1.05)
        
        # Subplot 4: Training loss curves
        ax4 = plt.subplot(2, 3, 4)
        for model_name, results in all_results.items():
            epochs = range(1, len(results['train_loss_history']) + 1)
            ax4.plot(epochs, results['train_loss_history'], 
                    label=f"{model_name}", 
                    color=colors[model_name], linewidth=2.5)
        
        ax4.set_xlabel('Epoch', fontsize=12)
        ax4.set_ylabel('Training Loss', fontsize=12)
        ax4.set_title('Training Loss Comparison', fontsize=14, fontweight='bold')
        ax4.legend(fontsize=11)
        ax4.grid(True, alpha=0.3)
        ax4.set_yscale('log')
        
        # Subplot 5: Overfitting analysis (train-val accuracy gap)
        ax5 = plt.subplot(2, 3, 5)
        for model_name, results in all_results.items():
            train_acc = np.array(results['train_acc_history'])
            val_acc = np.array(results['val_acc_history'])
            overfitting = train_acc - val_acc
            epochs = range(1, len(overfitting) + 1)
            ax5.plot(epochs, overfitting, 
                    label=f"{model_name}", 
                    color=colors[model_name], linewidth=2.5)
        
        ax5.set_xlabel('Epoch', fontsize=12)
        ax5.set_ylabel('Train-Val Accuracy Gap', fontsize=12)
        ax5.set_title('Overfitting Analysis', fontsize=14, fontweight='bold')
        ax5.legend(fontsize=11)
        ax5.grid(True, alpha=0.3)
        ax5.axhline(y=0, color='k', linestyle='--', alpha=0.5)
        
        # Subplot 6: Final performance comparison (bar chart)
        ax6 = plt.subplot(2, 3, 6)
        model_names = list(all_results.keys())
        x = np.arange(len(model_names))
        width = 0.25
        
        train_accs = [results['final_train_acc'] for results in all_results.values()]
        val_accs = [results['final_val_acc'] for results in all_results.values()]
        test_accs = [results['final_test_acc'] for results in all_results.values()]
        
        bars1 = ax6.bar(x - width, train_accs, width, label='Train', color='skyblue')
        bars2 = ax6.bar(x, val_accs, width, label='Validation', color='lightgreen')
        bars3 = ax6.bar(x + width, test_accs, width, label='Test', color='salmon')
        
        # Add value labels
        for bars in [bars1, bars2, bars3]:
            for bar in bars:
                height = bar.get_height()
                ax6.annotate(f'{height:.3f}',
                            xy=(bar.get_x() + bar.get_width() / 2, height),
                            xytext=(0, 3),
                            textcoords="offset points",
                            ha='center', va='bottom',
                            fontsize=9)
        
        ax6.set_xlabel('Model', fontsize=12)
        ax6.set_ylabel('Accuracy', fontsize=12)
        ax6.set_title('Final Performance Comparison', fontsize=14, fontweight='bold')
        ax6.set_xticks(x)
        ax6.set_xticklabels(model_names)
        ax6.legend(fontsize=11)
        ax6.grid(True, alpha=0.3, axis='y')
        ax6.set_ylim(0, 1.15)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'training_accuracy_comparison.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\nTraining accuracy comparison chart saved to: {os.path.join(self.save_dir, 'training_accuracy_comparison.png')}")
    
    def create_detailed_training_comparison(self, all_results):
        """Create detailed training accuracy comparison chart"""
        
        plt.figure(figsize=(16, 12))
        
        # Color and style settings
        colors = {'ImprovedMLP': '#FF6B6B', 'ImprovedCNN1D': '#4ECDC4', 'Transformer': '#45B7D1'}
        line_styles = {'ImprovedMLP': '-', 'ImprovedCNN1D': '--', 'Transformer': '-.'}
        markers = {'ImprovedMLP': 'o', 'ImprovedCNN1D': 's', 'Transformer': '^'}
        
        # Main plot: Detailed training accuracy comparison
        plt.subplot(2, 2, 1)
        for model_name, results in all_results.items():
            epochs = range(1, len(results['train_acc_history']) + 1)
            # Mark every 10 epochs
            train_acc = results['train_acc_history']
            plt.plot(epochs, train_acc, 
                    label=f"{model_name}", 
                    color=colors[model_name], 
                    linestyle=line_styles[model_name],
                    linewidth=2.5)
            
            # Mark key points
            for i in range(0, len(epochs), 20):
                plt.scatter(epochs[i], train_acc[i], 
                           color=colors[model_name], 
                           marker=markers[model_name], 
                           s=100, zorder=5)
        
        plt.xlabel('Epoch', fontsize=14, fontweight='bold')
        plt.ylabel('Training Accuracy', fontsize=14, fontweight='bold')
        plt.title('Detailed Training Accuracy Progression', fontsize=16, fontweight='bold')
        plt.legend(fontsize=12, loc='lower right')
        plt.grid(True, alpha=0.3)
        plt.ylim(0, 1.05)
        
        # Subplot 2: Convergence speed analysis
        plt.subplot(2, 2, 2)
        target_accuracies = [0.7, 0.8, 0.9, 0.95]
        convergence_data = {}
        
        for model_name, results in all_results.items():
            convergence_epochs = []
            train_acc_history = results['train_acc_history']
            
            for target_acc in target_accuracies:
                # Find first epoch reaching target accuracy
                converged = False
                for epoch, acc in enumerate(train_acc_history):
                    if acc >= target_acc:
                        convergence_epochs.append(epoch + 1)
                        converged = True
                        break
                if not converged:
                    convergence_epochs.append(None)
            
            convergence_data[model_name] = convergence_epochs
        
        # Plot convergence speed
        x = np.arange(len(target_accuracies))
        width = 0.25
        
        for i, (model_name, conv_epochs) in enumerate(convergence_data.items()):
            # Replace None with max epochs
            conv_epochs_clean = [e if e is not None else len(all_results[model_name]['train_acc_history']) 
                                for e in conv_epochs]
            plt.bar(x + i*width, conv_epochs_clean, width, 
                   label=model_name, color=colors[model_name])
        
        plt.xlabel('Target Accuracy', fontsize=14, fontweight='bold')
        plt.ylabel('Epochs to Converge', fontsize=14, fontweight='bold')
        plt.title('Convergence Speed Analysis', fontsize=16, fontweight='bold')
        plt.xticks(x + width, [f'{acc:.0%}' for acc in target_accuracies])
        plt.legend(fontsize=12)
        plt.grid(True, alpha=0.3, axis='y')
        
        # Subplot 3: Learning curve smoothness analysis
        plt.subplot(2, 2, 3)
        window_size = 10
        
        for model_name, results in all_results.items():
            train_acc = results['train_acc_history']
            # Calculate moving average
            smoothed_acc = pd.Series(train_acc).rolling(window=window_size, min_periods=1).mean()
            epochs = range(1, len(train_acc) + 1)
            
            # Plot original and smoothed curves
            plt.plot(epochs, train_acc, 
                    color=colors[model_name], 
                    alpha=0.3, linewidth=1)
            plt.plot(epochs, smoothed_acc, 
                    label=f"{model_name} (smoothed)", 
                    color=colors[model_name], 
                    linewidth=2.5)
        
        plt.xlabel('Epoch', fontsize=14, fontweight='bold')
        plt.ylabel('Training Accuracy', fontsize=14, fontweight='bold')
        plt.title(f'Learning Curve Smoothness (window={window_size})', fontsize=16, fontweight='bold')
        plt.legend(fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.ylim(0, 1.05)
        
        # Subplot 4: Training efficiency comparison table
        plt.subplot(2, 2, 4)
        plt.axis('tight')
        plt.axis('off')
        
        # Create efficiency comparison data
        efficiency_data = []
        for model_name, results in all_results.items():
            # Calculate various metrics
            final_train = results['final_train_acc']
            final_test = results['final_test_acc']
            generalization_gap = final_train - final_test
            
            # Calculate epochs to reach 90% training accuracy
            epochs_to_90 = None
            for i, acc in enumerate(results['train_acc_history']):
                if acc >= 0.9:
                    epochs_to_90 = i + 1
                    break
            
            efficiency_data.append([
                model_name,
                f"{final_train:.4f}",
                f"{final_test:.4f}",
                f"{generalization_gap:.4f}",
                f"{epochs_to_90}" if epochs_to_90 else "Not reached",
                f"{results['best_val_epoch']}"
            ])
        
        # Create table
        col_labels = ['Model', 'Final Train Acc', 'Final Test Acc', 
                     'Gen. Gap', 'Epochs to 90%', 'Best Val Epoch']
        
        table = plt.table(cellText=efficiency_data,
                         colLabels=col_labels,
                         cellLoc='center',
                         loc='center',
                         bbox=[0, 0, 1, 1])
        
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1.2, 2)
        
        # Set table style
        for i in range(len(col_labels)):
            table[(0, i)].set_facecolor('#4ECDC4')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        # Color based on performance
        for i in range(1, len(efficiency_data) + 1):
            # Color based on final test accuracy
            test_acc = float(efficiency_data[i-1][2])
            if test_acc >= 0.9:
                color = '#90EE90'  # Light green
            elif test_acc >= 0.8:
                color = '#FFFFE0'  # Light yellow
            else:
                color = '#FFB6C1'  # Light red
            
            for j in range(len(col_labels)):
                table[(i, j)].set_facecolor(color)
        
        plt.title('Training Efficiency Summary', fontsize=16, fontweight='bold', pad=20)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'detailed_training_comparison.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print("\nTraining accuracy comparison charts saved to:")
        print(f"  - {os.path.join(self.save_dir, 'training_accuracy_comparison.png')}")
        print(f"  - {os.path.join(self.save_dir, 'detailed_training_comparison.png')}")
    
    def plot_individual_figures(self, all_results, num_epochs):
        """Save the 6 subplots as individual images"""
        
        # Color scheme
        colors = {'ImprovedMLP': '#FF6B6B', 'ImprovedCNN1D': '#4ECDC4', 'Transformer': '#45B7D1'}
        
        # 1. Training accuracy curves
        plt.figure(figsize=(8, 6))
        for model_name, results in all_results.items():
            epochs = range(1, len(results['train_acc_history']) + 1)
            plt.plot(epochs, results['train_acc_history'], 
                    label=f"{model_name}", 
                    color=colors[model_name], linewidth=2.5)
        
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Training Accuracy', fontsize=12)
        plt.title('Training Accuracy Comparison', fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.ylim(0, 1.05)
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'figure_1_training_accuracy.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Validation accuracy curves
        plt.figure(figsize=(8, 6))
        for model_name, results in all_results.items():
            epochs = range(1, len(results['val_acc_history']) + 1)
            plt.plot(epochs, results['val_acc_history'], 
                    label=f"{model_name}", 
                    color=colors[model_name], linewidth=2.5)
        
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Validation Accuracy', fontsize=12)
        plt.title('Validation Accuracy Comparison', fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.ylim(0, 1.05)
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'figure_2_validation_accuracy.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Test accuracy curves
        plt.figure(figsize=(8, 6))
        for model_name, results in all_results.items():
            epochs = range(1, len(results['test_acc_history']) + 1)
            plt.plot(epochs, results['test_acc_history'], 
                    label=f"{model_name}", 
                    color=colors[model_name], linewidth=2.5)
        
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Test Accuracy', fontsize=12)
        plt.title('Test Accuracy Comparison', fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.ylim(0, 1.05)
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'figure_3_test_accuracy.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # 4. Training loss curves
        plt.figure(figsize=(8, 6))
        for model_name, results in all_results.items():
            epochs = range(1, len(results['train_loss_history']) + 1)
            plt.plot(epochs, results['train_loss_history'], 
                    label=f"{model_name}", 
                    color=colors[model_name], linewidth=2.5)
        
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Training Loss', fontsize=12)
        plt.title('Training Loss Comparison', fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.yscale('log')
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'figure_4_training_loss.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # 5. Overfitting analysis (train-val accuracy gap)
        plt.figure(figsize=(8, 6))
        for model_name, results in all_results.items():
            train_acc = np.array(results['train_acc_history'])
            val_acc = np.array(results['val_acc_history'])
            overfitting = train_acc - val_acc
            epochs = range(1, len(overfitting) + 1)
            plt.plot(epochs, overfitting, 
                    label=f"{model_name}", 
                    color=colors[model_name], linewidth=2.5)
        
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Train-Val Accuracy Gap', fontsize=12)
        plt.title('Overfitting Analysis', fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.axhline(y=0, color='k', linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'figure_5_overfitting_analysis.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # 6. Final performance comparison (bar chart)
        plt.figure(figsize=(8, 6))
        model_names = list(all_results.keys())
        x = np.arange(len(model_names))
        width = 0.25
        
        train_accs = [results['final_train_acc'] for results in all_results.values()]
        val_accs = [results['final_val_acc'] for results in all_results.values()]
        test_accs = [results['final_test_acc'] for results in all_results.values()]
        
        bars1 = plt.bar(x - width, train_accs, width, label='Train', color='skyblue')
        bars2 = plt.bar(x, val_accs, width, label='Validation', color='lightgreen')
        bars3 = plt.bar(x + width, test_accs, width, label='Test', color='salmon')
        
        # Add value labels
        for bars in [bars1, bars2, bars3]:
            for bar in bars:
                height = bar.get_height()
                plt.annotate(f'{height:.3f}',
                            xy=(bar.get_x() + bar.get_width() / 2, height),
                            xytext=(0, 3),
                            textcoords="offset points",
                            ha='center', va='bottom',
                            fontsize=9)
        
        plt.xlabel('Model', fontsize=12)
        plt.ylabel('Accuracy', fontsize=12)
        plt.title('Final Performance Comparison', fontsize=14, fontweight='bold')
        plt.xticks(x, model_names)
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3, axis='y')
        plt.ylim(0, 1.15)
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'figure_6_final_performance.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        print("\n6 individual figures saved to:")
        for i in range(1, 7):
            fig_names = [
                'figure_1_training_accuracy.png',
                'figure_2_validation_accuracy.png', 
                'figure_3_test_accuracy.png',
                'figure_4_training_loss.png',
                'figure_5_overfitting_analysis.png',
                'figure_6_final_performance.png'
            ]
            print(f"  - {os.path.join(self.save_dir, fig_names[i-1])}")

# -------------------------------------------------------------------------
# 4. Main experiment workflow
# -------------------------------------------------------------------------

# Get input dimension and number of classes
input_dim = X_0050_selected.shape[1]
num_classes = len(np.unique(y_original))

# Prepare data
n_samples_per_class = 5
unique_0030, counts_0030 = np.unique(y_orig_0030, return_counts=True)

print(f"\nClass distribution in 0030 material:")
for cls, cnt in zip(unique_0030, counts_0030):
    print(f"  Class {cls} ({original_categories[cls]}): {cnt} samples")

# Split data
finetune_indices = []
test_indices = []

for cls in unique_0030:
    class_indices = np.where(y_orig_0030 == cls)[0]
    samples_to_take = min(n_samples_per_class, len(class_indices))
    
    finetune_class_indices = class_indices[:samples_to_take]
    test_class_indices = class_indices[samples_to_take:]
    
    finetune_indices.extend(finetune_class_indices)
    test_indices.extend(test_class_indices)

finetune_indices = np.array(sorted(finetune_indices))
test_indices = np.array(sorted(test_indices))

X_0030_finetune = X_0030_selected[finetune_indices]
X_0030_test = X_0030_selected[test_indices]
y_0030_finetune = y_orig_0030[finetune_indices]
y_0030_test = y_orig_0030[test_indices]

# Data augmentation
X_0030_finetune_aug, y_0030_finetune_aug = extreme_data_augmentation(
    X_0030_finetune, y_0030_finetune, target_samples_per_class=20
)

print(f"\nFine-tuning set (after augmentation): {len(X_0030_finetune_aug)} samples")
print(f"Test set: {len(X_0030_test)} samples")

# Define all model configurations
models_config = [
    {
        "name": "ImprovedMLP",
        "class": ImprovedMLP,
        "kwargs": {
            "input_dim": input_dim,
            "num_classes": num_classes,
            "dropout": 0.5
        }
    },
    {
        "name": "ImprovedCNN1D",
        "class": ImprovedCNN1D,
        "kwargs": {
            "input_dim": input_dim,
            "num_classes": num_classes,
            "dropout": 0.5
        }
    },
    {
        "name": "Transformer",
        "class": TransformerEncoder,
        "kwargs": {
            "input_dim": input_dim,
            "num_classes": num_classes,
            "hidden_dim": 128,
            "num_heads": 4,
            "num_layers": 3,
            "dropout": 0.5
        }
    }
]

# Create experiment object
experiment = TrainingAccuracyExperiment()

# Run experiment
num_epochs = 200
all_results = experiment.train_and_compare(
    models_config,
    X_0050_selected, y_orig_0050,  # Source domain data
    X_0030_finetune_aug, y_0030_finetune_aug,  # Target domain training data (augmented)
    X_0030_test, y_0030_test,  # Target domain test data
    num_epochs=num_epochs
)

# Plot comparison charts
experiment.plot_training_accuracy_comparison(all_results, num_epochs)

# Plot individual figures
experiment.plot_individual_figures(all_results, num_epochs)

# Print summary
print("\n" + "="*80)
print("Training Accuracy Comparison Experiment Results Summary")
print("="*80)

# Create summary table
summary_data = []
for model_name, results in all_results.items():
    summary_data.append({
        'Model': model_name,
        'Final Train Acc': results['final_train_acc'],
        'Final Val Acc': results['final_val_acc'],
        'Final Test Acc': results['final_test_acc'],
        'Best Val Acc': results['best_val_acc'],
        'Best Val Epoch': results['best_val_epoch'],
        'Generalization Gap': results['final_train_acc'] - results['final_test_acc']
    })

df_summary = pd.DataFrame(summary_data)
print("\nModel Performance Summary:")
print(df_summary.to_string(index=False, float_format='%.4f'))

# Find best models for each metric
print("\n" + "="*60)
print("Best Model for Each Metric:")
print("="*60)

metrics = ['Final Train Acc', 'Final Val Acc', 'Final Test Acc']
for metric in metrics:
    best_idx = df_summary[metric].idxmax()
    best_model = df_summary.loc[best_idx, 'Model']
    best_value = df_summary.loc[best_idx, metric]
    print(f"{metric}: {best_model} ({best_value:.4f})")

# Find model with best generalization (smallest generalization gap)
best_gen_idx = df_summary['Generalization Gap'].idxmin()
best_gen_model = df_summary.loc[best_gen_idx, 'Model']
best_gen_gap = df_summary.loc[best_gen_idx, 'Generalization Gap']
print(f"Best Generalization: {best_gen_model} (Gap: {best_gen_gap:.4f})")

# Save results
df_summary.to_csv(os.path.join(experiment.save_dir, 'training_accuracy_summary.csv'), index=False)
print(f"\nResults saved to: {os.path.join(experiment.save_dir, 'training_accuracy_summary.csv')}")

print("\nExperiment completed!")