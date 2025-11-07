# Multi
# 0050 to 0010 - Test the impact of different epoch numbers and compare three models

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
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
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

# Set matplotlib font (Linux environment)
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
print(f"Feature dimensions: {X_0030.shape[1]}")
print(f"Number of classes: {len(np.unique(y_original))}")

# -------------------------------------------------------------------------
# Data augmentation functions
# -------------------------------------------------------------------------

def extreme_data_augmentation(X, y, target_samples_per_class=20):
    """Strong data augmentation for extremely small samples"""
    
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
        
        print(f"  Class {cls}: Original {current_count} samples, need to generate {needed} samples")
        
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
    """Improved MLP with support for layer freezing and fine-tuning"""
    def __init__(self, input_dim, num_classes, dropout=0.5):
        super(ImprovedMLP, self).__init__()
        
        # Feature extractor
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
        
        # Classifier (separated for fine-tuning)
        self.classifier = nn.Linear(hidden_dims[-1], num_classes)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x):
        # Feature extraction
        for layer in self.feature_extractor:
            x = layer(x)
        
        # Classification
        out = self.classifier(x)
        return out
    
    def freeze_feature_extractor(self):
        """Freeze feature extractor"""
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
    
    def unfreeze_feature_extractor(self):
        """Unfreeze feature extractor"""
        for param in self.feature_extractor.parameters():
            param.requires_grad = True

class ImprovedCNN1D(nn.Module):
    """Improved 1D CNN with support for layer freezing and fine-tuning"""
    def __init__(self, input_dim, num_classes, dropout=0.5):
        super(ImprovedCNN1D, self).__init__()
        
        # Convolutional feature extractor
        self.conv_blocks = nn.ModuleList([
            self._make_conv_block(1, 32, kernel_size=7, stride=1, padding=3),
            self._make_conv_block(32, 64, kernel_size=5, stride=1, padding=2),
            self._make_conv_block(64, 128, kernel_size=3, stride=1, padding=1),
            self._make_conv_block(128, 256, kernel_size=3, stride=1, padding=1)
        ])
        
        # Global average pooling
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        
        # Classification head (separated for fine-tuning)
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
        x = x.unsqueeze(1)  # (batch_size, 1, features)
        
        # Convolutional feature extraction
        for conv_block in self.conv_blocks:
            x = conv_block(x)
        
        x = self.global_pool(x)
        x = x.squeeze(-1)
        
        # Classification
        out = self.classifier(x)
        return out
    
    def freeze_conv_blocks(self, num_blocks_to_freeze):
        """Freeze the first num_blocks_to_freeze convolutional blocks"""
        for i in range(min(num_blocks_to_freeze, len(self.conv_blocks))):
            for param in self.conv_blocks[i].parameters():
                param.requires_grad = False
    
    def unfreeze_all_conv_blocks(self):
        """Unfreeze all convolutional blocks"""
        for conv_block in self.conv_blocks:
            for param in conv_block.parameters():
                param.requires_grad = True
    
    def freeze_all_but_classifier(self):
        """Freeze all layers except classifier"""
        for conv_block in self.conv_blocks:
            for param in conv_block.parameters():
                param.requires_grad = False

class TransformerEncoder(nn.Module):
    """Transformer encoder with support for layer freezing"""
    def __init__(self, input_dim, num_classes, hidden_dim=128, num_heads=4, 
                 num_layers=3, dropout=0.5):
        super(TransformerEncoder, self).__init__()
        
        # Input projection
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        
        # Positional encoding
        self.positional_encoding = nn.Parameter(torch.randn(1, 1, hidden_dim))
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )
    
    def forward(self, x):
        x = x.unsqueeze(1)  # (batch_size, 1, features)
        x = self.input_projection(x)
        x = x + self.positional_encoding
        x = self.transformer(x)
        x = x.mean(dim=1)
        out = self.classifier(x)
        return out
    
    def freeze_transformer(self):
        """Freeze Transformer encoder"""
        for param in self.transformer.parameters():
            param.requires_grad = False
        for param in self.input_projection.parameters():
            param.requires_grad = False
        self.positional_encoding.requires_grad = False
    
    def unfreeze_transformer(self):
        """Unfreeze Transformer encoder"""
        for param in self.transformer.parameters():
            param.requires_grad = True
        for param in self.input_projection.parameters():
            param.requires_grad = True
        self.positional_encoding.requires_grad = True

# -------------------------------------------------------------------------
# 3. Specialized Epoch experiment trainer (supports multiple models)
# -------------------------------------------------------------------------

class EpochExperimentTrainer:
    """Test the impact of different epoch numbers"""
    
    def __init__(self, save_dir="./epoch_experiments"):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
    
    def train_single_model(self, model_class, model_kwargs, X_source, y_source, 
                          X_target_train, y_target_train, X_target_test, y_target_test, 
                          model_name, num_epochs, batch_size=32, learning_rate=0.001):
        """Train a single model"""
        
        # Create model
        model = model_class(**model_kwargs).to(device)
        
        # Prepare data
        X_combined = np.vstack([X_source, X_target_train])
        y_combined = np.hstack([y_source, y_target_train])
        
        train_dataset = TensorDataset(torch.FloatTensor(X_combined), torch.LongTensor(y_combined))
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                                num_workers=2 if torch.cuda.is_available() else 0,
                                pin_memory=torch.cuda.is_available())
        
        # Training setup
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
        scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)
        
        # Record training history
        train_history = []
        test_history = []
        
        # Training loop
        for epoch in range(num_epochs):
            # Training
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
            
            # Test set evaluation
            model.eval()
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
            
            train_history.append(train_acc)
            test_history.append(test_acc)
            
            scheduler.step()
        
        return {
            'train_history': train_history,
            'test_history': test_history,
            'final_test_acc': test_history[-1],
            'best_test_acc': max(test_history),
            'best_epoch': test_history.index(max(test_history)) + 1
        }
    
    def train_all_models(self, models_config, X_source, y_source, X_target_train, y_target_train,
                        X_target_test, y_target_test, epoch_list=[50, 100, 150, 200]):
        """Train all models and compare"""
        
        all_results = {}
        
        for model_config in models_config:
            model_name = model_config["name"]
            model_class = model_config["class"]
            model_kwargs = model_config["kwargs"]
            
            print(f"\n{'='*80}")
            print(f"Training model: {model_name}")
            print(f"{'='*80}")
            
            model_results = []
            
            for num_epochs in epoch_list:
                print(f"\nEpochs: {num_epochs}")
                
                result = self.train_single_model(
                    model_class, model_kwargs,
                    X_source, y_source,
                    X_target_train, y_target_train,
                    X_target_test, y_target_test,
                    model_name, num_epochs
                )
                
                result['num_epochs'] = num_epochs
                model_results.append(result)
                
                print(f"  Final test accuracy: {result['final_test_acc']:.4f}")
                print(f"  Best test accuracy: {result['best_test_acc']:.4f} (Epoch {result['best_epoch']})")
            
            all_results[model_name] = model_results
        
        return all_results
    
    def plot_model_comparison(self, all_results, epoch_list):
        """Plot model comparison - only show Best Test Accuracy"""
        
        # Create single plot showing only Best Test Accuracy vs Epochs
        plt.figure(figsize=(12, 8))
        
        model_names = list(all_results.keys())
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
        markers = ['o', 's', '^']
        
        # Plot best test accuracy for each model
        for i, (model_name, results) in enumerate(all_results.items()):
            best_accs = [r['best_test_acc'] for r in results]
            plt.plot(epoch_list, best_accs, 
                    marker=markers[i], 
                    color=colors[i], 
                    linewidth=3, 
                    markersize=10,
                    markeredgewidth=2,
                    markeredgecolor='white',
                    label=model_name)
            
            # Mark the highest point for each model
            max_acc = max(best_accs)
            max_idx = best_accs.index(max_acc)
            max_epochs = epoch_list[max_idx]
            
            plt.scatter([max_epochs], [max_acc], 
                       color=colors[i], 
                       s=300, 
                       zorder=5,
                       edgecolor='black', 
                       linewidth=2)
            
            # Add annotation for highest point
            offset_x = 20 if i == 0 else (-20 if i == 1 else 0)
            offset_y = 0.01 if i != 2 else -0.02
            plt.annotate(f'{max_acc:.4f}', 
                        xy=(max_epochs, max_acc), 
                        xytext=(max_epochs + offset_x, max_acc + offset_y),
                        fontsize=11, 
                        fontweight='bold',
                        ha='center')
        
        plt.xlabel('Number of Epochs', fontsize=14, fontweight='bold')
        plt.ylabel('Best Test Accuracy', fontsize=14, fontweight='bold')
        plt.title('Best Test Accuracy vs Epochs - All Models', fontsize=16, fontweight='bold')
        plt.legend(fontsize=12, loc='lower right')
        plt.grid(True, alpha=0.3)
        plt.xticks(epoch_list, fontsize=12)
        plt.yticks(fontsize=12)
        
        # Set y-axis range
        all_accs = []
        for results in all_results.values():
            all_accs.extend([r['best_test_acc'] for r in results])
        plt.ylim(min(all_accs) - 0.02, max(all_accs) + 0.03)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'all_models_epoch_comparison.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\nModel comparison plot saved to: {os.path.join(self.save_dir, 'all_models_epoch_comparison.png')}")
    
    def create_detailed_comparison(self, all_results, epoch_list):
        """Create detailed model comparison plots"""
        
        plt.figure(figsize=(15, 10))
        
        # Prepare data
        model_names = list(all_results.keys())
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
        markers = ['o', 's', '^']
        
        # Main plot: Performance comparison of three models
        plt.subplot(2, 2, 1)
        for i, (model_name, results) in enumerate(all_results.items()):
            final_accs = [r['final_test_acc'] for r in results]
            plt.plot(epoch_list, final_accs, f'{markers[i]}-', 
                    label=model_name, color=colors[i], linewidth=2.5, 
                    markersize=10, markeredgewidth=2, markeredgecolor='white')
            
            # Mark best point
            best_idx = np.argmax(final_accs)
            best_epochs = epoch_list[best_idx]
            best_acc = final_accs[best_idx]
            plt.scatter([best_epochs], [best_acc], color=colors[i], 
                       s=300, zorder=5, edgecolor='black', linewidth=2)
            plt.annotate(f'{best_acc:.3f}', 
                        xy=(best_epochs, best_acc), 
                        xytext=(best_epochs, best_acc + 0.02),
                        ha='center', fontsize=10, fontweight='bold')
        
        plt.xlabel('Number of Epochs', fontsize=14, fontweight='bold')
        plt.ylabel('Test Accuracy', fontsize=14, fontweight='bold')
        plt.title('Model Performance Comparison - Test Accuracy', fontsize=16, fontweight='bold')
        plt.legend(fontsize=12, loc='lower right')
        plt.grid(True, alpha=0.3)
        plt.xticks(epoch_list, fontsize=12)
        plt.yticks(fontsize=12)
        
        # Subplot 2: Relative performance improvement
        plt.subplot(2, 2, 2)
        baseline_model = 'ImprovedMLP'  # Use MLP as baseline
        baseline_results = all_results[baseline_model]
        
        for i, (model_name, results) in enumerate(all_results.items()):
            if model_name == baseline_model:
                continue
            
            relative_improvements = []
            for j, r in enumerate(results):
                baseline_acc = baseline_results[j]['final_test_acc']
                improvement = (r['final_test_acc'] - baseline_acc) / baseline_acc * 100
                relative_improvements.append(improvement)
            
            plt.plot(epoch_list, relative_improvements, f'{markers[i]}-', 
                    label=f'{model_name} vs {baseline_model}', 
                    color=colors[i], linewidth=2, markersize=8)
        
        plt.axhline(y=0, color='k', linestyle='--', alpha=0.5)
        plt.xlabel('Number of Epochs', fontsize=14, fontweight='bold')
        plt.ylabel('Relative Improvement (%)', fontsize=14, fontweight='bold')
        plt.title(f'Relative Performance vs {baseline_model}', fontsize=16, fontweight='bold')
        plt.legend(fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.xticks(epoch_list, fontsize=12)
        plt.yticks(fontsize=12)
        
        # Subplot 3: Convergence speed analysis
        plt.subplot(2, 2, 3)
        target_accuracy = 0.85  # Target accuracy
        
        for i, (model_name, results) in enumerate(all_results.items()):
            convergence_epochs = []
            for result in results:
                test_history = result['test_history']
                # Find first epoch reaching target accuracy
                converged = False
                for epoch, acc in enumerate(test_history):
                    if acc >= target_accuracy:
                        convergence_epochs.append(epoch + 1)
                        converged = True
                        break
                if not converged:
                    convergence_epochs.append(len(test_history))
            
            plt.plot(epoch_list, convergence_epochs, f'{markers[i]}-', 
                    label=model_name, color=colors[i], linewidth=2, markersize=8)
        
        plt.xlabel('Total Epochs', fontsize=14, fontweight='bold')
        plt.ylabel(f'Epochs to Reach {target_accuracy:.0%} Accuracy', fontsize=14, fontweight='bold')
        plt.title('Convergence Speed Analysis', fontsize=16, fontweight='bold')
        plt.legend(fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.xticks(epoch_list, fontsize=12)
        plt.yticks(fontsize=12)
        
        # Subplot 4: Final ranking table
        plt.subplot(2, 2, 4)
        plt.axis('tight')
        plt.axis('off')
        
        # Create ranking data
        ranking_data = []
        for epochs in epoch_list:
            epoch_idx = epoch_list.index(epochs)
            epoch_results = [(name, results[epoch_idx]['final_test_acc']) 
                           for name, results in all_results.items()]
            epoch_results.sort(key=lambda x: x[1], reverse=True)
            
            row = [f"{epochs}"]
            for rank, (name, acc) in enumerate(epoch_results):
                row.append(f"{rank+1}. {name}\n{acc:.3f}")
            ranking_data.append(row)
        
        # Create table
        col_labels = ['Epochs'] + [f'Rank {i+1}' for i in range(len(model_names))]
        table = plt.table(cellText=ranking_data,
                         colLabels=col_labels,
                         cellLoc='center',
                         loc='center',
                         bbox=[0, 0, 1, 1])
        
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 2)
        
        # Set table style
        for i in range(len(col_labels)):
            table[(0, i)].set_facecolor('#4ECDC4')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        plt.title('Model Rankings by Epochs', fontsize=16, fontweight='bold', pad=20)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'detailed_model_comparison.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print("\nModel comparison plots saved to:")
        print(f"  - {os.path.join(self.save_dir, 'all_models_epoch_comparison.png')}")
        print(f"  - {os.path.join(self.save_dir, 'detailed_model_comparison.png')}")

# -------------------------------------------------------------------------
# 4. Main experiment workflow
# -------------------------------------------------------------------------

# Get input dimensions and number of classes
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

# Define epoch numbers to test
epoch_list = [50, 100, 150, 200, 250, 300, 350, 400]

# Create trainer
trainer = EpochExperimentTrainer()

# Run experiment
all_results = trainer.train_all_models(
    models_config,
    X_0050_selected, y_orig_0050,  # Source domain data
    X_0030_finetune_aug, y_0030_finetune_aug,  # Target domain training data (augmented)
    X_0030_test, y_0030_test,  # Target domain test data
    epoch_list=epoch_list
)

# Plot comparison
trainer.plot_model_comparison(all_results, epoch_list)

# Print summary
print("\n" + "="*80)
print("Model Comparison Experiment Results Summary")
print("="*80)

# Create summary table
summary_data = []
for model_name, results in all_results.items():
    for result in results:
        summary_data.append({
            'Model': model_name,
            'Epochs': result['num_epochs'],
            'Final Test Acc': result['final_test_acc'],
            'Best Test Acc': result['best_test_acc'],
            'Best Epoch': result['best_epoch']
        })

df_summary = pd.DataFrame(summary_data)
print("\nDetailed results:")
print(df_summary.to_string(index=False))

# Find best model for each epoch count
print("\n" + "="*60)
print("Best model for each epoch count:")
print("="*60)
for epochs in epoch_list:
    epoch_data = df_summary[df_summary['Epochs'] == epochs]
    best_idx = epoch_data['Final Test Acc'].idxmax()
    best_row = epoch_data.loc[best_idx]
    print(f"Epochs {epochs}: {best_row['Model']} (Acc: {best_row['Final Test Acc']:.4f})")

# Find overall best configuration
best_overall_idx = df_summary['Final Test Acc'].idxmax()
best_overall = df_summary.loc[best_overall_idx]
print(f"\nOverall best configuration:")
print(f"  Model: {best_overall['Model']}")
print(f"  Epochs: {best_overall['Epochs']}")
print(f"  Test accuracy: {best_overall['Final Test Acc']:.4f}")

# Save results
df_summary.to_csv(os.path.join(trainer.save_dir, 'model_comparison_results.csv'), index=False)
print(f"\nResults saved to: {os.path.join(trainer.save_dir, 'model_comparison_results.csv')}")

print("\nExperiment completed!")