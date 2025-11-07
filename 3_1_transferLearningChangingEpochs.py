# Multi
# 0050 to 0010 - Testing the impact of different epoch numbers

import pickle
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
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

# Set random seeds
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

print(f"Number of 0030 material samples: {len(X_0030)}")
print(f"Number of 0050 material samples: {len(X_0050)}")
print(f"Feature dimensions: {X_0030.shape[1]}")
print(f"Number of classes: {len(np.unique(y_original))}")

# -------------------------------------------------------------------------
# Data augmentation functions
# -------------------------------------------------------------------------

def extreme_data_augmentation(X, y, target_samples_per_class=20):
    """Powerful data augmentation for extremely small samples"""
    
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
        
        print(f"  Class {cls}: {current_count} original samples, need to generate {needed} samples")
        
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
# 2. Model definition (same as original file)
# -------------------------------------------------------------------------

class ImprovedCNN1D(nn.Module):
    """Improved 1D CNN with layer freezing and fine-tuning support"""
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
        """Freeze all layers except the classifier"""
        for conv_block in self.conv_blocks:
            for param in conv_block.parameters():
                param.requires_grad = False

# -------------------------------------------------------------------------
# 3. Specialized Epoch Experiment Trainer
# -------------------------------------------------------------------------

class EpochExperimentTrainer:
    """Test the impact of different epoch numbers"""
    
    def __init__(self, model_class, model_kwargs, save_dir="./epoch_experiments"):
        self.model_class = model_class
        self.model_kwargs = model_kwargs
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
    
    def train_with_different_epochs(self, X_source, y_source, X_target_train, y_target_train,
                                  X_target_test, y_target_test, model_name,
                                  epoch_list=[50, 100, 150, 200, 250, 300, 350, 400],
                                  batch_size=32, learning_rate=0.001):
        """Train models with different numbers of epochs"""
        
        results = []
        
        for num_epochs in epoch_list:
            print(f"\n{'='*80}")
            print(f"Training {model_name} - Epochs: {num_epochs}")
            print(f"{'='*80}")
            
            # Create new model
            model = self.model_class(**self.model_kwargs).to(device)
            
            # Prepare data
            # Combine source and target domain training data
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
                avg_train_loss = train_loss / len(train_loader)
                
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
                
                if (epoch + 1) % 20 == 0 or epoch == 0:
                    print(f"Epoch [{epoch+1}/{num_epochs}], "
                          f"Train Loss: {avg_train_loss:.4f}, "
                          f"Train Acc: {train_acc:.4f}, "
                          f"Test Acc: {test_acc:.4f}")
            
            # Final evaluation
            final_test_acc = test_history[-1]
            best_test_acc = max(test_history)
            best_epoch = test_history.index(best_test_acc) + 1
            
            # Generate confusion matrix
            cm = confusion_matrix(test_targets, test_predictions)
            
            # Calculate classification report
            unique_test_classes = np.unique(y_target_test)
            report = classification_report(test_targets, test_predictions, 
                                         target_names=[original_categories[i] for i in unique_test_classes],
                                         output_dict=True)
            
            # Save results
            result = {
                'num_epochs': num_epochs,
                'final_test_acc': final_test_acc,
                'best_test_acc': best_test_acc,
                'best_epoch': best_epoch,
                'train_history': train_history,
                'test_history': test_history,
                'confusion_matrix': cm,
                'classification_report': report,
                'model_state': model.state_dict()
            }
            
            results.append(result)
            
            # Save model
            save_path = os.path.join(self.save_dir, f"{model_name}_epochs_{num_epochs}.pth")
            torch.save({
                'model_state_dict': model.state_dict(),
                'num_epochs': num_epochs,
                'test_acc': final_test_acc,
                'train_history': train_history,
                'test_history': test_history
            }, save_path)
            
            # Plot and save confusion matrix
            plt.figure(figsize=(10, 8))
            class_labels = [original_categories[i] for i in unique_test_classes]
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       xticklabels=class_labels, 
                       yticklabels=class_labels)
            plt.title(f'{model_name} - Epochs: {num_epochs}\nTest Accuracy: {final_test_acc:.4f}')
            plt.xlabel('Predicted Label')
            plt.ylabel('True Label')
            plt.tight_layout()
            plt.savefig(os.path.join(self.save_dir, f'confusion_heatmap_epoch_{num_epochs}.png'), 
                       dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"\nEpochs {num_epochs} completed:")
            print(f"  Final test accuracy: {final_test_acc:.4f}")
            print(f"  Best test accuracy: {best_test_acc:.4f} (Epoch {best_epoch})")
        
        return results
    
    def plot_epoch_comparison(self, results, model_name):
        """Plot performance comparison for different epochs"""
        
        # 1. Accuracy curve vs Epochs
        plt.figure(figsize=(12, 6))
        
        epochs_list = [r['num_epochs'] for r in results]
        final_accs = [r['final_test_acc'] for r in results]
        best_accs = [r['best_test_acc'] for r in results]
        
        plt.subplot(1, 2, 1)
        plt.plot(epochs_list, final_accs, 'o-', label='Final Test Acc', linewidth=2, markersize=8)
        plt.plot(epochs_list, best_accs, 's--', label='Best Test Acc', linewidth=2, markersize=6)
        plt.xlabel('Number of Epochs', fontsize=12)
        plt.ylabel('Test Accuracy', fontsize=12)
        plt.title(f'{model_name} - Test Accuracy vs Epochs', fontsize=14)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xticks(epochs_list)
        
        # Add value labels
        for i, (e, acc) in enumerate(zip(epochs_list, final_accs)):
            plt.text(e, acc + 0.005, f'{acc:.3f}', ha='center', va='bottom', fontsize=9)
        
        # 2. Training history comparison
        plt.subplot(1, 2, 2)
        colors = plt.cm.viridis(np.linspace(0, 1, len(results)))
        
        for i, result in enumerate(results):
            epoch_range = range(1, result['num_epochs'] + 1)
            plt.plot(epoch_range, result['test_history'], 
                    label=f"{result['num_epochs']} epochs", 
                    color=colors[i], alpha=0.7)
        
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Test Accuracy', fontsize=12)
        plt.title(f'{model_name} - Training Progress', fontsize=14)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, f'{model_name}_epoch_comparison.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Create performance heatmap
        # Extract various metrics
        metrics_data = []
        for result in results:
            report = result['classification_report']
            metrics_data.append({
                'Epochs': result['num_epochs'],
                'Test Acc': result['final_test_acc'],
                'Macro Precision': report['macro avg']['precision'],
                'Macro Recall': report['macro avg']['recall'],
                'Macro F1': report['macro avg']['f1-score']
            })
        
        df_metrics = pd.DataFrame(metrics_data)
        
        # Plot heatmap
        plt.figure(figsize=(10, 6))
        
        # Transpose data so epochs are columns
        pivot_df = df_metrics.set_index('Epochs').T
        
        sns.heatmap(pivot_df, annot=True, fmt='.3f', cmap='YlOrRd', 
                   cbar_kws={'label': 'Score'})
        plt.title(f'{model_name} - Performance Metrics Heatmap', fontsize=14)
        plt.xlabel('Number of Epochs', fontsize=12)
        plt.ylabel('Metrics', fontsize=12)
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, f'{model_name}_metrics_heatmap.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        return df_metrics

# -------------------------------------------------------------------------
# 4. Main experiment flow
# -------------------------------------------------------------------------

# Get input dimensions and number of classes
input_dim = X_0050_selected.shape[1]
num_classes = len(np.unique(y_original))

# Prepare data
# Use 5 samples per class for fine-tuning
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

# Define epoch numbers to test
epoch_list = [50, 100, 150, 200, 250, 300, 350, 400, 500]

# Use only CNN model for experiments (as it usually performs best)
model_config = {
    "name": "ImprovedCNN1D",
    "class": ImprovedCNN1D,
    "kwargs": {
        "input_dim": input_dim,
        "num_classes": num_classes,
        "dropout": 0.5
    }
}

# Create trainer
trainer = EpochExperimentTrainer(model_config["class"], model_config["kwargs"])

# Run experiments
results = trainer.train_with_different_epochs(
    X_0050_selected, y_orig_0050,  # Source domain data
    X_0030_finetune_aug, y_0030_finetune_aug,  # Target domain training data (augmented)
    X_0030_test, y_0030_test,  # Target domain test data
    model_config["name"],
    epoch_list=epoch_list,
    batch_size=32,
    learning_rate=0.001
)

# Plot comparison charts
df_metrics = trainer.plot_epoch_comparison(results, model_config["name"])

# Print summary
print("\n" + "="*80)
print("Epoch Experiment Results Summary")
print("="*80)
print(df_metrics.to_string())

# Find best epoch number
best_idx = df_metrics['Test Acc'].idxmax()
best_epochs = df_metrics.loc[best_idx, 'Epochs']
best_acc = df_metrics.loc[best_idx, 'Test Acc']

print(f"\nBest number of epochs: {best_epochs}")
print(f"Best test accuracy: {best_acc:.4f}")

# Save detailed results
results_summary = {
    'model_name': model_config["name"],
    'epoch_list': epoch_list,
    'results': results,
    'metrics_df': df_metrics,
    'best_epochs': best_epochs,
    'best_accuracy': best_acc
}

with open(os.path.join(trainer.save_dir, 'epoch_experiment_results.pkl'), 'wb') as f:
    pickle.dump(results_summary, f)

# Create final comparison charts
plt.figure(figsize=(15, 10))

# Subplot 1: Accuracy curve
plt.subplot(2, 2, 1)
epochs_list = df_metrics['Epochs'].values
test_accs = df_metrics['Test Acc'].values
plt.plot(epochs_list, test_accs, 'o-', linewidth=2, markersize=8)
plt.xlabel('Number of Epochs')
plt.ylabel('Test Accuracy')
plt.title('Test Accuracy vs Number of Epochs')
plt.grid(True, alpha=0.3)
plt.xticks(epochs_list)

# Mark best point
plt.scatter([best_epochs], [best_acc], color='red', s=200, zorder=5)
plt.annotate(f'Best: {best_acc:.3f}', 
            xy=(best_epochs, best_acc), 
            xytext=(best_epochs+20, best_acc-0.02),
            arrowprops=dict(arrowstyle='->', color='red'))

# Subplot 2: F1 score curve
plt.subplot(2, 2, 2)
f1_scores = df_metrics['Macro F1'].values
plt.plot(epochs_list, f1_scores, 's-', linewidth=2, markersize=8, color='green')
plt.xlabel('Number of Epochs')
plt.ylabel('Macro F1 Score')
plt.title('Macro F1 Score vs Number of Epochs')
plt.grid(True, alpha=0.3)
plt.xticks(epochs_list)

# Subplot 3: Precision and Recall
plt.subplot(2, 2, 3)
precisions = df_metrics['Macro Precision'].values
recalls = df_metrics['Macro Recall'].values
plt.plot(epochs_list, precisions, '^-', label='Precision', linewidth=2, markersize=8)
plt.plot(epochs_list, recalls, 'v-', label='Recall', linewidth=2, markersize=8)
plt.xlabel('Number of Epochs')
plt.ylabel('Score')
plt.title('Precision and Recall vs Number of Epochs')
plt.legend()
plt.grid(True, alpha=0.3)
plt.xticks(epochs_list)

# Subplot 4: Training efficiency analysis (accuracy improvement vs training time)
plt.subplot(2, 2, 4)
# Calculate accuracy improvement relative to 50 epochs
base_acc = test_accs[0]
acc_improvements = [(acc - base_acc) / base_acc * 100 for acc in test_accs]
# Training time relative ratio (assuming proportional to epoch number)
time_ratios = [e / epoch_list[0] for e in epoch_list]

plt.scatter(time_ratios, acc_improvements, s=100)
for i, (x, y, e) in enumerate(zip(time_ratios, acc_improvements, epoch_list)):
    plt.annotate(f'{e}', (x, y), xytext=(5, 5), textcoords='offset points')

plt.xlabel('Relative Training Time (vs 50 epochs)')
plt.ylabel('Accuracy Improvement (%)')
plt.title('Training Efficiency Analysis')
plt.grid(True, alpha=0.3)
plt.axhline(y=0, color='k', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig(os.path.join(trainer.save_dir, 'epoch_analysis_summary.png'), 
           dpi=300, bbox_inches='tight')
plt.close()

print(f"\nAll results saved to directory: {trainer.save_dir}")
print("\nExperiment completed!")