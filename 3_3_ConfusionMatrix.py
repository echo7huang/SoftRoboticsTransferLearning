# Multi
# 0050 to 0010 - Specifically for drawing test set confusion matrix

import pickle
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.feature_selection import SelectKBest, f_classif
import warnings
warnings.filterwarnings('ignore')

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

print(f"Number of 0030 material samples: {len(X_0030)}")
print(f"Number of 0050 material samples: {len(X_0050)}")
print(f"Feature dimension: {X_0030.shape[1]}")
print(f"Number of classes: {len(np.unique(y_original))}")

# -------------------------------------------------------------------------
# Data augmentation functions
# -------------------------------------------------------------------------

def extreme_data_augmentation(X, y, target_samples_per_class=20):
    """Strong data augmentation for very few samples"""
    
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
    
    print(f"Data augmentation complete: {len(X)} -> {len(X_augmented)} samples")
    
    return X_augmented, y_augmented

# -------------------------------------------------------------------------
# Feature processing and selection
# -------------------------------------------------------------------------

# Standardize using RobustScaler
scaler = RobustScaler()
X_0050_scaled = scaler.fit_transform(X_0050)

# Feature selection
n_features = min(50, X_0050.shape[1])  # Select the most important 50 features
feature_selector = SelectKBest(f_classif, k=n_features)
X_0050_selected = feature_selector.fit_transform(X_0050_scaled, y_orig_0050)

# Apply the same processing to 0030 material
X_0030_scaled = scaler.transform(X_0030)
X_0030_selected = feature_selector.transform(X_0030_scaled)

print(f"\nFeature selection complete: {X_0050_scaled.shape[1]} -> {X_0050_selected.shape[1]} features")

# -------------------------------------------------------------------------
# 2. Model definitions (same as original file)
# -------------------------------------------------------------------------

class ImprovedMLP(nn.Module):
    """Improved MLP supporting layer freezing and fine-tuning"""
    def __init__(self, input_dim, hidden_dims, num_classes, dropout=0.5):
        super(ImprovedMLP, self).__init__()
        
        # Feature extractor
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
    """Improved 1D CNN supporting layer freezing and fine-tuning"""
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
    """Transformer encoder supporting layer freezing"""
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
# 3. Trainer class (simplified version)
# -------------------------------------------------------------------------

class TrueFineTuningTrainer:
    """Implement true fine-tuning training strategy"""
    
    def __init__(self, model_class, model_kwargs, save_dir="./pretrained_models"):
        self.model_class = model_class
        self.model_kwargs = model_kwargs
        self.save_dir = save_dir
        import os
        os.makedirs(save_dir, exist_ok=True)
    
    def pretrain_on_source(self, X_source, y_source, model_name, 
                          num_epochs=100, batch_size=32, learning_rate=0.001):
        """Pretrain model on source domain"""
        print(f"\nPretraining {model_name} on source domain (0050 material)")
        
        # Create model
        model = self.model_class(**self.model_kwargs).to(device)
        
        # Prepare data - use all data for training
        train_dataset = TensorDataset(torch.FloatTensor(X_source), torch.LongTensor(y_source))
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                                num_workers=2 if torch.cuda.is_available() else 0,
                                pin_memory=torch.cuda.is_available())
        
        # Training setup
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
        scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)
        
        best_train_acc = 0
        best_model_state = None
        
        # Training loop
        for epoch in range(num_epochs):
            # Train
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
            
            # Save best model
            if train_acc > best_train_acc:
                best_train_acc = train_acc
                best_model_state = model.state_dict().copy()
            
            scheduler.step()
            
            if (epoch + 1) % 20 == 0:
                print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_train_loss:.4f}, "
                      f"Train Acc: {train_acc:.4f}")
        
        # Restore best model
        model.load_state_dict(best_model_state)
        
        # Save pretrained model
        save_path = f"{self.save_dir}/{model_name}_pretrained.pth"
        torch.save({
            'model_state_dict': best_model_state,
            'model_kwargs': self.model_kwargs,
            'best_train_acc': best_train_acc
        }, save_path)
        
        print(f"\nPretraining complete! Best training accuracy: {best_train_acc:.4f}")
        
        return model, best_train_acc
    
    def finetune_on_target(self, X_target, y_target, model_name, pretrained_path,
                          num_epochs=50, base_lr=0.0001, use_augmentation=True):
        """Fine-tune model on target domain (simplified version using progressive unfreezing)"""
        print(f"\nFine-tuning {model_name} on target domain (0030 material)")
        
        # Load pretrained model
        checkpoint = torch.load(pretrained_path, map_location=device)
        model = self.model_class(**self.model_kwargs).to(device)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # Data augmentation
        if use_augmentation:
            X_train_aug, y_train_aug = extreme_data_augmentation(X_target, y_target, target_samples_per_class=20)
        else:
            X_train_aug, y_train_aug = X_target, y_target
        
        train_dataset = TensorDataset(torch.FloatTensor(X_train_aug), torch.LongTensor(y_train_aug))
        train_loader = DataLoader(train_dataset, batch_size=min(32, len(X_train_aug)), shuffle=True,
                                num_workers=2 if torch.cuda.is_available() else 0,
                                pin_memory=torch.cuda.is_available())
        
        # Progressive unfreezing training
        criterion = nn.CrossEntropyLoss()
        
        # Stage 1: Train classifier only
        if isinstance(model, ImprovedCNN1D):
            model.freeze_all_but_classifier()
        elif isinstance(model, ImprovedMLP):
            model.freeze_feature_extractor()
        elif isinstance(model, TransformerEncoder):
            model.freeze_transformer()
        
        optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), 
                               lr=base_lr * 10, weight_decay=1e-4)
        
        # Simplified training loop
        for epoch in range(num_epochs):
            model.train()
            for inputs, targets in train_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()
        
        return model

# -------------------------------------------------------------------------
# 4. Main experiment workflow - Draw confusion matrix
# -------------------------------------------------------------------------

# Get input dimension and number of classes
input_dim = X_0050_selected.shape[1]
num_classes = len(np.unique(y_original))

# Define model configurations
models_config = [
    ("ImprovedMLP", ImprovedMLP, {
        "input_dim": input_dim,
        "hidden_dims": [256, 128, 64],
        "num_classes": num_classes,
        "dropout": 0.5
    }),
    ("ImprovedCNN1D", ImprovedCNN1D, {
        "input_dim": input_dim,
        "num_classes": num_classes,
        "dropout": 0.5
    }),
    ("Transformer", TransformerEncoder, {
        "input_dim": input_dim,
        "num_classes": num_classes,
        "hidden_dim": 128,
        "num_heads": 4,
        "num_layers": 3,
        "dropout": 0.5
    })
]

# Set experiment parameters
n_samples_per_class = 5  # Use 5 samples per class for fine-tuning
use_augmentation = True

# Prepare fine-tuning and test data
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

print(f"\nFine-tuning set: {len(X_0030_finetune)} samples")
print(f"Test set: {len(X_0030_test)} samples")

# Train and draw confusion matrix for each model
for model_name, model_class, model_kwargs in models_config:
    print(f"\n{'='*80}")
    print(f"Processing model: {model_name}")
    print(f"{'='*80}")
    
    # Create trainer
    trainer = TrueFineTuningTrainer(model_class, model_kwargs)
    
    # 1. Pretrain
    pretrained_model, pretrain_acc = trainer.pretrain_on_source(
        X_0050_selected, y_orig_0050, model_name, num_epochs=100
    )
    
    # 2. Fine-tune
    pretrained_path = f"./pretrained_models/{model_name}_pretrained.pth"
    finetuned_model = trainer.finetune_on_target(
        X_0030_finetune, y_0030_finetune, model_name, 
        pretrained_path, num_epochs=50, use_augmentation=use_augmentation
    )
    
    # 3. Evaluate on test set and draw confusion matrix
    finetuned_model.eval()
    
    test_dataset = TensorDataset(
        torch.FloatTensor(X_0030_test), 
        torch.LongTensor(y_0030_test)
    )
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False,
                           num_workers=2 if torch.cuda.is_available() else 0,
                           pin_memory=torch.cuda.is_available())
    
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = finetuned_model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            
            all_predictions.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
    
    # Calculate accuracy
    test_accuracy = accuracy_score(all_targets, all_predictions)
    print(f"Test accuracy: {test_accuracy:.4f}")
    
    # Generate classification report
    report = classification_report(all_targets, all_predictions, 
                                 target_names=[original_categories[i] for i in unique_0030],
                                 digits=4)
    print("\nClassification report:")
    print(report)
    
    # Draw confusion matrix
    cm = confusion_matrix(all_targets, all_predictions)
    
    # Create figure
    plt.figure(figsize=(12, 10))
    
    # Use actual existing class labels
    class_labels = [original_categories[i] for i in unique_0030]
    
    # Draw heatmap
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_labels, 
                yticklabels=class_labels,
                cbar_kws={'label': 'Count'})
    
    plt.title(f'{model_name} - Confusion Matrix (Test Set)\nAccuracy: {test_accuracy:.4f}', fontsize=16)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save image
    filename = f'confusion_matrix_{model_name}_test.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Confusion matrix saved to: {filename}")
    
    # Additionally: Calculate and display precision and recall for each class
    print("\nPerformance metrics for each class:")
    print(f"{'Class':<15} {'Precision':>10} {'Recall':>10} {'F1-Score':>10}")
    print("-" * 50)
    
    for i, cls_idx in enumerate(unique_0030):
        # Calculate precision and recall for each class
        true_positives = cm[i, i]
        false_positives = cm[:, i].sum() - true_positives
        false_negatives = cm[i, :].sum() - true_positives
        
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        print(f"{original_categories[cls_idx]:<15} {precision:>10.4f} {recall:>10.4f} {f1:>10.4f}")
    
    # Save detailed report
    report_filename = f"classification_report_{model_name}_confusion_matrix.txt"
    with open(report_filename, 'w', encoding='utf-8') as f:
        f.write(f"{model_name} - Test Set Performance Report\n")
        f.write("="*60 + "\n")
        f.write(f"Test accuracy: {test_accuracy:.4f}\n")
        f.write(f"Pretrain accuracy (0050 material): {pretrain_acc:.4f}\n\n")
        f.write("Classification report:\n")
        f.write(report)
        f.write("\n\nConfusion matrix:\n")
        f.write(str(cm))
    print(f"Detailed report saved to: {report_filename}")

# Create a comprehensive confusion matrix comparison figure
fig, axes = plt.subplots(1, 3, figsize=(20, 6))
fig.suptitle('Confusion Matrices Comparison - All Models', fontsize=16)

# Re-run a simplified version to collect all confusion matrices
all_cms = []
all_accs = []

for idx, (model_name, model_class, model_kwargs) in enumerate(models_config):
    # Load saved model (assuming already trained)
    try:
        checkpoint = torch.load(f"./pretrained_models/{model_name}_pretrained.pth", map_location=device)
        model = model_class(**model_kwargs).to(device)
        
        # Simplified fine-tuning process
        trainer = TrueFineTuningTrainer(model_class, model_kwargs)
        finetuned_model = trainer.finetune_on_target(
            X_0030_finetune, y_0030_finetune, model_name, 
            f"./pretrained_models/{model_name}_pretrained.pth", 
            num_epochs=50, use_augmentation=use_augmentation
        )
        
        # Evaluate
        finetuned_model.eval()
        test_dataset = TensorDataset(torch.FloatTensor(X_0030_test), torch.LongTensor(y_0030_test))
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
        
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = finetuned_model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                all_predictions.extend(predicted.cpu().numpy())
                all_targets.extend(targets.cpu().numpy())
        
        cm = confusion_matrix(all_targets, all_predictions)
        acc = accuracy_score(all_targets, all_predictions)
        
        all_cms.append(cm)
        all_accs.append(acc)
        
        # Draw subplot
        ax = axes[idx]
        class_labels = [original_categories[i] for i in unique_0030]
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=class_labels, 
                    yticklabels=class_labels,
                    cbar=True, ax=ax)
        ax.set_title(f'{model_name}\nAccuracy: {acc:.4f}')
        ax.set_xlabel('Predicted')
        ax.set_ylabel('True')
        
    except Exception as e:
        print(f"Error processing {model_name}: {e}")
        continue

plt.tight_layout()
plt.savefig('all_confusion_matrices_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print("\nComprehensive confusion matrix comparison saved to: all_confusion_matrices_comparison.png")

print("\nAll model confusion matrices drawing complete!")