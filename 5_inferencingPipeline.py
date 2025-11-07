import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for Linux compatibility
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
import sys
import os
from datetime import datetime
import io

# CatchAllOutput
class SilentOutput:
    def write(self, obj):
        pass
    
    def flush(self):
        pass

# Create output redirection class
class Tee:
    def __init__(self, *files):
        self.files = files
    
    def write(self, obj):
        for f in self.files:
            f.write(obj)
            f.flush()  # Flush buffer immediately
    
    def flush(self):
        for f in self.files:
            f.flush()

# Set up output redirection
output_filename = f"experiment_output_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"

# Open file and set up redirection - write to file only, no terminal output
log_file = open(output_filename, 'w', encoding='utf-8')
original_stdout = sys.stdout
silent_output = SilentOutput()
sys.stdout = Tee(silent_output, log_file)  # Modified here, using silent output

# Record experiment start time
print(f"Experiment start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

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
            
        # Calculate needed samples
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

# Use RobustScaler for standardization
scaler = RobustScaler()
X_0050_scaled = scaler.fit_transform(X_0050)

# Feature selection
n_features = min(50, X_0050.shape[1])  # Select top 50 features
feature_selector = SelectKBest(f_classif, k=n_features)
X_0050_selected = feature_selector.fit_transform(X_0050_scaled, y_orig_0050)

# Apply same processing to 0030 material
X_0030_scaled = scaler.transform(X_0030)
X_0030_selected = feature_selector.transform(X_0030_scaled)

print(f"\nFeature selection completed: {X_0050_scaled.shape[1]} -> {X_0050_selected.shape[1]} features")

# -------------------------------------------------------------------------
# 2. Improved neural network models (supporting layer freezing)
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
        
        # Classifier (separate for fine-tuning)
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
    
    def get_num_layers(self):
        """Get number of layers"""
        return len(self.feature_extractor) + 1  # +1 for classifier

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
        
        # Classification head (separate for fine-tuning)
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
        """Freeze first num_blocks_to_freeze convolutional blocks"""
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
# 3. True fine-tuning training strategy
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
        print(f"\n{'='*160}")
        print(f"Pretraining {model_name} on source domain (0050 material)")
        print(f"{'='*160}")
        
        # Create model
        model = self.model_class(**self.model_kwargs).to(device)
        
        # Prepare data - use all data for training
        train_dataset = TensorDataset(torch.FloatTensor(X_source), torch.LongTensor(y_source))
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        # Training setup
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
        scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)
        
        best_train_acc = 0
        best_model_state = None
        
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
            'best_train_acc': best_train_acc,
            'scaler_center': scaler.center_.tolist(),
            'scaler_scale': scaler.scale_.tolist(),
            'feature_selector_support': feature_selector.get_support().tolist()
        }, save_path)
        
        print(f"\nPretraining completed! Best training accuracy: {best_train_acc:.4f}")
        print(f"Model saved to: {save_path}")
        
        return model, best_train_acc
    
    def finetune_on_target(self, X_target, y_target, model_name, pretrained_path,
                          finetune_strategy='gradual', num_epochs=50, 
                          batch_size=32, base_lr=0.0001, use_augmentation=True,
                          target_samples_per_class=20):
        """Fine-tune model on target domain"""
        print(f"\n{'='*160}")
        print(f"Fine-tuning {model_name} on target domain (0030 material)")
        print(f"Strategy: {finetune_strategy}")
        print(f"Data augmentation: {'Enabled' if use_augmentation else 'Disabled'}")
        print(f"{'='*160}")
        
        # Load pretrained model
        checkpoint = torch.load(pretrained_path, map_location=device)
        model = self.model_class(**self.model_kwargs).to(device)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # Prepare data
        unique_classes, class_counts = np.unique(y_target, return_counts=True)
        
        print(f"Class distribution in fine-tuning dataset: {dict(zip(unique_classes, class_counts))}")
        
        # Data augmentation
        if use_augmentation:
            X_train_aug, y_train_aug = extreme_data_augmentation(
                X_target, y_target, target_samples_per_class=target_samples_per_class
            )
            print(f"After augmentation, fine-tuning set: {len(X_train_aug)} samples")
        else:
            X_train_aug, y_train_aug = X_target, y_target
            print(f"No data augmentation used, fine-tuning set: {len(X_train_aug)} samples")
        
        train_dataset = TensorDataset(torch.FloatTensor(X_train_aug), torch.LongTensor(y_train_aug))
        train_loader = DataLoader(train_dataset, batch_size=min(batch_size, len(X_train_aug)), shuffle=True)
        
        if finetune_strategy == 'full':
            # Strategy 1: Full fine-tuning (all layers trainable, but with small learning rate)
            results = self._full_finetune(model, train_loader, 
                                        num_epochs, base_lr)
        
        elif finetune_strategy == 'gradual':
            # Strategy 2: Gradual unfreezing
            results = self._gradual_unfreeze(model, train_loader, 
                                           model_name, num_epochs, base_lr)
        
        elif finetune_strategy == 'classifier_only':
            # Strategy 3: Train classifier only
            results = self._classifier_only(model, train_loader, 
                                          model_name, num_epochs, base_lr)
        
        else:
            raise ValueError(f"Unknown finetune strategy: {finetune_strategy}")
        
        return results
    
    def _full_finetune(self, model, train_loader, num_epochs, base_lr):
        """Full fine-tuning: all layers trainable"""
        print("\nUsing full fine-tuning strategy...")
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1e-4)
        scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
        
        return self._train_loop(model, train_loader, criterion, 
                               optimizer, scheduler, num_epochs)
    
    def _gradual_unfreeze(self, model, train_loader, model_name, 
                         num_epochs, base_lr):
        """Gradual unfreezing: start from classifier, gradually unfreeze more layers"""
        print("\nUsing gradual unfreezing strategy...")
        
        criterion = nn.CrossEntropyLoss()
        all_results = []
        
        # Stage 1: Train classifier only
        print("\nStage 1: Train classifier only (25 epochs)")
        if isinstance(model, ImprovedCNN1D):
            model.freeze_all_but_classifier()
        elif isinstance(model, ImprovedMLP):
            model.freeze_feature_extractor()
        elif isinstance(model, TransformerEncoder):
            model.freeze_transformer()
        
        optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), 
                               lr=base_lr * 10, weight_decay=1e-4)
        scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)
        
        results = self._train_loop(model, train_loader, criterion, 
                                  optimizer, scheduler, num_epochs=25)
        all_results.extend(results['history'])
        
        # Stage 2: Unfreeze partial layers
        if isinstance(model, ImprovedCNN1D):
            print("\nStage 2: Unfreeze last 2 convolutional blocks (50 epochs)")
            model.unfreeze_all_conv_blocks()
            model.freeze_conv_blocks(2)  # Freeze first 2, unfreeze last 2
        elif isinstance(model, ImprovedMLP):
            print("\nStage 2: Unfreeze all feature extractors (50 epochs)")
            model.unfreeze_feature_extractor()
        elif isinstance(model, TransformerEncoder):
            print("\nStage 2: Unfreeze Transformer (50 epochs)")
            model.unfreeze_transformer()
        
        optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), 
                               lr=base_lr, weight_decay=1e-4)
        scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
        
        results = self._train_loop(model, train_loader, criterion, 
                                  optimizer, scheduler, num_epochs=50)
        all_results.extend(results['history'])
        
        # Stage 3: Unfreeze all layers (if applicable)
        if isinstance(model, ImprovedCNN1D):
            print("\nStage 3: Unfreeze all layers (50 epochs)")
            model.unfreeze_all_conv_blocks()
            
            optimizer = optim.AdamW(model.parameters(), lr=base_lr * 0.1, weight_decay=1e-4)
            scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
            
            results = self._train_loop(model, train_loader, criterion, 
                                      optimizer, scheduler, num_epochs=50)
            all_results.extend(results['history'])
        
        return {
            'model': results['model'],
            'best_val_acc': results['best_val_acc'],
            'history': all_results
        }
    
    def _classifier_only(self, model, train_loader, model_name, 
                        num_epochs, base_lr):
        """Train classifier only"""
        print("\nUsing classifier-only training strategy...")
        
        # Freeze feature extractor
        if isinstance(model, ImprovedCNN1D):
            model.freeze_all_but_classifier()
        elif isinstance(model, ImprovedMLP):
            model.freeze_feature_extractor()
        elif isinstance(model, TransformerEncoder):
            model.freeze_transformer()
        
        criterion = nn.CrossEntropyLoss()
        # Only optimize trainable parameters
        optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), 
                               lr=base_lr * 10, weight_decay=1e-4)
        scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
        
        return self._train_loop(model, train_loader, criterion, 
                               optimizer, scheduler, num_epochs)
    
    def _train_loop(self, model, train_loader, criterion, 
                   optimizer, scheduler, num_epochs):
        """General training loop"""
        best_train_acc = 0
        best_model_state = None
        history = []
        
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
            
            history.append({
                'epoch': epoch,
                'train_loss': avg_train_loss,
                'train_acc': train_acc
            })
            
            # Update learning rate
            if isinstance(scheduler, ReduceLROnPlateau):
                scheduler.step(train_acc)
            else:
                scheduler.step()
            
            # Save best model
            if train_acc > best_train_acc:
                best_train_acc = train_acc
                best_model_state = model.state_dict().copy()
            
            if (epoch + 1) % 5 == 0:
                current_lr = optimizer.param_groups[0]['lr']
                print(f"Epoch [{epoch+1}/{num_epochs}], "
                      f"Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.4f}, "
                      f"LR: {current_lr:.6f}")
        
        # Restore best model
        if best_model_state is not None:
            model.load_state_dict(best_model_state)
        
        return {
            'model': model,
            'best_val_acc': best_train_acc,  # Keep interface compatibility, but actually training accuracy
            'history': history
        }

# -------------------------------------------------------------------------
# 4. Execute fine-tuning experiments with different sample sizes
# -------------------------------------------------------------------------

# Get input dimension and number of classes
input_dim = X_0050_selected.shape[1]
num_classes = len(np.unique(y_original))

# Define model configurations - use only the best models and strategies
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

# Use only the best strategy
best_strategy = 'gradual'  # Based on your description, gradual unfreezing usually works best
use_augmentation = True  # Use data augmentation

# Different fine-tuning sample sizes (will be adjusted per model type in the loop)
samples_per_class_list = [1, 2, 3, 4, 5, 6, 7, 8]

# Store results
sample_size_results = []

# First check class distribution in 0030 material
unique_0030, counts_0030 = np.unique(y_orig_0030, return_counts=True)
print(f"\nClass distribution in 0030 material:")
for cls, cnt in zip(unique_0030, counts_0030):
    print(f"  Class {cls} ({original_categories[cls]}): {cnt} samples")

# ========== Main modification: fixed test sample ==========
# Fix the first sample of 0030 material as test sample
fixed_test_index = 0
X_0030_test_fixed = X_0030_selected[fixed_test_index:fixed_test_index+1]
y_0030_test_fixed = y_orig_0030[fixed_test_index:fixed_test_index+1]

print(f"\nFixed test sample information:")
print(f"Test sample index: {fixed_test_index}")
print(f"Test sample label: {y_0030_test_fixed[0]} ({original_categories[y_0030_test_fixed[0]]})")

# Samples available for fine-tuning (starting from the 2nd sample)
X_0030_available = X_0030_selected[1:]  # Starting from index 1
y_0030_available = y_orig_0030[1:]

print(f"\nNumber of samples available for fine-tuning: {len(X_0030_available)}")
unique_available, counts_available = np.unique(y_0030_available, return_counts=True)
print(f"Class distribution in available samples:")
for cls, cnt in zip(unique_available, counts_available):
    print(f"  Class {cls} ({original_categories[cls]}): {cnt} samples")
# ========== End of main modification ==========

# Store results for specific models and sample sizes
cnn_3samples_result = None
transformer_2samples_result = None

# Experiment with each model
for model_name, model_class, model_kwargs in models_config:
    print(f"\n{'='*80}")
    print(f"Experimenting with model: {model_name}")
    print(f"{'='*80}")
    
    # Set different sample size lists based on model type
    if model_name == "ImprovedMLP":
        # MLP model may have class mismatch issues, test only 1-5 samples
        model_samples_per_class_list = [1, 2, 3, 4, 5]
        print("Note: ImprovedMLP model only tests 1-5 samples/class to avoid class mismatch issues")
    else:
        # Other models test full 1-8 samples
        model_samples_per_class_list = [1, 2, 3, 4, 5, 6, 7, 8]
    
    # Create trainer
    trainer = TrueFineTuningTrainer(model_class, model_kwargs)
    
    # 1. Pretraining (only needs to be done once)
    pretrained_model, pretrain_acc = trainer.pretrain_on_source(
        X_0050_selected, y_orig_0050, model_name, num_epochs=250
    )
    
    # Store results for each sample size
    model_sample_results = []
    
    # 2. Fine-tune with different sample sizes
    for n_samples in model_samples_per_class_list:
        print(f"\n\n{'*'*60}")
        print(f"Testing fine-tuning performance with {n_samples} samples per class")
        print(f"{'*'*60}")
        
        # ========== Modified data splitting ==========
        # Select fine-tuning samples by class from available samples
        finetune_indices = []
        
        # Iterate through each class
        for cls in unique_available:
            # Find all indices of this class in available samples
            class_indices = np.where(y_0030_available == cls)[0]
            
            # Select first n samples per class for fine-tuning
            samples_to_take = min(n_samples, len(class_indices))
            
            if samples_to_take < n_samples:
                print(f"Warning: Class {cls} has only {len(class_indices)} samples in available samples, less than requested {n_samples}")
            
            finetune_class_indices = class_indices[:samples_to_take]
            finetune_indices.extend(finetune_class_indices)
        
        # Convert to numpy array
        finetune_indices = np.array(sorted(finetune_indices))
        
        # Ensure we have fine-tuning data
        if len(finetune_indices) == 0:
            print(f"Skipping n_samples={n_samples}, no fine-tuning data available")
            continue
        
        # Get fine-tuning data
        X_0030_finetune = X_0030_available[finetune_indices]
        y_0030_finetune = y_0030_available[finetune_indices]
        
        print(f"Fine-tuning set: {len(X_0030_finetune)} samples")
        print(f"Test set: Fixed 1 sample (index 0)")
        # ========== End of modified data splitting ==========
        
        try:
            # Fine-tuning
            pretrained_path = f"./pretrained_models/{model_name}_pretrained.pth"
            finetune_results = trainer.finetune_on_target(
                X_0030_finetune, y_0030_finetune, model_name, 
                pretrained_path, finetune_strategy=best_strategy,
                num_epochs=125, base_lr=0.0001, 
                use_augmentation=use_augmentation,
                target_samples_per_class=20
            )
            
            # Evaluate on fixed test sample
            model = finetune_results['model']
            model.eval()
            
            test_dataset = TensorDataset(
                torch.FloatTensor(X_0030_test_fixed), 
                torch.LongTensor(y_0030_test_fixed)
            )
            test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
            
            all_predictions = []
            all_targets = []
            
            with torch.no_grad():
                for inputs, targets in test_loader:
                    inputs, targets = inputs.to(device), targets.to(device)
                    outputs = model(inputs)
                    _, predicted = torch.max(outputs.data, 1)
                    
                    all_predictions.extend(predicted.cpu().numpy())
                    all_targets.extend(targets.cpu().numpy())
            
            # Get prediction results and true labels
            predicted_label = all_predictions[0]
            true_label = all_targets[0]
            
            # Record 1D CNN model results with 3 samples
            if model_name == "ImprovedCNN1D" and n_samples == 3:
                cnn_3samples_result = {
                    'predicted_label': predicted_label,
                    'true_label': true_label
                }
            
            # Record Transformer model results with 2 samples
            if model_name == "Transformer" and n_samples == 2:
                transformer_2samples_result = {
                    'predicted_label': predicted_label,
                    'true_label': true_label
                }
            
            print(f"\nTest results for fixed test sample (index 0):")
            print(f"Model predicted label: {predicted_label}")
            print(f"True label: {true_label}")
            print(f"Prediction correct: {'Yes' if predicted_label == true_label else 'No'}")
            
            # Output class names if available
            if predicted_label < len(original_categories):
                print(f"Predicted class name: {original_categories[predicted_label]}")
            if true_label < len(original_categories):
                print(f"True class name: {original_categories[true_label]}")
            
            # Output prediction probability distribution for this sample
            with torch.no_grad():
                inputs_tensor = torch.FloatTensor(X_0030_test_fixed).to(device)
                outputs = model(inputs_tensor)
                probabilities = torch.softmax(outputs, dim=1)
                probs = probabilities.cpu().numpy()[0]
                
                print(f"\nPrediction probability distribution:")
                for i, prob in enumerate(probs):
                    if i < len(original_categories):
                        print(f"  Class {i} ({original_categories[i]}): {prob:.4f}")
                    else:
                        print(f"  Class {i}: {prob:.4f}")
            
            # Still calculate overall test accuracy (based on single sample)
            test_accuracy = accuracy_score(all_targets, all_predictions)
            
            # Since there's only one sample, don't generate detailed classification report
            print(f"\nTest accuracy (based on fixed single sample): {test_accuracy:.4f}")
            
            print(f"\nResults summary:")
            print(f"Fine-tuning samples per class: {n_samples}")
            print(f"Pretrain accuracy (0050 material): {pretrain_acc:.4f}")
            print(f"Fine-tuning train accuracy: {finetune_results['best_val_acc']:.4f}")
            print(f"Test accuracy (fixed sample): {test_accuracy:.4f}")
            
            # Show detailed information for n_samples=5
            if n_samples == 5:
                print(f"\n{'='*60}")
                print(f"{model_name} - Detailed test information with 5 samples per class:")
                print(f"{'='*60}")
                print(f"Fixed test sample index: 0")
                print(f"True label of test sample: {true_label} ({original_categories[true_label]})")
                print(f"Model predicted label: {predicted_label} ({original_categories[predicted_label]})")
                print(f"Prediction probability: {probs[predicted_label]:.4f}")
                
                # Save detailed report to file
                report_filename = f"fixed_sample_test_{model_name}_5samples.txt"
                with open(report_filename, 'w', encoding='utf-8') as f:
                    f.write(f"{model_name} - Fixed sample test results with 5 samples per class\n")
                    f.write("="*60 + "\n")
                    f.write(f"Fixed test sample index: 0\n")
                    f.write(f"Test accuracy: {test_accuracy:.4f}\n")
                    f.write(f"Fine-tuning train accuracy: {finetune_results['best_val_acc']:.4f}\n")
                    f.write(f"Pretrain accuracy (0050 material): {pretrain_acc:.4f}\n\n")
                    f.write(f"True label: {true_label} ({original_categories[true_label]})\n")
                    f.write(f"Predicted label: {predicted_label} ({original_categories[predicted_label]})\n")
                    f.write(f"Prediction correct: {'Yes' if predicted_label == true_label else 'No'}\n\n")
                    f.write("Prediction probability distribution:\n")
                    for i, prob in enumerate(probs):
                        if i < len(original_categories):
                            f.write(f"  Class {i} ({original_categories[i]}): {prob:.4f}\n")
                print(f"Detailed report saved to: {report_filename}")
            
            # Save results
            result_dict = {
                'Model': model_name,
                'Samples_Per_Class': n_samples,
                'Total_Finetune_Samples': len(X_0030_finetune),
                'Total_Test_Samples': 1,  # Fixed to 1
                'Pretrain_Acc': pretrain_acc,
                'Finetune_Train_Acc': finetune_results['best_val_acc'],
                'Test_Acc': test_accuracy,
                'Fixed_Sample_Correct': predicted_label == true_label
            }
            
            model_sample_results.append(result_dict)
            sample_size_results.append(result_dict)
            
        except Exception as e:
            print(f"Experiment failed (n_samples={n_samples}): {str(e)}")
            continue
    
    # Plot sample size vs performance for current model
    if model_sample_results:
        plt.figure(figsize=(10, 6))
        
        samples = [r['Samples_Per_Class'] for r in model_sample_results]
        test_accs = [r['Test_Acc'] for r in model_sample_results]
        finetune_accs = [r['Finetune_Train_Acc'] for r in model_sample_results]
        sample_correct = [r['Fixed_Sample_Correct'] for r in model_sample_results]
        
        plt.plot(samples, test_accs, 'o-', label='Test Accuracy (Fixed Sample)', linewidth=2, markersize=8)
        plt.plot(samples, finetune_accs, 's--', label='Fine-tuning Train Accuracy', linewidth=2, markersize=6)
        
        # Mark whether fixed sample prediction is correct
        for i, (s, correct) in enumerate(zip(samples, sample_correct)):
            if correct:
                plt.scatter(s, test_accs[i], color='green', s=200, marker='*', zorder=5)
            else:
                plt.scatter(s, test_accs[i], color='red', s=200, marker='X', zorder=5)
        
        plt.xlabel('Fine-tuning Samples per Class', fontsize=12)
        plt.ylabel('Accuracy', fontsize=12)
        plt.title(f'{model_name} - Fine-tuning Samples vs Model Performance (Fixed Test Sample)', fontsize=14)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.xticks(samples)
        plt.ylim(-0.05, 1.05)
        
        # Add value labels
        for i, (s, acc) in enumerate(zip(samples, test_accs)):
            plt.text(s, acc + 0.02, f'{acc:.3f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(f'fixed_sample_test_{model_name}.png', dpi=300)
        plt.close()  # Close figure to avoid display

# 5. Plot comparison chart for all models
if sample_size_results:
    df_results = pd.DataFrame(sample_size_results)
    
    # Create comprehensive comparison chart
    plt.figure(figsize=(12, 8))
    
    # Plot curves for each model
    for model_name in df_results['Model'].unique():
        model_data = df_results[df_results['Model'] == model_name]
        model_data = model_data.sort_values('Samples_Per_Class')
        
        plt.plot(model_data['Samples_Per_Class'], 
                model_data['Test_Acc'], 
                'o-', 
                label=model_name, 
                linewidth=2, 
                markersize=8)
        
        # Mark correct predictions
        correct_data = model_data[model_data['Fixed_Sample_Correct'] == True]
        plt.scatter(correct_data['Samples_Per_Class'], 
                   correct_data['Test_Acc'], 
                   color='green', s=200, marker='*', zorder=5)
        
        # Mark incorrect predictions
        incorrect_data = model_data[model_data['Fixed_Sample_Correct'] == False]
        plt.scatter(incorrect_data['Samples_Per_Class'], 
                   incorrect_data['Test_Acc'], 
                   color='red', s=200, marker='X', zorder=5)
    
    plt.xlabel('Fine-tuning Samples per Class', fontsize=14)
    plt.ylabel('Test Accuracy (Fixed Sample)', fontsize=14)
    plt.title('Comparison of Fine-tuning Samples vs Fixed Sample Test Performance for Different Models', fontsize=16)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.xticks(samples_per_class_list)
    plt.ylim(-0.05, 1.05)
    
    # Add legend description
    from matplotlib.lines import Line2D
    custom_lines = [Line2D([0], [0], color='green', marker='*', linestyle='None', markersize=15),
                    Line2D([0], [0], color='red', marker='X', linestyle='None', markersize=15)]
    plt.legend(custom_lines, ['Prediction Correct', 'Prediction Incorrect'], loc='lower right')
    
    plt.tight_layout()
    plt.savefig('all_models_fixed_sample_comparison.png', dpi=300)
    plt.close()  # Close figure to avoid display
    
    # Print results table
    print("\n" + "="*100)
    print("Fixed Sample Test Experiment Results Summary")
    print("="*100)
    display_df = df_results.copy()
    display_df['Fixed_Sample_Correct'] = display_df['Fixed_Sample_Correct'].map({True: 'Correct', False: 'Incorrect'})
    print(display_df.to_string(index=False))
    
    # Save results
    df_results.to_csv('fixed_sample_test_results.csv', index=False)
    print("\nResults saved to fixed_sample_test_results.csv")

print("\nExperiment completed! All results saved.")

# Record experiment end time
print("="*80)
print(f"Experiment end time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

# Restore standard output and close log file
sys.stdout = original_stdout
log_file.close()

# Now only output results for 1D CNN model with 3 samples and Transformer model with 2 samples to terminal
print("\n" + "="*70)
print("Key Experimental Results:")
print("="*70)

# Output 1D CNN model results with 3 samples
if cnn_3samples_result is not None:
    print("\n1D CNN Model - Test Results with 3 Samples per Class:")
    print("-"*40)
    
    predicted_label = cnn_3samples_result['predicted_label']
    true_label = cnn_3samples_result['true_label']
    
    # Get class names
    predicted_category = original_categories[predicted_label] if predicted_label < len(original_categories) else f"Unknown class {predicted_label}"
    true_category = original_categories[true_label] if true_label < len(original_categories) else f"Unknown class {true_label}"
    
    print(f"Predicted class: {predicted_category} (label: {predicted_label})")
    print(f"True class: {true_category} (label: {true_label})")
    print(f"Prediction result: {'✓ Correct' if predicted_label == true_label else '✗ Incorrect'}")
else:
    print("\nTest results for 1D CNN model with 3 samples not found")

# Output Transformer model results with 2 samples
if transformer_2samples_result is not None:
    print("\n\nTransformer Model - Test Results with 2 Samples per Class:")
    print("-"*40)
    
    predicted_label = transformer_2samples_result['predicted_label']
    true_label = transformer_2samples_result['true_label']
    
    # Get class names
    predicted_category = original_categories[predicted_label] if predicted_label < len(original_categories) else f"Unknown class {predicted_label}"
    true_category = original_categories[true_label] if true_label < len(original_categories) else f"Unknown class {true_label}"
    
    print(f"Predicted class: {predicted_category} (label: {predicted_label})")
    print(f"True class: {true_category} (label: {true_label})")
    print(f"Prediction result: {'✓ Correct' if predicted_label == true_label else '✗ Incorrect'}")
else:
    print("\nTest results for Transformer model with 2 samples not found")

print("\n" + "="*70)
print(f"\nExperiment log saved to file: {output_filename}")
print("Experiment completed!")