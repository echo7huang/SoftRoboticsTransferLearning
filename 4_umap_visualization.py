import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
import umap
import pandas as pd

def load_features(file_path):
    """Load feature data"""
    try:
        with open(file_path, 'rb') as f:
            features = pickle.load(f)
        print(f"Successfully loaded feature file: {file_path}")
        print(f"Feature data shape: {features.shape if hasattr(features, 'shape') else 'Unknown'}")
        return features
    except Exception as e:
        print(f"Error loading file: {e}")
        return None

def preprocess_features(features):
    """Preprocess feature data"""
    # If features are in dictionary format, extract numerical part
    if isinstance(features, dict):
        print("Dictionary format detected, extracting feature values...")
        if 'features' in features:
            features = features['features']
        elif 'X' in features:
            features = features['X']
        else:
            # Try to extract the first array-type value
            for key, value in features.items():
                if isinstance(value, (np.ndarray, list)):
                    features = value
                    print(f"Using data from key '{key}'")
                    break
    
    # Convert to numpy array
    if not isinstance(features, np.ndarray):
        features = np.array(features)
    
    # If 3D array, reshape to 2D
    if features.ndim > 2:
        original_shape = features.shape
        features = features.reshape(features.shape[0], -1)
        print(f"Reshaped from {original_shape} to {features.shape}")
    
    print(f"Preprocessed feature shape: {features.shape}")
    return features

def apply_umap(features, n_neighbors=15, min_dist=0.1, n_components=2, random_state=42):
    """Apply UMAP dimensionality reduction"""
    print("Starting UMAP dimensionality reduction...")
    
    # Standardize features
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    
    # Apply UMAP
    reducer = umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        n_components=n_components,
        random_state=random_state,
        verbose=True
    )
    
    embedding = reducer.fit_transform(features_scaled)
    print(f"UMAP reduction completed, result shape: {embedding.shape}")
    
    return embedding, reducer

def visualize_umap(embedding, labels=None, title="UMAP Visualization", save_path="umap_visualization.png"):
    """Visualize UMAP results"""
    plt.figure(figsize=(12, 8))
    
    if labels is not None:
        # If labels exist, use different colors for different categories
        unique_labels = np.unique(labels)
        colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
        
        for i, label in enumerate(unique_labels):
            mask = labels == label
            plt.scatter(embedding[mask, 0], embedding[mask, 1], 
                       c=[colors[i]], label=f'Class {label}', alpha=0.6, s=20)
        plt.legend()
    else:
        # Use single color when no labels
        plt.scatter(embedding[:, 0], embedding[:, 1], alpha=0.6, s=20)
    
    plt.title(title, fontsize=16)
    plt.xlabel('UMAP Dimension 1', fontsize=12)
    plt.ylabel('UMAP Dimension 2', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Save figure
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Figure saved as: {save_path}")
    plt.show()

def load_labels_if_available():
    """Try to load label data"""
    label_files = ['labels.pkl', 'labels_data.json']
    
    for label_file in label_files:
        try:
            if label_file.endswith('.pkl'):
                with open(label_file, 'rb') as f:
                    labels = pickle.load(f)
                print(f"Successfully loaded label file: {label_file}")
                return labels
            elif label_file.endswith('.json'):
                import json
                with open(label_file, 'r') as f:
                    labels_data = json.load(f)
                print(f"Successfully loaded label file: {label_file}")
                return labels_data
        except FileNotFoundError:
            continue
        except Exception as e:
            print(f"Error loading label file {label_file}: {e}")
            continue
    
    print("Label file not found or failed to load")
    return None

def main():
    """Main function"""
    print("=" * 50)
    print("UMAP Feature Visualization Program")
    print("=" * 50)
    
    # Load feature data
    features = load_features('extracted_features.pkl')
    if features is None:
        return
    
    # Preprocess features
    features = preprocess_features(features)
    
    # Try to load labels
    labels = load_labels_if_available()
    
    # Process label data
    if labels is not None:
        if isinstance(labels, dict):
            if 'labels' in labels:
                labels = labels['labels']
            elif 'y' in labels:
                labels = labels['y']
            else:
                # Try to extract the first value that looks like labels
                for key, value in labels.items():
                    if isinstance(value, (list, np.ndarray)) and len(value) == len(features):
                        labels = value
                        print(f"Using key '{key}' as labels")
                        break
        
        if isinstance(labels, (list, np.ndarray)):
            labels = np.array(labels)
            if len(labels) != len(features):
                print(f"Warning: Number of labels ({len(labels)}) does not match number of features ({len(features)})")
                labels = None
    
    # Apply UMAP
    try:
        embedding, reducer = apply_umap(features)
        
        # Visualize results
        visualize_umap(embedding, labels, 
                      title="UMAP Visualization of extracted_features.pkl",
                      save_path="extracted_features_umap.png")
        
        # Save UMAP results
        umap_results = {
            'embedding': embedding,
            'features_shape': features.shape,
            'umap_params': {
                'n_neighbors': 15,
                'min_dist': 0.1,
                'n_components': 2
            }
        }
        
        with open('umap_results.pkl', 'wb') as f:
            pickle.dump(umap_results, f)
        print("UMAP results saved as: umap_results.pkl")
        
        # Print statistics
        print("\n" + "=" * 50)
        print("Statistics:")
        print(f"Original feature dimensions: {features.shape}")
        print(f"UMAP reduced dimensions: {embedding.shape}")
        print(f"Reduced range: X-axis [{embedding[:, 0].min():.2f}, {embedding[:, 0].max():.2f}]")
        print(f"               Y-axis [{embedding[:, 1].min():.2f}, {embedding[:, 1].max():.2f}]")
        if labels is not None:
            print(f"Number of label classes: {len(np.unique(labels))}")
        print("=" * 50)
        
    except Exception as e:
        print(f"Error during UMAP processing: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()