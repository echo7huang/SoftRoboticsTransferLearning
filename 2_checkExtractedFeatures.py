import numpy as np

# Modify this line of code
data = np.load('extracted_features.npz', allow_pickle=True)

# Keep the rest of the code unchanged
print("Keys in the npz file:", data.files)

# Check the shape of each array
for key in data.files:
    print(f"Shape of {key}: {data[key].shape}")
    
    # For categorical data, display categories
    if key.endswith('_categories'):
        print(f"Categories in {key}: {data[key]}")
    # For feature data, display first few rows
    elif key == 'result_2D':
        print(f"First few rows of {key}:\n{data[key][:2]}")
    # For label data, display unique values and their counts
    else:
        unique, counts = np.unique(data[key], return_counts=True)
        print(f"Unique values in {key} and their counts: {dict(zip(unique, counts))}")