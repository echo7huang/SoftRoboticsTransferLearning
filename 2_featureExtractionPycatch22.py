import pickle
import os
import pandas as pd
from sklearn.preprocessing import normalize
import pycatch22
import random
import math

# Test the return format of pycatch22.catch22_all
# Generate random array using Python's built-in random module instead of numpy
test_data = [random.random() for _ in range(100)]
test_result = pycatch22.catch22_all(test_data)
print("pycatch22.catch22_all return type:", type(test_result))
print("pycatch22.catch22_all return value example:", list(test_result.items())[:2])  # Print first two key-value pairs of the dictionary

# Load previously saved data
with open("labels.pkl", "rb") as f:
    labels = pickle.load(f)

with open("data_table.pkl", "rb") as f:
    dataTables = pickle.load(f)

with open("timestamps.pkl", "rb") as f:
    timestamps = pickle.load(f)

print("Data loaded successfully")

# Create unique labels
uniq_labels = list(set(labels))

# Filter settings
lp = False
hp = True
cutoff_freq = 20

# Create binary and section labels
binary_labels = []
section_labels = []

for i in range(len(labels)):
    # Binary labels
    if labels[i] == 'W':
        binary_labels.append('working')
    else:
        binary_labels.append('failure')
    
    # Section labels
    if labels[i] == 'D2':
        section_labels.append('top')
    elif labels[i] in ['D3', 'D4', 'D5', '1&5']:
        section_labels.append('mid')
    elif labels[i] in ['D6', 'D7', '5&4']:
        section_labels.append('bot')
    elif labels[i] in ['1&3', '1&4', '2&3', '2&5', '4&2', '5&1']:
        section_labels.append('top&mid')
    elif labels[i] in ['1&6', '2&7', '6&2', '7&1']:
        section_labels.append('top&bot')
    elif labels[i] in ['3&7', '4&6', '5&6', '6&3', '7&4', '7&5', '5&4', '6&7']:
        section_labels.append('mid&bot')
    else:
        section_labels.append('working')

# Convert labels to categorical labels
labels_categorical = pd.Categorical(labels)
binary_labels_categorical = pd.Categorical(binary_labels)
section_labels_categorical = pd.Categorical(section_labels)

# Get categorical label codes
labels_codes = labels_categorical.codes
binary_labels_codes = binary_labels_categorical.codes
section_labels_codes = section_labels_categorical.codes

print("Done Labelling")

# Custom mean and standard deviation functions to replace numpy functions
def calculate_mean(data):
    """Calculate the mean of a list"""
    return sum(data) / len(data)

def calculate_std(data):
    """Calculate the standard deviation of a list"""
    mean = calculate_mean(data)
    variance = sum((x - mean) ** 2 for x in data) / len(data)
    return math.sqrt(variance)

# Define extended catch22 function including mean and standard deviation
def extended_catch22(data):
    """Extract 22 features using pycatch22 and add mean and standard deviation"""
    # Extract 22 features from catch22
    catch22_features_dict = pycatch22.catch22_all(data)
    
    # Based on the printed results, catch22_all returns a dictionary with 'names' and 'values' keys
    # We need to get the list corresponding to 'values'
    catch22_values = catch22_features_dict['values']
    
    # Calculate two additional features: mean and standard deviation
    mean_value = calculate_mean(data)
    std_value = calculate_std(data)
    
    # Combine all features: first mean and std, then the 22 catch22 feature values
    feature_values = [mean_value, std_value] + catch22_values
    
    return feature_values

# Extract features
cols = 6
c24_data = []

for i in range(len(dataTables)):
    temp = dataTables[i]
    data_feats = []
    
    for j in range(cols):
        # Use list comprehension to extract column j from temp
        data = [row[j] for row in temp]
        # Ensure data is float type to avoid pycatch22 errors
        data = [float(x) for x in data]
        vals = extended_catch22(data)
        data_feats.extend(vals)  # Use extend to concatenate all features
    
    c24_data.append(data_feats)

print("Feature extraction completed")

# Use c24_data directly as the result, no need to convert to numpy array
result_2D = c24_data

print("Done with script")
print("Feature extraction and transformation completed")

# Save all extracted features and categorical labels using pickle
with open("extracted_features.pkl", "wb") as f:
    pickle.dump({
        "result_2D": result_2D, 
        "labels": labels,
        "labels_categorical": labels_categorical,
        "binary_labels": binary_labels,
        "binary_labels_categorical": binary_labels_categorical,
        "section_labels": section_labels,
        "section_labels_categorical": section_labels_categorical,
        "labels_codes": labels_codes,
        "binary_labels_codes": binary_labels_codes,
        "section_labels_codes": section_labels_codes,
        "labels_categories": list(labels_categorical.categories),
        "binary_labels_categories": list(binary_labels_categorical.categories),
        "section_labels_categories": list(section_labels_categorical.categories)
    }, f)

print("Features and all categorical information saved to extracted_features.pkl")