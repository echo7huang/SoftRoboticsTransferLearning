import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from glob import glob
import pickle
import matplotlib as mpl

# Font settings for Linux environment
# Try to use system available fonts
try:
    # Linux usually has DejaVu fonts
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Liberation Sans', 'FreeSans']
except:
    # If specific fonts are not available, use default fonts
    pass
plt.rcParams['axes.unicode_minus'] = False  # Correctly display negative signs

# Set matplotlib backend to non-interactive, suitable for Linux servers
mpl.use('Agg')

# Initialize empty list
labels = []

# Specify directory containing CSV files
# Use os.path.join to ensure cross-platform compatibility
# folderPath = os.path.join('Data', 'New_Data', 'location', 'Single-Chamber')
folderPath = os.path.join('Data', 'New_Data', 'location')

# Get list of all CSV files in the folder (recursive)
csvFiles = []
for root, _, files in os.walk(folderPath):
    for file in files:
        if file.endswith('.csv'):
            csvFiles.append(os.path.join(root, file))

# Initialize lists to store data
dataTables = []
normalizedDataTables = []
timestamps = []

# Loop through each CSV file
for fileName in csvFiles:
    try:
        # Read CSV file into dataframe
        data = pd.read_csv(fileName)
        
        # Check if data has 7 columns
        if data.shape[1] != 7:
            print(f'Skipping {fileName} (it has {data.shape[1]} columns)')
            continue
        
        # Remove missing values
        data = data.dropna()
        
        # Rename columns
        data.columns = ["Ax", "Ay", "Az", "Gx", "Gy", "Gz", "Timestamp"]
        
        # Convert to numpy array
        data_array = data.values
        
        # Remove rows containing zeros
        data_array = data_array[~np.any(data_array == 0, axis=1)]
        
        # Check if there is sufficient data
        if data_array.shape[0] < 10 or data_array.shape[1] != 7:
            continue
        
        # Extract label from filename
        temp = os.path.basename(fileName).split('_')
        l = temp[0]
        labels.append(l)
        
        # Store timestamps
        timestamps.append(data_array[:, 6])
        
        # Remove timestamp column
        data_array = data_array[:, :6]
        
        # Normalize data (Z-score normalization)
        normalizedData = np.zeros_like(data_array)
        for col in range(data_array.shape[1]):
            colMean = np.mean(data_array[:, col])
            colStd = np.std(data_array[:, col])
            if colStd != 0:
                normalizedData[:, col] = (data_array[:, col] - colMean) / colStd
            else:
                normalizedData[:, col] = data_array[:, col] - colMean  # If standard deviation is 0, only center the data
        
        # Store original and normalized data
        dataTables.append(data_array)
        normalizedDataTables.append(normalizedData)
        
    except Exception as e:
        print(f"Error processing {fileName}: {str(e)}")

# Save data - using only pickle

# Save all data to a single pickle file
with open("all_data.pkl", "wb") as f:
    pickle.dump({
        "dataTables": dataTables,
        "normalizedDataTables": normalizedDataTables,
        "labels": labels,
        "timestamps": timestamps
    }, f)

# Or save each dataset separately
with open("data_table.pkl", "wb") as f:
    pickle.dump(dataTables, f)
    
with open("normalized_data_table.pkl", "wb") as f:
    pickle.dump(normalizedDataTables, f)
    
with open("labels.pkl", "wb") as f:
    pickle.dump(labels, f)
    
with open("timestamps.pkl", "wb") as f:
    pickle.dump(timestamps, f)

# Save as JSON format (only save JSON-serializable label data)
import json

# Create a dictionary containing label data
data_dict = {
    "labels": labels
}

# Save as json format
with open("labels_data.json", "w", encoding="utf-8") as f:
    json.dump(data_dict, f, ensure_ascii=False, indent=4)

# Display normalization statistics
print('Normalization complete. Statistics for the first dataset:')
if len(normalizedDataTables) > 0:
    print(f'Original data - Mean of first sample: [{np.mean(dataTables[0][:,0]):.4f}, {np.mean(dataTables[0][:,1]):.4f}, '
          f'{np.mean(dataTables[0][:,2]):.4f}, {np.mean(dataTables[0][:,3]):.4f}, {np.mean(dataTables[0][:,4]):.4f}, '
          f'{np.mean(dataTables[0][:,5]):.4f}]')
    print(f'Normalized data - Mean of first sample: [{np.mean(normalizedDataTables[0][:,0]):.4f}, {np.mean(normalizedDataTables[0][:,1]):.4f}, '
          f'{np.mean(normalizedDataTables[0][:,2]):.4f}, {np.mean(normalizedDataTables[0][:,3]):.4f}, {np.mean(normalizedDataTables[0][:,4]):.4f}, '
          f'{np.mean(normalizedDataTables[0][:,5]):.4f}]')
    print(f'Normalized data - Standard deviation of first sample: [{np.std(normalizedDataTables[0][:,0]):.4f}, {np.std(normalizedDataTables[0][:,1]):.4f}, '
          f'{np.std(normalizedDataTables[0][:,2]):.4f}, {np.std(normalizedDataTables[0][:,3]):.4f}, {np.std(normalizedDataTables[0][:,4]):.4f}, '
          f'{np.std(normalizedDataTables[0][:,5]):.4f}]')

# Optional: Create visualization of original and normalized data (first dataset)
if len(dataTables) > 0 and len(normalizedDataTables) > 0:
    # Use English directly to avoid Chinese display issues
    plt.figure(figsize=(12, 8))
    
    # Plot original data
    plt.subplot(2, 1, 1)
    plt.plot(dataTables[0][:, :6])
    plt.title('Original Data (First Dataset)')  # English title
    plt.legend(['Ax', 'Ay', 'Az', 'Gx', 'Gy', 'Gz'])
    plt.ylabel('Value')
    plt.grid(True)
    
    # Plot normalized data
    plt.subplot(2, 1, 2)
    plt.plot(normalizedDataTables[0][:, :6])
    plt.title('Normalized Data (First Dataset)')  # English title
    plt.legend(['Ax', 'Ay', 'Az', 'Gx', 'Gy', 'Gz'])
    plt.ylabel('Normalized Value')
    plt.xlabel('Sample')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('data_visualization.png', dpi=300, bbox_inches='tight')  # Save high-quality image
    plt.close()  # Close figure on Linux server to avoid memory leaks
    print("Visualization image has been saved to data_visualization.png")