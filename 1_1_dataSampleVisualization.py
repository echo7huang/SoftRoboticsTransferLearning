import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from glob import glob
import pickle
import matplotlib as mpl
from scipy import stats
from scipy.signal import welch

# Set matplotlib to support Chinese display (keep for compatibility)
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun', 'Arial Unicode MS']  # Priority Chinese fonts
plt.rcParams['axes.unicode_minus'] = False  # Correctly display minus sign

# Initialize empty list
labels = []

# Specify directory containing CSV files
# folderPath = 'Data/New_Data/location/Single-Chamber'
folderPath = 'Data/New_Data/location/Single-Chamber'

# Get list of all CSV files in folder (recursive)
csvFiles = []
for root, _, files in os.walk(folderPath):
    for file in files:
        if file.endswith('.csv'):
            csvFiles.append(os.path.join(root, file))

# Initialize lists to store data
dataTables = []
normalizedDataTables = []
timestamps = []
fileNames = []  # Add filename list for tracking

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
        
        # Check if there's enough data
        if data_array.shape[0] < 10 or data_array.shape[1] != 7:
            continue
        
        # Extract label from filename
        temp = os.path.basename(fileName).split('_')
        l = temp[0]
        labels.append(l)
        
        # Store filename
        fileNames.append(os.path.basename(fileName))
        
        # Store timestamp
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
                normalizedData[:, col] = data_array[:, col] - colMean  # If std is 0, only center
        
        # Store original and normalized data
        dataTables.append(data_array)
        normalizedDataTables.append(normalizedData)
        
    except Exception as e:
        print(f"Error processing {fileName}: {str(e)}")

# Save data - only use pickle for saving
with open("all_data.pkl", "wb") as f:
    pickle.dump({
        "dataTables": dataTables,
        "normalizedDataTables": normalizedDataTables,
        "labels": labels,
        "timestamps": timestamps,
        "fileNames": fileNames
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

# Create dictionary containing label data
data_dict = {
    "labels": labels
}

# Save as json format
with open("labels_data.json", "w", encoding="utf-8") as f:
    json.dump(data_dict, f, ensure_ascii=False, indent=4)

# ============================================================================
# Time series signal difference analysis for first 5 samples
# ============================================================================

def calculate_signal_features(signal):
    """Calculate signal features"""
    features = {}
    features['mean'] = np.mean(signal)
    features['std'] = np.std(signal)
    features['min'] = np.min(signal)
    features['max'] = np.max(signal)
    features['range'] = features['max'] - features['min']
    features['rms'] = np.sqrt(np.mean(signal**2))
    features['skewness'] = stats.skew(signal)
    features['kurtosis'] = stats.kurtosis(signal)
    features['energy'] = np.sum(signal**2)
    return features

def calculate_cross_correlation(signal1, signal2):
    """Calculate cross-correlation between two signals"""
    # Normalize signals
    signal1_norm = (signal1 - np.mean(signal1)) / np.std(signal1)
    signal2_norm = (signal2 - np.mean(signal2)) / np.std(signal2)
    
    # Calculate cross-correlation
    correlation = np.correlate(signal1_norm, signal2_norm, mode='full')
    max_corr = np.max(np.abs(correlation))
    return max_corr

if len(dataTables) >= 5:
    num_samples = 5
    axis_names = ['Ax', 'Ay', 'Az', 'Gx', 'Gy', 'Gz']
    
    print('=' * 100)
    print('Time Series Signal Difference Analysis for First 5 Samples')
    print('=' * 100)
    
    # 1. Basic information comparison
    print('\n1. Basic Information Comparison:')
    print('-' * 80)
    for i in range(num_samples):
        print(f'Sample {i+1}: {fileNames[i]} (Label: {labels[i]}, Data points: {dataTables[i].shape[0]})')
    
    # 2. Signal feature comparison
    print('\n2. Signal Feature Comparison:')
    print('-' * 80)
    
    # Create feature comparison table for each axis
    for axis_idx, axis_name in enumerate(axis_names):
        print(f'\n{axis_name} Axis Feature Comparison:')
        print(f'{"Sample":<8}{"Mean":<10}{"Std":<10}{"Range":<10}{"RMS":<10}{"Skewness":<10}{"Kurtosis":<10}')
        print('-' * 68)
        
        for i in range(num_samples):
            signal = dataTables[i][:, axis_idx]
            features = calculate_signal_features(signal)
            print(f'{i+1:<8}{features["mean"]:<10.4f}{features["std"]:<10.4f}{features["range"]:<10.4f}'
                  f'{features["rms"]:<10.4f}{features["skewness"]:<10.4f}{features["kurtosis"]:<10.4f}')
    
    # 3. Signal similarity analysis (cross-correlation)
    print('\n3. Signal Similarity Analysis (Maximum Cross-correlation Coefficient):')
    print('-' * 80)
    
    for axis_idx, axis_name in enumerate(axis_names):
        print(f'\n{axis_name} Axis Cross-correlation Matrix:')
        print('     ', end='')
        for j in range(num_samples):
            print(f'Sample{j+1:<6}', end='')
        print()
        
        for i in range(num_samples):
            print(f'Sample{i+1:<5}', end='')
            for j in range(num_samples):
                if i == j:
                    corr = 1.0000
                else:
                    signal1 = dataTables[i][:, axis_idx]
                    signal2 = dataTables[j][:, axis_idx]
                    # Truncate to same length
                    min_len = min(len(signal1), len(signal2))
                    corr = np.corrcoef(signal1[:min_len], signal2[:min_len])[0, 1]
                print(f'{corr:<8.4f}', end='')
            print()
    
    # 4. Create detailed time series comparison plot
    fig = plt.figure(figsize=(20, 15))
    
    # Create subplot for each axis
    for axis_idx, axis_name in enumerate(axis_names):
        plt.subplot(3, 2, axis_idx + 1)
        
        # Plot signals for first 5 samples
        colors = ['red', 'blue', 'green', 'orange', 'purple']
        for i in range(num_samples):
            signal = dataTables[i][:, axis_idx]
            # Create time axis (assuming consistent sampling rate)
            time_axis = np.arange(len(signal))
            plt.plot(time_axis, signal, color=colors[i], alpha=0.8, linewidth=1.5,
                    label=f'Sample{i+1} ({labels[i]})')
        
        plt.title(f'{axis_name} Axis Time Series Comparison', fontsize=12, fontweight='bold')
        plt.xlabel('Time Points')
        plt.ylabel('Signal Value')
        plt.legend(fontsize=8)
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('time_series_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 5. Create normalized signal comparison plot
    fig = plt.figure(figsize=(20, 15))
    
    for axis_idx, axis_name in enumerate(axis_names):
        plt.subplot(3, 2, axis_idx + 1)
        
        colors = ['red', 'blue', 'green', 'orange', 'purple']
        for i in range(num_samples):
            signal = normalizedDataTables[i][:, axis_idx]
            time_axis = np.arange(len(signal))
            plt.plot(time_axis, signal, color=colors[i], alpha=0.8, linewidth=1.5,
                    label=f'Sample{i+1} ({labels[i]})')
        
        plt.title(f'{axis_name} Axis Normalized Time Series Comparison', fontsize=12, fontweight='bold')
        plt.xlabel('Time Points')
        plt.ylabel('Normalized Signal Value')
        plt.legend(fontsize=8)
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('normalized_time_series_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 6. Signal statistical distribution comparison
    fig = plt.figure(figsize=(20, 10))
    
    for axis_idx, axis_name in enumerate(axis_names):
        plt.subplot(2, 3, axis_idx + 1)
        
        colors = ['red', 'blue', 'green', 'orange', 'purple']
        for i in range(num_samples):
            signal = dataTables[i][:, axis_idx]
            plt.hist(signal, bins=30, alpha=0.6, color=colors[i], 
                    label=f'Sample{i+1} ({labels[i]})', density=True)
        
        plt.title(f'{axis_name} Axis Signal Distribution', fontsize=12, fontweight='bold')
        plt.xlabel('Signal Value')
        plt.ylabel('Density')
        plt.legend(fontsize=8)
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('signal_distribution_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 7. Frequency domain analysis comparison (Power Spectral Density)
    fig = plt.figure(figsize=(20, 15))
    
    for axis_idx, axis_name in enumerate(axis_names):
        plt.subplot(3, 2, axis_idx + 1)
        
        colors = ['red', 'blue', 'green', 'orange', 'purple']
        for i in range(num_samples):
            signal = dataTables[i][:, axis_idx]
            # Calculate power spectral density
            try:
                frequencies, psd = welch(signal, nperseg=min(256, len(signal)//4))
                plt.semilogy(frequencies, psd, color=colors[i], alpha=0.8, linewidth=1.5,
                           label=f'Sample{i+1} ({labels[i]})')
            except:
                # If welch fails, use simple FFT
                fft = np.abs(np.fft.fft(signal))
                freqs = np.fft.fftfreq(len(signal))
                plt.semilogy(freqs[:len(freqs)//2], fft[:len(fft)//2], 
                           color=colors[i], alpha=0.8, linewidth=1.5,
                           label=f'Sample{i+1} ({labels[i]})')
        
        plt.title(f'{axis_name} Axis Power Spectral Density Comparison', fontsize=12, fontweight='bold')
        plt.xlabel('Frequency')
        plt.ylabel('Power Spectral Density (log scale)')
        plt.legend(fontsize=8)
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('frequency_domain_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 8. Inter-sample difference quantification
    print('\n4. Inter-sample Difference Quantification Analysis:')
    print('-' * 80)
    
    # Calculate Euclidean distance between samples for each axis
    for axis_idx, axis_name in enumerate(axis_names):
        print(f'\n{axis_name} Axis Inter-sample Euclidean Distance:')
        print('     ', end='')
        for j in range(num_samples):
            print(f'Sample{j+1:<8}', end='')
        print()
        
        for i in range(num_samples):
            print(f'Sample{i+1:<5}', end='')
            for j in range(num_samples):
                if i == j:
                    distance = 0.0000
                else:
                    signal1 = dataTables[i][:, axis_idx]
                    signal2 = dataTables[j][:, axis_idx]
                    # Truncate to same length
                    min_len = min(len(signal1), len(signal2))
                    distance = np.sqrt(np.sum((signal1[:min_len] - signal2[:min_len])**2))
                print(f'{distance:<10.2f}', end='')
            print()
    
    print('\n' + '=' * 100)
    print('Analysis Complete! Generated image files:')
    print('- time_series_comparison.png (Original time series comparison)')
    print('- normalized_time_series_comparison.png (Normalized time series comparison)')
    print('- signal_distribution_comparison.png (Signal distribution comparison)')
    print('- frequency_domain_comparison.png (Frequency domain analysis comparison)')
    print('=' * 100)

else:
    print(f'Insufficient data, only {len(dataTables)} samples, need at least 5 samples for comparison analysis.')