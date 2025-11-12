# Transfer Learning for Soft Actuator Failure Classification

This repository contains a transfer learning pipeline for classifying soft actuator failures using time-series sensor data. The project demonstrates how to transfer knowledge from one actuator type to others using various neural network architectures with minimal labeled data.

## Overview

The project implements a complete machine learning pipeline for soft robotics actuator failure classification:

- **Data preprocessing** from raw sensor measurements
- **Feature extraction** using the pycatch22 time-series feature library
- **Transfer learning** with three neural network architectures (MLP, RNN, Transformer)
- **Model evaluation** with various training data sizes and comprehensive visualization

The system classifies different actuator configurations (D1-D7) and working samples (W) using time-series data from soft actuator sensors.

## Project Structure

```
├── Data/                              # Raw sensor data directory
│   └── New_Data/                      # Time-series data files
├── pretrained_models/                 # Saved pretrained models
├── epoch_experiments/                 # Epoch tuning experiments
├── training_accuracy_comparison/      # Training accuracy plots
├── pycatch22/                         # Feature extraction library
│
├── 0_preprocessing_txtToCsv.py        # Convert raw TXT files to CSV format
├── 1_dataLabelTimeStampGeneration.py  # Generate labels and timestamps
├── 1_1_dataSampleVisualization.py     # Visualize data samples
├── 2_featureExtractionPycatch22.py    # Extract time-series features
├── 2_checkExtractedFeatures.py        # Verify extracted features
├── 3_1_transferLearningChangingEpochs.py          # Experiment with different epochs
├── 3_2_transferLearningChangingEpochs_modelComparison.py  # Compare models
├── 3_3_ConfusionMatrix.py             # Generate confusion matrices
├── 3_4_transferLearning_trainingAccuracyComparison.py     # Compare training accuracy
├── 4_umap_visualization.py            # UMAP dimensionality reduction visualization
└── 5_inferencingPipeline.py           # End-to-end inference pipeline
```

## Dependencies

This repo is tested with Python 3.7+. 

Python 3 dependencies:
* PyTorch 1.12+
* NumPy
* Pandas
* Matplotlib
* Seaborn
* Scikit-learn
* pycatch22

## Quick Setup

We provide a conda environment setup for easy installation:

```bash
conda env create -f environment.yml
```

Or install dependencies manually:

```bash
pip install torch numpy pandas matplotlib seaborn scikit-learn pycatch22
```

## Pipeline Workflow

### 1. Data Preprocessing
```bash
python 0_preprocessing_txtToCsv.py
```
Converts raw `.txt` sensor data files to `.csv` format for easier processing.

### 2. Label and Timestamp Generation
```bash
python 1_dataLabelTimeStampGeneration.py
python 1_1_dataSampleVisualization.py
```
- Generates labels for different actuator configurations
- Creates timestamp mappings
- Visualizes sample data distributions

### 3. Feature Extraction
```bash
python 2_featureExtractionPycatch22.py
python 2_checkExtractedFeatures.py
```
Extracts 22 time-series features using the catch22 feature set, including:
- Statistical moments
- Autocorrelation features
- Distribution properties
- Time-series entropy measures

### 4. Transfer Learning Experiments

**Train and compare models:**
```bash
python 3_1_transferLearningChangingEpochs.py
python 3_2_transferLearningChangingEpochs_modelComparison.py
```

**Evaluate models:**
```bash
python 3_3_ConfusionMatrix.py
python 3_4_transferLearning_trainingAccuracyComparison.py
```

### 5. Visualization and Analysis
```bash
python 4_umap_visualization.py
```
Creates UMAP visualizations to understand feature space distributions.

### 6. Inference Pipeline
```bash
python 5_inferencingPipeline.py
```
Complete end-to-end inference pipeline that:
- Loads pretrained models
- Performs gradual fine-tuning on target domain
- Tests with varying amounts of labeled data (1-8 samples per class)
- Generates comprehensive performance reports

## Models

Three neural network architectures are implemented:

### 1. **MLP** (Multi-Layer Perceptron)
- 3-layer fully connected network with LayerNorm and dropout
- Hidden dimensions: [256, 128, 64]
- Supports layer freezing for fine-tuning

### 2. **RNN1D** (RNN)
- 4 blocks with batch normalization
- Progressive channel expansion: 32 → 64 → 128 → 256
- Global average pooling + FC classifier

### 3. **TransformerEncoder**
- Multi-head self-attention mechanism (4 heads, 3 layers)
- Positional encoding for sequence modeling
- LayerNorm and GELU activation

## Transfer Learning Strategy

The pipeline uses a **gradual unfreezing** approach:

1. **Stage 1 (25 epochs)**: Train only the classifier head with frozen feature extractor
2. **Stage 2 (50 epochs)**: Unfreeze partial layers (last 2 blocks for RNN, all for MLP/Transformer)
3. **Stage 3 (50 epochs)**: Fine-tune all layers with reduced learning rate

**Data augmentation** techniques include:
- Gaussian noise injection (5% std)
- Linear interpolation between samples
- Random scaling (0.95-1.05×)

## Results

The system achieves high classification accuracy even with minimal labeled data (1-8 samples per class in the target domain). Key findings:

- **RNN** performs best with 3 samples per class
- **Transformer** achieves good results with just 2 samples per class
- Transfer learning significantly outperforms training from scratch

Results are saved as:
- `all_models_fixed_sample_comparison.png` - Model comparison across sample sizes
- `confusion_matrix_*.png` - Per-model confusion matrices
- `fixed_sample_test_results.csv` - Detailed numerical results

## Usage Example

```python
# Complete pipeline from preprocessing to inference
python 0_preprocessing_txtToCsv.py
python 1_dataLabelTimeStampGeneration.py
python 2_featureExtractionPycatch22.py
python 5_inferencingPipeline.py
```

## Data Format

- **Input**: Time-series CSV files with sensor measurements
- **Labels**: 8 classes (D1, D2, D3, D4, D5, D6, D7, W)
  - D1-D7: Different failure modes
  - W: Working (normal) state
- **Features**: 22 catch22 features extracted from time-series data
- **Domains**: Material 0030 (target, 160 samples) and Material 0050 (source, variable samples)

## License

MIT License

Copyright (c) 2025 echo7huang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
