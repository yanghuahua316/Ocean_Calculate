# Ocean LSTM Extrapolation

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.10+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A deep learning system for extrapolating ocean temperature and salinity data to greater depths using LSTM neural networks. This project predicts ocean properties from 6000m to 10000m depth based on historical change patterns (2008-2024).

## Overview

Ocean data below 6000m is sparse and expensive to collect. This system uses Long Short-Term Memory (LSTM) networks to learn temporal change patterns from historical data and extrapolate ocean properties to depths up to 10000m with physically-constrained predictions.

### Key Features

- **Deep Learning Architecture**: PyTorch-based LSTM networks for time series prediction
- **Boundary Continuity**: Ensures smooth transitions at extrapolation boundaries
- **GPU Acceleration**: Batch prediction optimization for efficient GPU utilization
- **Invalid Data Handling**: Automatic detection and imputation of missing values
- **CF Conventions**: Output files follow CF-1.8 metadata standards
- **Modular Design**: Clean separation of concerns for maintainability

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/ocean_lstm_extrapolation.git
cd ocean_lstm_extrapolation

# Install dependencies
pip install -r requirements.txt
```

### Configuration

Edit `config.py` to specify your input/output paths:

```python
FILE_PATHS = {
    'temp_2008': 'path/to/temperature_2008.nc',
    'temp_2024': 'path/to/temperature_2024.nc',
    'salt_2008': 'path/to/salinity_2008.nc',
    'salt_2024': 'path/to/salinity_2024.nc',
    'temp_output': 'output/temperature_extrapolated.nc',
    'salt_output': 'output/salinity_extrapolated.nc'
}
```

### Usage

```bash
python main.py
```

## Project Structure

```
ocean_lstm_extrapolation/
├── config.py                   # Configuration parameters
├── main.py                     # Main program entry point
├── requirements.txt            # Python dependencies
├── README.md                   # This file
│
├── models/                     # Neural network models
│   ├── __init__.py
│   └── lstm_model.py          # LSTM architecture
│
├── utils/                      # Utility functions
│   ├── __init__.py
│   ├── gpu_config.py          # GPU configuration
│   ├── nodata_handler.py      # Missing data handling
│   └── file_io.py             # NetCDF I/O operations
│
├── core/                       # Core processing modules
│   ├── __init__.py
│   ├── data_loader.py         # NetCDF data loading
│   ├── data_processor.py      # Data preprocessing
│   ├── scaler_manager.py      # Normalization management
│   └── extrapolator.py        # LSTM extrapolation engine
│
└── training/                   # Training modules
    ├── __init__.py
    ├── data_preparation.py    # Training data preparation
    └── trainer.py             # Model training logic
```

## Methodology

### Data Processing Pipeline

1. **Data Loading**: Load NetCDF files containing ocean temperature and salinity profiles
2. **Data Validation**: Detect and handle invalid/missing values using statistical methods
3. **Scaler Creation**: Create min-max scalers for data normalization
4. **Sequence Generation**: Generate LSTM input sequences (8 depth points per sequence)
5. **Model Training**: Train separate LSTM models for temperature and salinity changes
6. **Extrapolation**: Predict values at deeper depths with physical constraints
7. **Output Generation**: Save results in CF-1.8 compliant NetCDF format

### Model Architecture

```
Input: (batch_size, sequence_length=8, features=2)
  │
  ├─ LSTM Layer 1 (64 hidden units, dropout=0.2)
  │
  ├─ LSTM Layer 2 (32 hidden units, dropout=0.2)
  │
  ├─ Fully Connected Layer 1 (32 → 16, ReLU)
  │
  ├─ Dropout (0.2)
  │
  └─ Fully Connected Layer 2 (16 → 1)
     │
     Output: Predicted change value
```

### Training Strategy

- **Baseline Year**: 2008 ocean observations
- **Target Year**: 2024 ocean observations
- **Training Depth Range**: 5000-6000m
- **Extrapolation Depth**: Up to 10000m
- **Loss Function**: Mean Squared Error (MSE)
- **Optimizer**: Adam with ReduceLROnPlateau scheduler
- **Early Stopping**: Patience of 20 epochs
- **Train/Val Split**: 80/20

## Configuration Options

Edit `config.py` to customize:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `TARGET_DEPTH` | 10000 | Target extrapolation depth (m) |
| `DEPTH_INTERVAL` | 100 | Depth interval for predictions (m) |
| `TRAIN_DEPTH_MIN` | 5000 | Minimum training depth (m) |
| `TRAIN_DEPTH_MAX` | 6000 | Maximum training depth (m) |
| `SEQUENCE_LENGTH` | 8 | LSTM input sequence length |
| `HIDDEN_SIZE` | 64 | LSTM hidden layer size |
| `NUM_LAYERS` | 2 | Number of LSTM layers |
| `DROPOUT` | 0.2 | Dropout rate |
| `BATCH_SIZE` | 64 | Training batch size |
| `LEARNING_RATE` | 0.001 | Initial learning rate |
| `NUM_EPOCHS` | 100 | Maximum training epochs |
| `PATIENCE` | 20 | Early stopping patience |

## Requirements

- Python 3.9+
- PyTorch 1.10+
- NumPy 1.21+
- xarray 0.20+
- netCDF4 1.5.7+
- scikit-learn 1.0+
- tqdm 4.62+

See `requirements.txt` for exact versions.

### Dimensions
- `depth`: Depth levels (m)
- `latitude`: Latitude indices
- `longitude`: Longitude indices

### Variables
- `temperature` or `salinity`: Extrapolated values
  - Units: degrees Celsius (temperature) or PSU (salinity)
  - Fill value: Automatically detected from input data

