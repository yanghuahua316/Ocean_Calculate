# Ocean Data Analysis Toolkit

A collection of Python tools for ocean data processing, analysis, and deep learning-based prediction.

## Repository Structure

```
code/
├── ocean_lstm_extrapolation/      # LSTM deep learning extrapolation system
    ├── config.py                   # Configuration parameters
    ├── main.py                     # Main program entry point
    ├── example.py                  # Sample Script
    ├── requirements.txt            # Python dependencies
    ├── README.md                   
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
├── ocean_thermal_expansion/       # Thermal expansion calculator
    ├── main.py                     # Entry point
    ├── requirements.txt            # Dependencies
    ├── README.md                   
    │
    ├── data/                       # Data layer
    │   ├── models.py              # Data structures (Coordinates, GEBCOData, etc.)
    │   ├── loaders.py             # NetCDF and GEBCO data loaders
    │   ├── preprocessing.py       # Data preprocessing utilities
    │   └── __init__.py
    │
    ├── compute/                    # Computation layer
    │   ├── gpu_manager.py         # GPU resource management
    │   ├── interpolation.py       # GPU/CPU bilinear interpolation
    │   ├── volume.py              # Ocean volume calculations
    │   ├── thermal_expansion.py  # TEOS-10 thermal expansion
    │   └── __init__.py
    │
    ├── utils/                      # Utility layer
    │   ├── logging.py             # Logging configuration
    │   ├── memory.py              # Memory monitoring and cleanup
    │   ├── timing.py              # Time prediction and tracking
    │   ├── io.py                  # Async I/O operations
    │   └── __init__.py
    │
    ├── config/                     # Configuration layer
    │   ├── config.py              # Configuration data models
    │   ├── loader.py              # YAML config loader
    │   └── __init__.py
    │
    ├── orchestration/              # Orchestration layer
    │   ├── processor.py           # Depth layer processor
    │   ├── analyzer.py            # Main analysis coordinator
    │   └── __init__.py
    │
    └── output/                     # Output layer
        ├── writers.py             # Result writers (JSON, text, CSV)
        ├── visualizer.py          # Data visualization
        └── __init__.py
├── Mask.py                        # DEM mask extraction tool
├── Ocean_Volume_Calculate.py      # Ocean volume calculator
└── stitching.py                   # Raster stitching utility
└── README.md                  
```

## Projects

### 1. Ocean LSTM Extrapolation

LSTM neural network system for extrapolating ocean temperature and salinity from 6000m to 10000m depth.

**Features**: GPU acceleration, physical constraints, CF-1.8 compliant output, modular architecture

**Quick Start**:

```bash
cd ocean_lstm_extrapolation
pip install -r requirements.txt
python main.py
```

[Documentation →](ocean_lstm_extrapolation/README.md)

---

### 2. Ocean Thermal Expansion Calculator

GPU-accelerated thermal expansion calculator implementing TEOS-10 standards for sea level rise analysis.

**Features**: TEOS-10 compliant, GPU acceleration, smart memory management, type-safe architecture

**Quick Start**:
```bash
cd ocean_thermal_expansion
pip install -r requirements.txt
python main.py
```

[Documentation →](ocean_thermal_expansion/README.md)

---

---

## Technology Stack

**Core**: Python 3.9+, PyTorch 2.0+, NumPy, GDAL 3.6+

**Ocean**: GSW (TEOS-10), netCDF4, xarray

**Scientific**: scipy, scikit-learn, pandas

**Utilities**: tqdm, psutil, PyYAML

---

## Installation

### Basic Setup
```bash
# Clone repository
git clone <repository_url>
cd code

# Install project dependencies
cd ocean_lstm_extrapolation && pip install -r requirements.txt && cd ..
cd ocean_thermal_expansion && pip install -r requirements.txt && cd ..

# For utilities
pip install gdal numpy tqdm scipy
```

### GDAL Installation

**Ubuntu/Debian**: `sudo apt-get install gdal-bin python3-gdal`

**macOS**: `brew install gdal && pip install gdal==$(gdal-config --version)`

**Windows**: Download from [GIS Internals](https://www.gisinternals.com/release.php)

---

## Key Features

- **GPU Acceleration**: PyTorch-based with automatic CPU fallback
- **Memory Efficient**: Chunked processing for large datasets
- **Standards Compliant**: TEOS-10

