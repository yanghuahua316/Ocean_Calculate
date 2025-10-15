# Ocean Thermal Expansion Calculator

[![Python](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![TEOS-10](https://img.shields.io/badge/TEOS--10-compliant-green.svg)](http://www.teos-10.org/)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A GPU-accelerated ocean thermal expansion calculator implementing TEOS-10 standards with a clean, modular Python architecture.

## Overview

This project calculates ocean thermal expansion and sea level rise by analyzing temperature and salinity changes across depth layers. Built following **Zen of Python** principles, it transforms a monolithic 1,832-line script into a maintainable, modular codebase.

### Key Features

- **GPU Acceleration**: PyTorch-based interpolation with automatic CPU fallback
- **TEOS-10 Compliant**: Uses Gibbs SeaWater (GSW) library for accurate thermodynamic calculations
- **Smart Memory Management**: Multi-level thresholds with intelligent cleanup strategies
- **Type-Safe**: Complete type hints and dataclass-based data models
- **Modular Architecture**: Clean separation of concerns across layers
- **Comprehensive Logging**: Detailed progress tracking and error reporting

### Performance Highlights

- Mixed precision (FP16/FP32) support for faster computation
- Parallel depth layer processing
- Coordinate caching for reduced I/O overhead
- Memory-efficient interpolation

## Quick Start

### Installation

```bash

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# For CUDA support (choose your version)
pip install torch==2.0.0+cu118 --index-url https://download.pytorch.org/whl/cu118  # CUDA 11.8
# pip install torch==2.0.0+cu121 --index-url https://download.pytorch.org/whl/cu121  # CUDA 12.1
```

### Basic Usage

```python
from ocean_thermal_expansion.config import Config, DataPaths, ComputeConfig, OutputConfig
from ocean_thermal_expansion.orchestration import ThermalExpansionAnalyzer
from pathlib import Path

# Configure data paths
data_paths = DataPaths(
    gebco_file=Path("/path/to/gebco.tif"),
    temp_2008_file=Path("/path/to/temp_2008.nc"),
    temp_2024_file=Path("/path/to/temp_2024.nc"),
    salt_2008_file=Path("/path/to/salt_2008.nc"),
    salt_2024_file=Path("/path/to/salt_2024.nc")
)

# Create configuration
config = Config(
    data_paths=data_paths,
    compute=ComputeConfig(device_ids=[0, 1], use_mixed_precision=True),
    output=OutputConfig(output_dir=Path("./results/"))
)

# Run analysis
analyzer = ThermalExpansionAnalyzer.from_config(config)
result = analyzer.run()

# Display results
print(f"Sea level rise: {result.sea_level_rise_mm:.4f} mm")
print(f"Total volume change: {result.total_volume_change_km3:.4f} km³")
```

### Command Line Interface

```bash
# Run with default configuration
python main.py

# Specify custom output directory
python main.py --output ./custom_results/

# Enable debug logging
python main.py --log-level DEBUG
```

## Project Structure

```
ocean_thermal_expansion/
├── main.py                     # Entry point
├── requirements.txt            # Dependencies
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
```

## Requirements

### Python Dependencies

- Python >= 3.9
- NumPy >= 1.24.0
- PyTorch >= 2.0.0
- netCDF4 >= 1.6.0
- GDAL >= 3.6.0
- GSW >= 3.6.0 (TEOS-10)
- pandas >= 2.0.0
- scipy >= 1.10.0
- psutil >= 5.9.0
- PyYAML >= 6.0

### System Requirements

- CUDA-capable GPU (recommended, but CPU fallback available)
- 256GB+ RAM for large datasets
- Sufficient disk space for output files
