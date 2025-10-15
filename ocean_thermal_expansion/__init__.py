"""
Ocean Thermal Expansion Calculator - Modular Version

A modular ocean thermal expansion calculator following Zen of Python principles.

Main Features:
- Clean modular architecture
- GPU-accelerated computation
- Smart memory management
- Type-safe data models
- Detailed logging and error handling

Quick Start:
    >>> from ocean_thermal_expansion.config import load_config
    >>> from ocean_thermal_expansion.orchestration import ThermalExpansionAnalyzer
    >>>
    >>> config = load_config('config.yaml')
    >>> analyzer = ThermalExpansionAnalyzer.from_config(config)
    >>> result = analyzer.run()
    >>> print(f"Sea level rise: {result.sea_level_rise_mm:.4f} mm")

Modules:
    - data: Data loading, model definitions, and preprocessing
    - utils: Logging, memory, timing, and I/O utilities
    - compute: GPU/CPU accelerated scientific computing
    - orchestration: Task coordination and parallel processing
    - output: Result writing and report generation
    - config: Configuration management

Version: 1.0.0 (Modular)
Based on: TEOS-10V4.py
"""

__version__ = "1.0.0-modular"
__author__ = "Ocean Thermal Expansion Team"

# Core components export
from .orchestration import ThermalExpansionAnalyzer
from .config import load_config, Config

# Export data models
from .data import (
    Coordinates,
    GEBCOData,
    OceanDataset,
    AnalysisResult,
    DataPaths
)

# Export computation components
from .compute import (
    GPUManager,
    GPUInterpolator,
    VolumeCalculator,
    ThermalExpansionCalculator
)

# Export utilities
from .utils import (
    setup_logging,
    MemoryMonitor,
    TimePredictor
)

__all__ = [
    # Core
    'ThermalExpansionAnalyzer',
    'load_config',
    'Config',

    # Data models
    'Coordinates',
    'GEBCOData',
    'OceanDataset',
    'AnalysisResult',
    'DataPaths',

    # Compute
    'GPUManager',
    'GPUInterpolator',
    'VolumeCalculator',
    'ThermalExpansionCalculator',

    # Utils
    'setup_logging',
    'MemoryMonitor',
    'TimePredictor',
]
