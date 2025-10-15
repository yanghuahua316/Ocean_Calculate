"""Data module - Data loading, model definitions, and preprocessing"""

from .models import (
    Coordinates,
    GEBCOData,
    OceanDataLayer,
    OceanDataset,
    ChunkSpec,
    LayerResult,
    AnalysisResult,
    DataPaths
)

from .loaders import (
    NetCDFLoader,
    GEBCOLoader,
    load_all_data
)

from .preprocessing import (
    normalize_longitude,
    ensure_sorted_coordinates,
    flip_if_needed,
    standardize_dimension_order,
    handle_fill_values,
    fix_missing_layers,
    ensure_contiguous
)

__all__ = [
    # Models
    'Coordinates',
    'GEBCOData',
    'OceanDataLayer',
    'OceanDataset',
    'ChunkSpec',
    'LayerResult',
    'AnalysisResult',
    'DataPaths',
    # Loaders
    'NetCDFLoader',
    'GEBCOLoader',
    'load_all_data',
    # Preprocessing
    'normalize_longitude',
    'ensure_sorted_coordinates',
    'flip_if_needed',
    'standardize_dimension_order',
    'handle_fill_values',
    'fix_missing_layers',
    'ensure_contiguous',
]
