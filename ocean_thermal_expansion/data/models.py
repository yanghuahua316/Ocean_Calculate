"""Data models - Clean data structures using dataclass

This module defines all core data structures for the ocean thermal expansion calculator.
All models use @dataclass for type safety and clarity.
"""

from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass
class Coordinates:
    """Coordinate system for ocean data

    Attributes:
        lat: Latitude array (south to north, -90 to 90)
        lon: Longitude array (west to east, -180 to 180)
        depth: Depth array in meters (optional)
    """
    lat: np.ndarray
    lon: np.ndarray
    depth: np.ndarray | None = None

    def __post_init__(self):
        """Ensure coordinate data is contiguous in memory"""
        self.lat = np.ascontiguousarray(self.lat)
        self.lon = np.ascontiguousarray(self.lon)
        if self.depth is not None:
            self.depth = np.ascontiguousarray(self.depth)


@dataclass
class GEBCOData:
    """GEBCO bathymetry data

    Attributes:
        lats: Latitude coordinates
        lons: Longitude coordinates
        bathymetry: Bathymetry data (negative values for ocean depth)
        geotransform: GDAL geotransform parameters
        base_area: Base pixel area in square meters
        lat_corrections: Latitude correction factors (cos(lat))
        ocean_mask: Boolean mask for ocean pixels
    """
    lats: np.ndarray
    lons: np.ndarray
    bathymetry: np.ndarray
    geotransform: tuple
    base_area: float
    lat_corrections: np.ndarray
    ocean_mask: np.ndarray

    def __post_init__(self):
        """Validate data consistency"""
        assert self.bathymetry.shape == (len(self.lats), len(self.lons)), \
            f"Bathymetry shape mismatch: {self.bathymetry.shape} vs ({len(self.lats)}, {len(self.lons)})"
        assert len(self.lat_corrections) == len(self.lats), \
            "Latitude corrections length mismatch"


@dataclass
class OceanDataLayer:
    """Ocean data for a single depth layer

    Attributes:
        temperature_2008: Temperature data for 2008
        temperature_2024: Temperature data for 2024
        salinity_2008: Salinity data for 2008
        salinity_2024: Salinity data for 2024
        depth: Depth of this layer in meters
        thickness: Thickness of this layer in meters
    """
    temperature_2008: np.ndarray
    temperature_2024: np.ndarray
    salinity_2008: np.ndarray
    salinity_2024: np.ndarray
    depth: float
    thickness: float

    def validate(self) -> bool:
        """Validate data shape consistency

        Returns:
            True if all arrays have the same shape
        """
        shapes = [
            self.temperature_2008.shape,
            self.temperature_2024.shape,
            self.salinity_2008.shape,
            self.salinity_2024.shape
        ]
        return len(set(shapes)) == 1


@dataclass
class OceanDataset:
    """Complete ocean dataset (all depth layers)

    Attributes:
        temperature_2008: Temperature data for 2008, shape: (n_depths, n_lats, n_lons)
        temperature_2024: Temperature data for 2024
        salinity_2008: Salinity data for 2008
        salinity_2024: Salinity data for 2024
        coordinates: Coordinate system
    """
    temperature_2008: np.ndarray
    temperature_2024: np.ndarray
    salinity_2008: np.ndarray
    salinity_2024: np.ndarray
    coordinates: Coordinates

    @property
    def n_layers(self) -> int:
        """Number of depth layers"""
        return len(self.coordinates.depth)

    def get_layer(self, layer_idx: int) -> OceanDataLayer:
        """Get data for a specific depth layer

        Args:
            layer_idx: Index of the depth layer

        Returns:
            OceanDataLayer object containing data for this layer
        """
        depth = self.coordinates.depth[layer_idx]

        # Calculate layer thickness
        if layer_idx == 0:
            thickness = (self.coordinates.depth[1] - depth
                        if self.n_layers > 1 else 50)
        elif layer_idx == self.n_layers - 1:
            thickness = depth - self.coordinates.depth[layer_idx - 1]
        else:
            thickness = (self.coordinates.depth[layer_idx + 1] -
                        self.coordinates.depth[layer_idx - 1]) / 2

        return OceanDataLayer(
            temperature_2008=self.temperature_2008[layer_idx].copy(),
            temperature_2024=self.temperature_2024[layer_idx].copy(),
            salinity_2008=self.salinity_2008[layer_idx].copy(),
            salinity_2024=self.salinity_2024[layer_idx].copy(),
            depth=depth,
            thickness=thickness
        )


@dataclass
class ChunkSpec:
    """Specification for a data chunk

    Attributes:
        lat_start: Starting latitude index
        lat_end: Ending latitude index
        lon_start: Starting longitude index
        lon_end: Ending longitude index
        chunk_idx: Chunk index
    """
    lat_start: int
    lat_end: int
    lon_start: int
    lon_end: int
    chunk_idx: int

    @property
    def lat_size(self) -> int:
        """Latitude dimension size"""
        return self.lat_end - self.lat_start

    @property
    def lon_size(self) -> int:
        """Longitude dimension size"""
        return self.lon_end - self.lon_start

    @property
    def total_pixels(self) -> int:
        """Total number of pixels in this chunk"""
        return self.lat_size * self.lon_size


@dataclass
class LayerResult:
    """Calculation result for a single depth layer

    Attributes:
        layer_idx: Index of the depth layer
        depth: Depth in meters
        volume: Total ocean volume in this layer (m³)
        volume_change: Volume change due to thermal expansion (m³)
        chunks_processed: Number of chunks processed
        processing_time: Processing time in seconds
    """
    layer_idx: int
    depth: float
    volume: float
    volume_change: float
    chunks_processed: int
    processing_time: float


@dataclass
class AnalysisResult:
    """Complete analysis result

    Attributes:
        total_volume: Total ocean volume (m³)
        total_volume_change: Total volume change (m³)
        sea_level_rise_mm: Sea level rise in millimeters
        annual_rate_mm: Annual rate of sea level rise (mm/year)
        processing_time_seconds: Total processing time in seconds
        results_by_depth: Results for each depth layer
        total_layers: Total number of layers processed
        version: Version identifier
    """
    total_volume: float
    total_volume_change: float
    sea_level_rise_mm: float
    annual_rate_mm: float
    processing_time_seconds: float
    results_by_depth: list[LayerResult]
    total_layers: int
    version: str = "modular_v1"

    @property
    def processing_time_minutes(self) -> float:
        """Processing time in minutes"""
        return self.processing_time_seconds / 60


@dataclass
class DataPaths:
    """Data file paths configuration

    Attributes:
        gebco_2008: Path to GEBCO 2008 bathymetry file
        gebco_2024: Path to GEBCO 2024 bathymetry file
        temp_2008: Path to 2008 temperature NetCDF file
        temp_2024: Path to 2024 temperature NetCDF file
        salt_2008: Path to 2008 salinity NetCDF file
        salt_2024: Path to 2024 salinity NetCDF file
    """
    gebco_2008: Path
    gebco_2024: Path
    temp_2008: Path
    temp_2024: Path
    salt_2008: Path
    salt_2024: Path

    def __post_init__(self):
        """Convert all paths to Path objects"""
        self.gebco_2008 = Path(self.gebco_2008)
        self.gebco_2024 = Path(self.gebco_2024)
        self.temp_2008 = Path(self.temp_2008)
        self.temp_2024 = Path(self.temp_2024)
        self.salt_2008 = Path(self.salt_2008)
        self.salt_2024 = Path(self.salt_2024)

    def validate(self) -> bool:
        """Validate that all required files exist

        Returns:
            True if all files exist
        """
        required_files = [
            self.temp_2008, self.temp_2024,
            self.salt_2008, self.salt_2024
        ]

        # At least one GEBCO file must exist
        gebco_exists = self.gebco_2008.exists() or self.gebco_2024.exists()

        all_exist = all(f.exists() for f in required_files) and gebco_exists
        return all_exist
