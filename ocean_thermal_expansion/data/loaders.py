"""Data loaders - Focus on reading and initial processing from files"""

import logging
from pathlib import Path
import warnings

import netCDF4 as nc
import numpy as np
from osgeo import gdal

from .models import Coordinates, GEBCOData, OceanDataset
from .preprocessing import (
    normalize_longitude,
    ensure_sorted_coordinates,
    flip_if_needed,
    standardize_dimension_order,
    handle_fill_values,
    fix_missing_layers,
    ensure_contiguous
)

logger = logging.getLogger(__name__)


class NetCDFLoader:
    """NetCDF data loader"""

    def __init__(self, use_cache: bool = True):
        self.use_cache = use_cache
        self.coord_cache = {}

    def load(
        self,
        file_path: Path,
        var_candidates: list[str]
    ) -> tuple[np.ndarray, Coordinates]:
        """Load NetCDF data

        Args:
            file_path: NetCDF file path
            var_candidates: List of candidate variable names

        Returns:
            (data array, coordinates object)
        """
        logger.info(f"Loading NetCDF: {file_path.name}")

        with nc.Dataset(file_path, 'r') as ds:
            # Find variable
            var_name = self._find_variable(ds, var_candidates)

            # Read data
            var = ds.variables[var_name]
            logger.debug(f"Reading variable: {var_name}, shape: {var.shape}")

            # Convert to float32 to reduce memory usage
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                data = var[:].astype(np.float32)

            # Handle fill values
            fill_attrs = {
                attr: getattr(var, attr)
                for attr in ['_FillValue', 'missing_value']
                if hasattr(var, attr)
            }
            data = handle_fill_values(data, fill_attrs)

            # Read coordinates
            coords = self._load_coordinates(ds, file_path, var.dimensions)

            # Ensure dimension order and coordinate sorting
            data = standardize_dimension_order(data, var.dimensions)
            data, coords = self._standardize_data(data, coords)

            # Fix missing layers
            data = fix_missing_layers(data)

            # Ensure contiguity
            data = ensure_contiguous(data)

            # Data statistics
            valid_percent = np.sum(~np.isnan(data)) / np.prod(data.shape) * 100
            logger.info(
                f"Data loaded: shape {data.shape}, "
                f"valid data: {valid_percent:.1f}%"
            )

            return data, coords

    def _find_variable(
        self,
        ds: nc.Dataset,
        candidates: list[str]
    ) -> str:
        """Find variable name

        Args:
            ds: NetCDF dataset
            candidates: Candidate variable names

        Returns:
            Found variable name

        Raises:
            ValueError: Variable not found
        """
        # Exact match
        for candidate in candidates:
            if candidate in ds.variables:
                return candidate

        # Fuzzy match
        for candidate in candidates:
            for var_name in ds.variables.keys():
                if candidate.lower() in var_name.lower():
                    return var_name

        raise ValueError(f"Variable not found: {candidates}")

    def _load_coordinates(
        self,
        ds: nc.Dataset,
        file_path: Path,
        dimension_names: tuple[str, ...]
    ) -> Coordinates:
        """Load coordinate data

        Args:
            ds: NetCDF dataset
            file_path: File path (for caching)
            dimension_names: Dimension names

        Returns:
            Coordinates object
        """
        coord_maps = {
            'depth': ['depth', 'depth_std', 'z', 'level', 'lev'],
            'lat': ['lat', 'latitude', 'y'],
            'lon': ['lon', 'longitude', 'x']
        }

        coords = {}

        for coord_type, candidates in coord_maps.items():
            for candidate in candidates:
                if candidate not in ds.variables:
                    continue

                # Check cache
                cache_key = f"{file_path}_{candidate}"
                if self.use_cache and cache_key in self.coord_cache:
                    coords[coord_type] = self.coord_cache[cache_key].copy()
                    logger.debug(f"Using cached coordinates for {coord_type}")
                    break

                # Read coordinate
                coord_var = ds.variables[candidate]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    coord_data = coord_var[:].astype(np.float32)

                if hasattr(coord_data, 'mask'):
                    coord_data = np.ma.filled(coord_data, np.nan)

                # Normalize longitude
                if coord_type == 'lon':
                    coord_data = normalize_longitude(coord_data)

                coords[coord_type] = coord_data

                # Cache coordinates
                if self.use_cache:
                    self.coord_cache[cache_key] = coord_data.copy()

                break

        return Coordinates(
            lat=coords.get('lat', np.array([])),
            lon=coords.get('lon', np.array([])),
            depth=coords.get('depth', None)
        )

    def _standardize_data(
        self,
        data: np.ndarray,
        coords: Coordinates
    ) -> tuple[np.ndarray, Coordinates]:
        """Standardize data and coordinates

        Ensures:
        1. Latitude sorted from south to north
        2. Longitude sorted from west to east
        3. Data adjusted accordingly

        Args:
            data: Data array
            coords: Coordinates object

        Returns:
            (standardized data, standardized coordinates)
        """
        # Standardize latitude (south to north)
        coords.lat, data = flip_if_needed(
            coords.lat, data, axis=1, should_be_ascending=True
        )

        # Standardize longitude (west to east)
        coords.lon, data = ensure_sorted_coordinates(
            coords.lon, data, axis=2, ascending=True
        )

        return data, coords


class GEBCOLoader:
    """GEBCO bathymetry data loader"""

    def __init__(self, earth_radius: float = 6371000, use_cache: bool = True):
        self.earth_radius = earth_radius
        self.use_cache = use_cache
        self.cache = {}

    def load(self, gebco_file: Path) -> GEBCOData:
        """Load GEBCO data

        Args:
            gebco_file: GEBCO file path

        Returns:
            GEBCO data object
        """
        logger.info(f"Loading GEBCO: {gebco_file.name}")

        # Check cache
        cache_key = f"gebco_{gebco_file}"
        if self.use_cache and cache_key in self.cache:
            logger.info("Using cached GEBCO data")
            return self.cache[cache_key]

        # Open GDAL dataset
        dataset = gdal.Open(str(gebco_file))
        width = dataset.RasterXSize
        height = dataset.RasterYSize
        geotransform = dataset.GetGeoTransform()

        # Generate coordinates
        lon_min = geotransform[0]
        lon_res = geotransform[1]
        lat_max = geotransform[3]
        lat_res = geotransform[5]

        lons = np.linspace(
            lon_min, lon_min + width * lon_res,
            width, dtype=np.float32
        )
        lats = np.linspace(
            lat_max, lat_max + height * lat_res,
            height, dtype=np.float32
        )

        # Normalize coordinates
        lons = normalize_longitude(lons)

        # Standardize latitude (south to north)
        lats, flip_lat = self._ensure_ascending(lats)

        # Standardize longitude (west to east)
        lons, sorted_lon_idx = self._ensure_sorted(lons)

        # Read bathymetry
        band = dataset.GetRasterBand(1)
        bathymetry = band.ReadAsArray().astype(np.float32)

        dataset = None  # Release GDAL resources

        # Apply coordinate transformations
        if flip_lat:
            bathymetry = np.flipud(bathymetry).copy()

        if sorted_lon_idx is not None:
            bathymetry = bathymetry[:, sorted_lon_idx].copy()

        # Validate shape
        if bathymetry.shape != (len(lats), len(lons)):
            if bathymetry.shape == (len(lons), len(lats)):
                bathymetry = bathymetry.T.copy()
                logger.info("GEBCO data transposed to (lat, lon) format")

        # Calculate pixel properties
        base_area, lat_corrections = self._calculate_pixel_properties(
            lats, lons, geotransform
        )

        # Create ocean mask
        ocean_mask = ~np.isnan(bathymetry)

        # Data statistics
        valid_coverage = np.sum(ocean_mask) / ocean_mask.size
        logger.info(
            f"GEBCO data: {width}x{height}, "
            f"bathymetry shape: {bathymetry.shape}"
        )
        logger.info(
            f"Coordinate range: "
            f"lat [{lats.min():.2f}, {lats.max():.2f}], "
            f"lon [{lons.min():.2f}, {lons.max():.2f}]"
        )
        logger.info(f"Valid data coverage: {valid_coverage:.1%}")

        # Build result
        result = GEBCOData(
            lats=lats,
            lons=lons,
            bathymetry=bathymetry,
            geotransform=geotransform,
            base_area=base_area,
            lat_corrections=lat_corrections,
            ocean_mask=ocean_mask
        )

        # Cache result
        if self.use_cache:
            self.cache[cache_key] = result

        return result

    def _ensure_ascending(
        self,
        coords: np.ndarray
    ) -> tuple[np.ndarray, bool]:
        """Ensure coordinates are in ascending order

        Returns:
            (sorted coordinates, whether flip was performed)
        """
        if coords[0] > coords[-1]:
            return coords[::-1].copy(), True
        return coords.copy(), False

    def _ensure_sorted(
        self,
        coords: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Ensure coordinates are sorted

        Returns:
            (sorted coordinates, sort indices or None)
        """
        sorted_idx = np.argsort(coords)
        if np.array_equal(sorted_idx, np.arange(len(coords))):
            return coords.copy(), None
        return coords[sorted_idx].copy(), sorted_idx

    def _calculate_pixel_properties(
        self,
        lats: np.ndarray,
        lons: np.ndarray,
        geotransform: tuple
    ) -> tuple[float, np.ndarray]:
        """Calculate pixel area and latitude corrections

        Args:
            lats: Latitude array
            lons: Longitude array
            geotransform: GDAL geotransform parameters

        Returns:
            (base area, latitude correction factors array)
        """
        lon_res = abs(geotransform[1])
        lat_res = abs(geotransform[5])

        # Calculate base pixel area
        pixel_width = self.earth_radius * np.radians(lon_res)
        pixel_height = self.earth_radius * np.radians(lat_res)
        base_area = pixel_width * pixel_height

        # Latitude correction factors (cos latitude)
        lat_corrections = np.cos(np.radians(lats)).astype(np.float32)

        return base_area, lat_corrections


def load_all_data(
    gebco_path: Path,
    temp_2008_path: Path,
    temp_2024_path: Path,
    salt_2008_path: Path,
    salt_2024_path: Path
) -> tuple[GEBCOData, OceanDataset]:
    """Load all data at once

    Args:
        gebco_path: GEBCO file path
        temp_2008_path: 2008 temperature file path
        temp_2024_path: 2024 temperature file path
        salt_2008_path: 2008 salinity file path
        salt_2024_path: 2024 salinity file path

    Returns:
        (GEBCO data, ocean dataset)
    """
    # Load GEBCO
    gebco_loader = GEBCOLoader()
    gebco_data = gebco_loader.load(gebco_path)

    # Load NetCDF
    nc_loader = NetCDFLoader()

    temp_2008, coords = nc_loader.load(
        temp_2008_path, ['temperature', 'temp', 'sea_temp']
    )
    temp_2024, _ = nc_loader.load(
        temp_2024_path, ['temperature', 'temp', 'sea_temp']
    )
    salt_2008, _ = nc_loader.load(
        salt_2008_path, ['salinity', 'salt', 'sea_salt']
    )
    salt_2024, _ = nc_loader.load(
        salt_2024_path, ['salinity', 'salt', 'sea_salt']
    )

    # Build dataset
    ocean_data = OceanDataset(
        temperature_2008=temp_2008,
        temperature_2024=temp_2024,
        salinity_2008=salt_2008,
        salinity_2024=salt_2024,
        coordinates=coords
    )

    return gebco_data, ocean_data
