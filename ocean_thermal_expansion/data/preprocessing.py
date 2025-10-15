"""Data preprocessing utilities - Coordinate normalization, missing value handling, etc."""

import numpy as np
import logging

logger = logging.getLogger(__name__)


def normalize_longitude(lon: np.ndarray) -> np.ndarray:
    """Normalize longitude to [-180, 180] range

    Args:
        lon: Longitude array

    Returns:
        Normalized longitude array
    """
    lon = np.asarray(lon)
    return np.mod(lon + 180, 360) - 180


def ensure_sorted_coordinates(
    coords: np.ndarray,
    data: np.ndarray,
    axis: int,
    ascending: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Ensure coordinates are sorted and rearrange data accordingly

    Args:
        coords: Coordinate array
        data: Data array
        axis: Axis to sort
        ascending: Whether to sort in ascending order

    Returns:
        (sorted coordinates, rearranged data)
    """
    if ascending:
        sorted_idx = np.argsort(coords)
    else:
        sorted_idx = np.argsort(coords)[::-1]

    # Check if already sorted
    if np.array_equal(sorted_idx, np.arange(len(coords))):
        return coords.copy(), data.copy()

    # Rearrange coordinates
    sorted_coords = coords[sorted_idx].copy()

    # Rearrange data
    if data.ndim == 3:
        idx = [slice(None)] * 3
        idx[axis] = sorted_idx
        sorted_data = data[tuple(idx)].copy()
    else:
        sorted_data = data[sorted_idx].copy()

    return sorted_coords, sorted_data


def flip_if_needed(
    coords: np.ndarray,
    data: np.ndarray,
    axis: int,
    should_be_ascending: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Flip coordinates and data if needed

    Args:
        coords: Coordinate array
        data: Data array
        axis: Axis to flip
        should_be_ascending: Whether coordinates should be ascending

    Returns:
        (processed coordinates, processed data)
    """
    is_ascending = coords[0] < coords[-1]

    if is_ascending != should_be_ascending:
        coords = coords[::-1].copy()
        if data.ndim == 3:
            data = np.flip(data, axis=axis).copy()
        else:
            data = np.flip(data, axis=0).copy()
        logger.debug(f"Flipped axis {axis} to {'ascending' if should_be_ascending else 'descending'}")

    return coords, data


def standardize_dimension_order(
    data: np.ndarray,
    dimension_names: tuple[str, ...]
) -> np.ndarray:
    """Standardize dimension order to [depth, lat, lon]

    Args:
        data: Data array
        dimension_names: Current dimension names tuple

    Returns:
        Rearranged data
    """
    if len(data.shape) != 3:
        return data

    target_order = ['depth', 'lat', 'lon']
    current_order = []

    # Identify current dimensions
    for dim_name in dimension_names:
        dim_lower = dim_name.lower()
        if any(k in dim_lower for k in ['depth', 'z', 'lev']):
            current_order.append('depth')
        elif any(k in dim_lower for k in ['lat', 'y']):
            current_order.append('lat')
        elif any(k in dim_lower for k in ['lon', 'x']):
            current_order.append('lon')

    if current_order == target_order or len(current_order) != 3:
        return data

    # Calculate transpose order
    axes = [current_order.index(target) for target in target_order]
    transposed = np.transpose(data, axes)

    logger.info(f"Dimension reordered: {current_order} -> {target_order}")
    return transposed


def handle_fill_values(
    data: np.ndarray,
    fill_value_attrs: dict[str, any]
) -> np.ndarray:
    """Handle various fill values, converting them to NaN

    Args:
        data: Data array
        fill_value_attrs: Fill value attributes dictionary

    Returns:
        Processed data
    """
    # Handle masked array
    if hasattr(data, 'mask'):
        data = np.ma.filled(data, np.nan)

    # Collect all possible fill values
    fill_values = []
    for attr_name in ['_FillValue', 'missing_value']:
        if attr_name in fill_value_attrs:
            fill_val = fill_value_attrs[attr_name]
            if isinstance(fill_val, (list, tuple, np.ndarray)):
                if len(fill_val) > 0:
                    fill_values.append(float(fill_val[0]))
            elif fill_val is not None:
                fill_values.append(float(fill_val))

    # Add common fill values
    fill_values.extend([-999, -9999, -99999, 1e20, 9.96921e36])

    # Batch replacement
    for fill_val in set(fill_values):
        if not np.isnan(fill_val):
            data = np.where(np.abs(data - fill_val) < 1e-6, np.nan, data)

    return data


def fix_missing_layers(data: np.ndarray) -> np.ndarray:
    """Fix missing data layers

    Use nearest valid layer data to fill missing layers

    Args:
        data: 3D data array (depth, lat, lon)

    Returns:
        Fixed data
    """
    if len(data.shape) != 3:
        return data

    n_depths, n_lats, n_lons = data.shape
    fixed_data = data.copy()

    # Calculate valid data percentage per layer
    valid_counts = np.sum(~np.isnan(data), axis=(1, 2))
    valid_percents = valid_counts / (n_lats * n_lons) * 100

    # Find layers to fix
    layers_to_fix = np.where(valid_percents < 1)[0]

    if len(layers_to_fix) == 0:
        return data.copy()

    logger.info(f"Fixing {len(layers_to_fix)} layers with insufficient data")

    # Find all valid layers
    valid_layers = np.where(valid_percents >= 1)[0]

    if len(valid_layers) == 0:
        logger.warning("No valid layers found, cannot fix missing layers")
        return data.copy()

    # Fix each missing layer
    for depth_idx in layers_to_fix:
        distances = np.abs(valid_layers - depth_idx)
        nearest_idx = valid_layers[np.argmin(distances)]
        fixed_data[depth_idx] = fixed_data[nearest_idx].copy()

        logger.debug(
            f"Layer {depth_idx} ({valid_percents[depth_idx]:.1f}% valid) "
            f"replaced with layer {nearest_idx}"
        )

    return fixed_data


def ensure_contiguous(data: np.ndarray) -> np.ndarray:
    """Ensure array is contiguous in memory

    Args:
        data: Input array

    Returns:
        Contiguous array
    """
    if not data.flags['C_CONTIGUOUS']:
        return np.ascontiguousarray(data)
    return data
