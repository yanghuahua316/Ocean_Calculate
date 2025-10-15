from osgeo import gdal
import numpy as np
from tqdm import tqdm
import os

def convert_arcsec_to_meters(dataset):
    """
    Calculate the actual distance (in meters) of pixels in longitude and latitude directions based on geographic reference information
    """
    # Get geographic transformation information
    geotransform = dataset.GetGeoTransform()
    # Resolution in longitude direction (degrees/pixel)
    lon_res_deg = geotransform[1]
    # Resolution in latitude direction (degrees/pixel)
    lat_res_deg = abs(geotransform[5])

    # Average Earth radius in meters
    earth_radius = 6371000

    # Calculate actual distance in longitude direction (east-west), using arc length formula L = r * θ, where θ is in radians
    pixel_width_m = earth_radius * np.radians(lon_res_deg)
    # Calculate actual distance in latitude direction (north-south)
    pixel_height_m = earth_radius * np.radians(lat_res_deg)

    return pixel_width_m, pixel_height_m

def calculate_lat_correction(dataset, row):
    """
    Calculate the distance correction factor in longitude direction for a specific latitude row
    """
    # Get geographic transformation information
    geotransform = dataset.GetGeoTransform()
    # Calculate latitude corresponding to this row
    lat = geotransform[3] + row * geotransform[5]
    # Latitude correction factor (1 at equator, decreases towards poles)
    correction = np.cos(np.radians(lat))
    return correction

def geometric_model_method_optimized(dem_file, chunk_size=1000):
    """
    Calculate ocean volume using chunked processing method

    Parameters:
    dem_file: DEM file path
    chunk_size: Chunk size

    Returns:
    total_volume: Calculated total ocean volume (cubic meters)
    """
    print(f"Start processing DEM file: {dem_file}")

    # Open DEM data file
    dataset = gdal.Open(dem_file)
    if dataset is None:
        raise ValueError("Unable to open file, please check if file path is correct.")

    # Get dataset information
    rows = dataset.RasterYSize
    cols = dataset.RasterXSize

    # Get NoData value
    band = dataset.GetRasterBand(1)
    nodata = band.GetNoDataValue()

    print(f"DEM size: {cols} x {rows} pixels")

    # Get pixel width and height (meters)
    pixel_width_m, pixel_height_m = convert_arcsec_to_meters(dataset)
    print(f"Base pixel size: {pixel_width_m:.2f} x {pixel_height_m:.2f} meters")

    # Get geographic projection information
    projection = dataset.GetProjection()
    print(f"Projection information: {projection}")

    # Check if latitude correction is needed
    needs_latitude_correction = "GEOGCS" in projection
    if needs_latitude_correction:
        print("Geographic coordinate system detected, applying latitude correction...")

    # Initialize total volume and pixel count
    total_volume = 0
    ocean_pixels = 0

    # Calculate number of row blocks to process
    num_row_blocks = (rows + chunk_size - 1) // chunk_size

    # Create total progress bar
    with tqdm(total=rows, desc="Calculating ocean volume") as pbar:
        # Read and process data in chunks
        for row_block in range(num_row_blocks):
            # Calculate current block's row range
            row_start = row_block * chunk_size
            row_end = min(row_start + chunk_size, rows)
            rows_to_read = row_end - row_start

            # Read current block's data
            dem_chunk = band.ReadAsArray(0, row_start, cols, rows_to_read)

            # Process each row in current block
            for i in range(rows_to_read):
                # Get current row's global index
                row_idx = row_start + i

                # Apply latitude correction (if needed)
                if needs_latitude_correction:
                    # Calculate latitude correction factor for current row
                    lat_correction = calculate_lat_correction(dataset, row_idx)
                    # Corrected pixel width
                    corrected_pixel_width = pixel_width_m * lat_correction
                else:
                    corrected_pixel_width = pixel_width_m

                # Calculate area of each pixel in current row
                pixel_area = corrected_pixel_width * pixel_height_m

                # Create mask for current row, excluding NoData values and non-negative values
                if nodata is not None:
                    valid_mask = dem_chunk[i, :] != nodata
                else:
                    valid_mask = np.ones(cols, dtype=bool)

                # Select only ocean areas (negative depths)
                ocean_mask = (dem_chunk[i, :] < 0) & valid_mask

                # Calculate number of ocean pixels in current row
                row_ocean_pixels = np.sum(ocean_mask)
                ocean_pixels += row_ocean_pixels

                if row_ocean_pixels > 0:
                    # Extract depth values from ocean areas and take absolute value
                    depths = np.abs(dem_chunk[i, ocean_mask])

                    # Calculate volume: each pixel's area × depth
                    row_volume = np.sum(depths * pixel_area)
                    total_volume += row_volume

                # Update progress bar
                pbar.update(1)

    # Convert to more readable units
    total_volume_km3 = total_volume / 1e9  # Cubic kilometers

    print(f"\nCalculation complete!")
    print(f"Total ocean pixels: {ocean_pixels:,}")
    print(f"Total ocean volume: {total_volume:} cubic meters")
    print(f"Total ocean volume: {total_volume_km3:} cubic kilometers")

    # Close dataset
    dataset = None

    return total_volume, total_volume_km3

def geometric_model_batch_processing(dem_file, chunk_size=1000):
    """
    Calculate ocean volume using more efficient batch processing method
    Features: Process complete data blocks at once instead of pixel-by-pixel, significantly improving performance

    Parameters:
    dem_file: DEM file path
    chunk_size: Chunk size

    Returns:
    total_volume: Calculated total ocean volume (cubic meters)
    """
    print(f"Start processing DEM file: {dem_file}")

    # Open DEM data file
    dataset = gdal.Open(dem_file)
    if dataset is None:
        raise ValueError("Unable to open file, please check if file path is correct.")

    # Get dataset information
    rows = dataset.RasterYSize
    cols = dataset.RasterXSize
    band = dataset.GetRasterBand(1)
    nodata = band.GetNoDataValue()

    print(f"DEM size: {cols} x {rows} pixels")

    # Get pixel width and height (meters)
    pixel_width_m, pixel_height_m = convert_arcsec_to_meters(dataset)
    print(f"Base pixel size: {pixel_width_m:.2f} x {pixel_height_m:.2f} meters")

    # Get geographic projection information
    projection = dataset.GetProjection()
    print(f"Projection information: {projection}")

    # Check if latitude correction is needed
    needs_latitude_correction = "GEOGCS" in projection
    if needs_latitude_correction:
        print("Geographic coordinate system detected, applying latitude correction...")

    # Initialize total volume and pixel count
    total_volume = 0
    ocean_pixels = 0

    # Calculate number of row blocks to process
    num_row_blocks = (rows + chunk_size - 1) // chunk_size

    # Create progress bar
    with tqdm(total=num_row_blocks, desc="Processing data blocks") as pbar:
        # Read and process data in chunks
        for row_block in range(num_row_blocks):
            # Calculate current block's row range
            row_start = row_block * chunk_size
            row_end = min(row_start + chunk_size, rows)
            rows_to_read = row_end - row_start

            # Read current block's data
            dem_chunk = band.ReadAsArray(0, row_start, cols, rows_to_read)

            # Create valid data mask
            if nodata is not None:
                valid_mask = dem_chunk != nodata
            else:
                valid_mask = np.ones_like(dem_chunk, dtype=bool)

            # Create ocean area mask (negative depths)
            ocean_mask = (dem_chunk < 0) & valid_mask

            # Calculate number of ocean pixels in current block
            block_ocean_pixels = np.sum(ocean_mask)
            ocean_pixels += block_ocean_pixels

            if block_ocean_pixels > 0:
                # Calculate volume for each row (considering latitude correction)
                block_volume = 0
                for i in range(rows_to_read):
                    # Get current row's global index
                    row_idx = row_start + i

                    # Current row's ocean mask
                    row_ocean_mask = ocean_mask[i, :]

                    # If current row has ocean pixels
                    if np.any(row_ocean_mask):
                        # Apply latitude correction (if needed)
                        if needs_latitude_correction:
                            lat_correction = calculate_lat_correction(dataset, row_idx)
                            corrected_pixel_width = pixel_width_m * lat_correction
                        else:
                            corrected_pixel_width = pixel_width_m

                        # Calculate area of each pixel in current row
                        pixel_area = corrected_pixel_width * pixel_height_m

                        # Extract depth values from ocean areas and take absolute value
                        depths = np.abs(dem_chunk[i, row_ocean_mask])

                        # Calculate volume for current row
                        row_volume = np.sum(depths * pixel_area)
                        block_volume += row_volume

                # Accumulate total volume
                total_volume += block_volume

            # Update progress bar
            pbar.update(1)

    # Convert to more readable units
    total_volume_km3 = total_volume / 1e9  # Cubic kilometers

    print(f"\nCalculation complete!")
    print(f"Total ocean pixels: {ocean_pixels:,}")
    print(f"Total ocean volume: {total_volume:.2f} cubic meters")
    print(f"Total ocean volume: {total_volume_km3:.2f} cubic kilometers")

    # Close dataset
    dataset = None

    return total_volume, total_volume_km3

# Usage example
if __name__ == "__main__":
    # Set GDAL to not display warnings
    gdal.UseExceptions()
    gdal.PushErrorHandler('CPLQuietErrorHandler')

    # Ocean DEM file path
    dem_file = "/data/yangchaofan/runV2/GEBCO_2024_evaluation_Ocean.tif"  # Replace with your file path

    # Try using batch processing method
    try:
        print("Calculating ocean volume using batch processing method...")
        volume, volume_km3 = geometric_model_batch_processing(dem_file, chunk_size=1000)
    except Exception as e:
        print(f"Batch processing method failed: {e}")
        print("Trying optimized row-by-row processing method...")
        try:
            volume, volume_km3 = geometric_model_method_optimized(dem_file, chunk_size=1000)
        except Exception as e:
            print(f"Calculation failed: {e}")
            exit(1)

    print("\nResults:")
    print(f"Global ocean volume: {volume:.2f} cubic meters")
    print(f"Global ocean volume: {volume_km3:.2f} cubic kilometers")

    # Print reference value comparison
    print("\nReference value comparison:")
    print("Estimated global ocean volume is approximately 1.335×10^9 cubic kilometers")
    print(f"Difference between calculated result and reference value: {abs(volume_km3 - 1.335e9)/1.335e9*100:.2f}%")
