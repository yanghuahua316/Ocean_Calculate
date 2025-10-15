#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Script to extract DEM data using masks
Supports raster masks and vector masks (shapefiles)
Supports chunked processing for large raster data
Uses tqdm to display processing progress
Control processing flow through command line arguments
"""

import os
import argparse
import numpy as np
from osgeo import gdal, ogr, osr
from tqdm import tqdm
import time
import sys

# Enable GDAL exceptions
gdal.UseExceptions()

def create_parser():
    """Create command line argument parser"""
    parser = argparse.ArgumentParser(description='Extract DEM data using masks')
    parser.add_argument('-d', '--dem', required=True, help='Input DEM raster file path')
    parser.add_argument('-m', '--mask', required=True, help='Input mask file path (supports raster or vector files)')
    parser.add_argument('-o', '--output', required=True, help='Output raster file path')
    parser.add_argument('-b', '--block_size', type=int, default=1024,
                        help='Block size for chunked processing (pixels), default is 1024')
    parser.add_argument('-nd', '--nodata', type=float, default=-9999,
                        help='NoData value in output file, default is -9999')
    parser.add_argument('-c', '--compression', default='LZW',
                        help='Output file compression method, default is LZW')
    parser.add_argument('--bigtiff', action='store_true', default=True,
                        help='Enable BIGTIFF support for large files (enabled by default)')
    parser.add_argument('-a', '--all_touched', action='store_true',
                        help='Use all touched pixels (for vector masks), default is False')
    parser.add_argument('-v', '--verbose', action='store_true',
                        help='Display detailed information')
    return parser

def check_files(dem_path, mask_path):
    """Check if input files exist and are readable"""
    if not os.path.exists(dem_path):
        print(f"Error: DEM file '{dem_path}' does not exist")
        return False
    if not os.path.exists(mask_path):
        print(f"Error: Mask file '{mask_path}' does not exist")
        return False
    return True

def is_vector_file(file_path):
    """Determine if file is a vector file"""
    try:
        # Try to open as vector
        ds = ogr.Open(file_path)
        if ds is not None:
            ds = None
            return True
    except:
        pass
    return False

def rasterize_vector(vector_path, dem_path, all_touched=False, verbose=False):
    """Convert vector mask to temporary raster mask"""
    if verbose:
        print(f"Rasterizing vector mask '{vector_path}'...")

    # Open DEM file to get spatial reference
    dem_ds = gdal.Open(dem_path, gdal.GA_ReadOnly)
    if dem_ds is None:
        print(f"Error: Unable to open DEM file '{dem_path}'")
        return None

    # Get DEM dimensions and geographic transformation information
    cols = dem_ds.RasterXSize
    rows = dem_ds.RasterYSize
    geo_transform = dem_ds.GetGeoTransform()
    projection = dem_ds.GetProjection()

    # Create temporary raster file (ensure directory is writable, otherwise use temp directory)
    try:
        temp_dir = os.path.dirname(vector_path)
        # Test if directory is writable
        test_file = os.path.join(temp_dir, "write_test.tmp")
        with open(test_file, 'w') as f:
            f.write("test")
        os.remove(test_file)
    except:
        # If directory is not writable, use system temp directory
        if verbose:
            print(f"Warning: Directory '{temp_dir}' is not writable, using system temp directory")
        temp_dir = os.path.dirname(output_path) if os.access(os.path.dirname(output_path), os.W_OK) else None
        if temp_dir is None:
            import tempfile
            temp_dir = tempfile.gettempdir()

    temp_raster_path = os.path.join(temp_dir, f"temp_mask_{int(time.time())}.tif")

    # Create target raster dataset
    driver = gdal.GetDriverByName('GTiff')
    target_ds = driver.Create(temp_raster_path, cols, rows, 1, gdal.GDT_Byte)
    target_ds.SetGeoTransform(geo_transform)
    target_ds.SetProjection(projection)

    # Initialize to 0
    band = target_ds.GetRasterBand(1)
    band.Fill(0)
    band.SetNoDataValue(0)

    # Open vector file
    vector_ds = ogr.Open(vector_path)
    if vector_ds is None:
        print(f"Error: Unable to open vector file '{vector_path}'")
        return None

    # Rasterize each layer
    layer_count = vector_ds.GetLayerCount()
    for i in range(layer_count):
        layer = vector_ds.GetLayer(i)

        # Set rasterization options
        options = []
        if all_touched:
            options.append('ALL_TOUCHED=TRUE')

        # Rasterize vector layer
        err = gdal.RasterizeLayer(target_ds, [1], layer, burn_values=[1], options=options)
        if err != 0:
            print(f"Warning: Error occurred while rasterizing layer {i}")

    # Close datasets
    target_ds = None
    vector_ds = None
    dem_ds = None

    if verbose:
        print(f"Vector mask rasterization complete: '{temp_raster_path}'")

    return temp_raster_path

def extract_dem_with_mask(dem_path, mask_path, output_path, block_size=1024,
                         nodata=-9999, compression='LZW', all_touched=False, verbose=False, bigtiff=True):
    """Extract DEM data using mask, using chunked processing to support large files"""
    # Process vector mask
    is_vector = is_vector_file(mask_path)
    temp_mask_path = None

    if is_vector:
        if verbose:
            print(f"Vector mask detected: '{mask_path}'")
        # Convert vector mask to temporary raster
        temp_mask_path = rasterize_vector(mask_path, dem_path, all_touched, verbose)
        if temp_mask_path is None:
            return False
        # Update mask path to temporary raster
        mask_path = temp_mask_path

    try:
        # Open input files
        dem_ds = gdal.Open(dem_path, gdal.GA_ReadOnly)
        mask_ds = gdal.Open(mask_path, gdal.GA_ReadOnly)

        if dem_ds is None:
            print(f"Error: Unable to open DEM file '{dem_path}'")
            return False

        if mask_ds is None:
            print(f"Error: Unable to open mask file '{mask_path}'")
            return False

        # Get raster information
        cols = dem_ds.RasterXSize
        rows = dem_ds.RasterYSize
        bands = dem_ds.RasterCount
        dem_band = dem_ds.GetRasterBand(1)
        dem_nodata = dem_band.GetNoDataValue()
        mask_band = mask_ds.GetRasterBand(1)

        # Get valid values for mask (for rasterized vectors, valid value is 1)
        if mask_band.GetNoDataValue() is not None:
            mask_nodata = mask_band.GetNoDataValue()
        else:
            mask_nodata = 0

        # Create output file
        creation_options = ['COMPRESS=' + compression, 'TILED=YES']
        if bigtiff:
            creation_options.append('BIGTIFF=YES')

        driver = gdal.GetDriverByName('GTiff')
        out_ds = driver.Create(
            output_path,
            cols,
            rows,
            bands,
            dem_band.DataType,
            options=creation_options
        )

        # Set geographic reference information for output file
        out_ds.SetGeoTransform(dem_ds.GetGeoTransform())
        out_ds.SetProjection(dem_ds.GetProjection())
        out_band = out_ds.GetRasterBand(1)
        out_band.SetNoDataValue(nodata)

        # Calculate number of blocks to process
        n_blocks_x = int(np.ceil(cols / block_size))
        n_blocks_y = int(np.ceil(rows / block_size))
        total_blocks = n_blocks_x * n_blocks_y

        if verbose:
            print(f"Start processing: raster size {cols}x{rows}, block size {block_size}x{block_size}, total {total_blocks} data blocks")

        start_time = time.time()

        # Create progress bar using tqdm
        with tqdm(total=total_blocks, desc="Processing progress", unit="blocks") as pbar:
            for i in range(n_blocks_y):
                # Calculate actual size of current row block (handle edges)
                if i == n_blocks_y - 1:
                    actual_block_height = rows - i * block_size
                else:
                    actual_block_height = block_size

                y_offset = i * block_size

                for j in range(n_blocks_x):
                    # Calculate actual size of current column block (handle edges)
                    if j == n_blocks_x - 1:
                        actual_block_width = cols - j * block_size
                    else:
                        actual_block_width = block_size

                    x_offset = j * block_size

                    # Read DEM and mask block data
                    dem_data = dem_band.ReadAsArray(x_offset, y_offset, actual_block_width, actual_block_height)
                    mask_data = mask_band.ReadAsArray(x_offset, y_offset, actual_block_width, actual_block_height)

                    # Mask processing: set areas that don't meet mask conditions to NoData
                    if dem_nodata is not None:
                        # Preserve DEM's original NoData values
                        result = np.where(
                            (mask_data != mask_nodata) & (dem_data != dem_nodata),
                            dem_data,
                            nodata
                        )
                    else:
                        # If DEM has no NoData value, process based on mask only
                        result = np.where(mask_data != mask_nodata, dem_data, nodata)

                    # Write to output file
                    out_band.WriteArray(result, x_offset, y_offset)

                    # Update progress bar
                    pbar.update(1)

        # Calculate statistics
        out_band.ComputeStatistics(False)

        # Build pyramids
        out_ds.BuildOverviews("NEAREST", [2, 4, 8, 16, 32])

        # Cleanup and close
        out_ds = None
        dem_ds = None
        mask_ds = None

        elapsed_time = time.time() - start_time
        print(f"Processing complete, time elapsed: {elapsed_time:.2f} seconds")

        return True

    finally:
        # Clean up temporary files
        if temp_mask_path and os.path.exists(temp_mask_path):
            try:
                os.remove(temp_mask_path)
                if verbose:
                    print(f"Cleaned up temporary mask file: '{temp_mask_path}'")
            except:
                print(f"Warning: Unable to delete temporary mask file: '{temp_mask_path}'")

def main():
    """Main function"""
    # Parse command line arguments
    parser = create_parser()
    args = parser.parse_args()

    # Check input files
    if not check_files(args.dem, args.mask):
        sys.exit(1)

    # Execute mask extraction
    success = extract_dem_with_mask(
        args.dem,
        args.mask,
        args.output,
        block_size=args.block_size,
        nodata=args.nodata,
        compression=args.compression,
        all_touched=args.all_touched,
        verbose=args.verbose,
        bigtiff=args.bigtiff
    )

    if not success:
        sys.exit(1)

    print(f"DEM extraction complete: {args.output}")

if __name__ == "__main__":
    main()
