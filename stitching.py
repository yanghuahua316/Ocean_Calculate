# -*- coding: utf-8 -*-
"""
Stitch raster images using VRT method
"""
from osgeo import gdal
import os
from glob import glob
import sys


def mosaic_with_vrt(input_dir, output_file, file_pattern="*.tif", no_data_value=None):
    """
    Stitch raster images using GDAL's VRT (Virtual Raster) functionality

    Parameters:
        input_dir (str): Input directory path containing raster files
        output_file (str): Output file path for stitched result
        file_pattern (str): File matching pattern, default is "*.tif"
        no_data_value (float): No data value, default is None

    Returns:
        bool: Returns True on success, False on failure
    """
    try:
        # Set GDAL error handling
        gdal.UseExceptions()

        # Get all raster file paths
        raster_files = glob(os.path.join(input_dir, file_pattern))
        if not raster_files:
            print(f"No files matching {file_pattern} found in directory {input_dir}")
            return False

        print(f"Found {len(raster_files)} raster files")

        # Create temporary VRT file
        vrt_file = output_file + ".vrt"

        # Set VRT options
        vrt_options = gdal.BuildVRTOptions(
            resampleAlg='nearest',  # Resample algorithm
            addAlpha=False,  # Whether to add Alpha channel
            separate=False  # Whether to separate bands
        )

        # Build VRT
        print("Creating VRT file...")
        vrt_ds = gdal.BuildVRT(vrt_file, raster_files, options=vrt_options)
        if vrt_ds is None:
            print("Failed to create VRT file")
            return False

        # Set translation options
        translate_options = None
        if no_data_value is not None:
            translate_options = gdal.TranslateOptions(
                format='GTiff',
                creationOptions=[
                    'COMPRESS=LZW',  # Use LZW compression
                    'TILED=YES',  # Use tiled storage
                    'BIGTIFF=IF_SAFER'  # Use BigTIFF for large files
                ],
                noData=no_data_value
            )
        else:
            translate_options = gdal.TranslateOptions(
                format='GTiff',
                creationOptions=[
                    'COMPRESS=LZW',
                    'TILED=YES',
                    'BIGTIFF=IF_SAFER'
                ]
            )

        # Execute VRT to GeoTIFF conversion
        print(f"Converting VRT to GeoTIFF: {output_file}")
        gdal.Translate(output_file, vrt_ds, options=translate_options)

        # Close dataset
        vrt_ds = None

        # Delete temporary VRT file
        if os.path.exists(vrt_file):
            os.remove(vrt_file)
            print(f"Removed temporary VRT file: {vrt_file}")

        # Build pyramids (optional, improves display speed)
        output_ds = gdal.Open(output_file, gdal.GA_Update)
        if output_ds:
            print("Building pyramids...")
            output_ds.BuildOverviews("AVERAGE", [2, 4, 8, 16, 32])
            output_ds = None

        print(f"Raster stitching complete, saved to: {output_file}")
        return True

    except Exception as e:
        print(f"Error during raster stitching: {str(e)}")
        # Clean up temporary files
        if os.path.exists(vrt_file):
            os.remove(vrt_file)
        return False


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python vrt_mosaic.py input_directory output_file [file_pattern] [no_data_value]")
        print("Example: python vrt_mosaic.py ./input_rasters ./output/mosaic.tif *.tif -9999")
        sys.exit(1)

    # Parse command line arguments
    input_dir = sys.argv[1]
    output_file = sys.argv[2]
    file_pattern = sys.argv[3] if len(sys.argv) > 3 else "*.tif"
    no_data_value = float(sys.argv[4]) if len(sys.argv) > 4 else None

    # Execute stitching
    mosaic_with_vrt(input_dir, output_file, file_pattern, no_data_value)
