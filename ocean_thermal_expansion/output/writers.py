"""Output writers - Save results to files"""

import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np

from ..data.models import AnalysisResult

logger = logging.getLogger(__name__)


class ResultWriter:
    """Result writer - Save analysis results"""

    def __init__(self, output_dir: Path):
        """Initialize result writer

        Args:
            output_dir: Output directory
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def write_summary(self, result: AnalysisResult) -> Path:
        """Write result summary to JSON file

        Args:
            result: Analysis result

        Returns:
            Path to summary file
        """
        summary_path = self.output_dir / 'summary.json'

        summary = {
            'total_volume_change_km3': float(result.total_volume_change_km3),
            'sea_level_rise_mm': float(result.sea_level_rise_mm),
            'ocean_surface_area_km2': float(result.ocean_surface_area_km2),
            'total_ocean_volume_km3': float(result.total_ocean_volume_km3),
            'mean_volume_change_per_cell_km3': float(
                np.nanmean(result.volume_changes_per_layer)
            ),
            'depth_layers_processed': len(result.depth_layers),
            'depth_range': {
                'min_m': float(result.depth_layers[0]),
                'max_m': float(result.depth_layers[-1])
            }
        }

        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        logger.info(f"Summary saved to {summary_path}")
        return summary_path

    def write_detailed_results(
        self,
        result: AnalysisResult,
        include_arrays: bool = False
    ) -> Path:
        """Write detailed results to NPZ file

        Args:
            result: Analysis result
            include_arrays: Whether to include large arrays

        Returns:
            Path to results file
        """
        results_path = self.output_dir / 'detailed_results.npz'

        data_dict = {
            'depth_layers': result.depth_layers,
            'volume_changes_per_layer': result.volume_changes_per_layer,
            'total_volume_change_km3': result.total_volume_change_km3,
            'sea_level_rise_mm': result.sea_level_rise_mm,
            'ocean_surface_area_km2': result.ocean_surface_area_km2
        }

        if include_arrays and result.interpolated_data is not None:
            data_dict['interpolated_temp_2008'] = \
                result.interpolated_data.temperature_2008
            data_dict['interpolated_temp_2024'] = \
                result.interpolated_data.temperature_2024
            data_dict['interpolated_salt_2008'] = \
                result.interpolated_data.salinity_2008
            data_dict['interpolated_salt_2024'] = \
                result.interpolated_data.salinity_2024

        np.savez_compressed(results_path, **data_dict)

        logger.info(f"Detailed results saved to {results_path}")
        return results_path

    def write_text_report(self, result: AnalysisResult) -> Path:
        """Write human-readable text report

        Args:
            result: Analysis result

        Returns:
            Path to report file
        """
        report_path = self.output_dir / 'report.txt'

        report_lines = [
            "=" * 70,
            "Ocean Thermal Expansion Analysis Report",
            "=" * 70,
            "",
            "SUMMARY",
            "-" * 70,
            f"Total Volume Change:     {result.total_volume_change_km3:,.2f} km³",
            f"Sea Level Rise:          {result.sea_level_rise_mm:.4f} mm",
            f"Ocean Surface Area:      {result.ocean_surface_area_km2:,.2f} km²",
            f"Total Ocean Volume:      {result.total_ocean_volume_km3:,.2f} km³",
            "",
            "DEPTH ANALYSIS",
            "-" * 70,
            f"Number of Layers:        {len(result.depth_layers)}",
            f"Depth Range:             {result.depth_layers[0]:.1f} - "
            f"{result.depth_layers[-1]:.1f} m",
            f"Mean Volume Change/Layer: "
            f"{np.nanmean(result.volume_changes_per_layer):.4f} km³",
            "",
            "LAYER-BY-LAYER BREAKDOWN",
            "-" * 70,
        ]

        # Add layer details
        for i, (depth, vol_change) in enumerate(
            zip(result.depth_layers, result.volume_changes_per_layer)
        ):
            if not np.isnan(vol_change):
                report_lines.append(
                    f"Layer {i+1:3d} ({depth:7.1f}m): "
                    f"{vol_change:10.6f} km³"
                )

        report_lines.extend([
            "",
            "=" * 70,
            "End of Report",
            "=" * 70
        ])

        report_text = "\n".join(report_lines)

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_text)

        logger.info(f"Text report saved to {report_path}")
        return report_path


class CSVWriter:
    """CSV writer - Save results in CSV format"""

    def __init__(self, output_dir: Path):
        """Initialize CSV writer

        Args:
            output_dir: Output directory
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def write_depth_profile(self, result: AnalysisResult) -> Path:
        """Write depth profile to CSV

        Args:
            result: Analysis result

        Returns:
            Path to CSV file
        """
        csv_path = self.output_dir / 'depth_profile.csv'

        with open(csv_path, 'w', encoding='utf-8') as f:
            # Write header
            f.write('depth_m,volume_change_km3,cumulative_change_km3\n')

            # Write data
            cumulative = 0.0
            for depth, vol_change in zip(
                result.depth_layers,
                result.volume_changes_per_layer
            ):
                if not np.isnan(vol_change):
                    cumulative += vol_change
                    f.write(f'{depth:.2f},{vol_change:.8f},{cumulative:.8f}\n')

        logger.info(f"Depth profile CSV saved to {csv_path}")
        return csv_path

    def write_summary_csv(self, result: AnalysisResult) -> Path:
        """Write summary statistics to CSV

        Args:
            result: Analysis result

        Returns:
            Path to CSV file
        """
        csv_path = self.output_dir / 'summary.csv'

        with open(csv_path, 'w', encoding='utf-8') as f:
            f.write('metric,value,unit\n')
            f.write(
                f'total_volume_change,{result.total_volume_change_km3:.8f},km3\n'
            )
            f.write(f'sea_level_rise,{result.sea_level_rise_mm:.8f},mm\n')
            f.write(
                f'ocean_surface_area,{result.ocean_surface_area_km2:.2f},km2\n'
            )
            f.write(
                f'total_ocean_volume,{result.total_ocean_volume_km3:.2f},km3\n'
            )
            f.write(f'depth_layers,{len(result.depth_layers)},count\n')
            f.write(f'min_depth,{result.depth_layers[0]:.2f},m\n')
            f.write(f'max_depth,{result.depth_layers[-1]:.2f},m\n')

        logger.info(f"Summary CSV saved to {csv_path}")
        return csv_path
