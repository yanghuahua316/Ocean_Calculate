"""Visualization module - Generate plots and figures"""

import logging
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

from ..data.models import AnalysisResult

logger = logging.getLogger(__name__)


class Visualizer:
    """Visualizer - Generate plots for analysis results"""

    def __init__(self, output_dir: Path, dpi: int = 300):
        """Initialize visualizer

        Args:
            output_dir: Output directory for plots
            dpi: Resolution for saved figures
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.dpi = dpi

        # Set plot style
        plt.style.use('seaborn-v0_8-darkgrid')

    def plot_depth_profile(self, result: AnalysisResult) -> Path:
        """Plot volume change vs depth

        Args:
            result: Analysis result

        Returns:
            Path to saved figure
        """
        fig, ax = plt.subplots(figsize=(10, 8))

        valid_mask = ~np.isnan(result.volume_changes_per_layer)
        depths = result.depth_layers[valid_mask]
        changes = result.volume_changes_per_layer[valid_mask]

        ax.plot(changes, depths, 'b-', linewidth=2, label='Volume Change')
        ax.axvline(x=0, color='k', linestyle='--', alpha=0.3)

        ax.set_xlabel('Volume Change (km³)', fontsize=12)
        ax.set_ylabel('Depth (m)', fontsize=12)
        ax.set_title('Ocean Thermal Expansion by Depth', fontsize=14, fontweight='bold')
        ax.invert_yaxis()
        ax.grid(True, alpha=0.3)
        ax.legend()

        plt.tight_layout()

        output_path = self.output_dir / 'depth_profile.png'
        plt.savefig(output_path, dpi=self.dpi, bbox_inches='tight')
        plt.close()

        logger.info(f"Depth profile plot saved to {output_path}")
        return output_path

    def plot_cumulative_change(self, result: AnalysisResult) -> Path:
        """Plot cumulative volume change with depth

        Args:
            result: Analysis result

        Returns:
            Path to saved figure
        """
        fig, ax = plt.subplots(figsize=(10, 8))

        valid_mask = ~np.isnan(result.volume_changes_per_layer)
        depths = result.depth_layers[valid_mask]
        changes = result.volume_changes_per_layer[valid_mask]
        cumulative = np.cumsum(changes)

        ax.plot(cumulative, depths, 'r-', linewidth=2, label='Cumulative Change')
        ax.axvline(x=0, color='k', linestyle='--', alpha=0.3)

        ax.set_xlabel('Cumulative Volume Change (km³)', fontsize=12)
        ax.set_ylabel('Depth (m)', fontsize=12)
        ax.set_title('Cumulative Thermal Expansion', fontsize=14, fontweight='bold')
        ax.invert_yaxis()
        ax.grid(True, alpha=0.3)
        ax.legend()

        plt.tight_layout()

        output_path = self.output_dir / 'cumulative_change.png'
        plt.savefig(output_path, dpi=self.dpi, bbox_inches='tight')
        plt.close()

        logger.info(f"Cumulative change plot saved to {output_path}")
        return output_path

    def plot_layer_contribution(
        self,
        result: AnalysisResult,
        top_n: int = 20
    ) -> Path:
        """Plot top contributing depth layers

        Args:
            result: Analysis result
            top_n: Number of top layers to show

        Returns:
            Path to saved figure
        """
        fig, ax = plt.subplots(figsize=(12, 8))

        valid_mask = ~np.isnan(result.volume_changes_per_layer)
        depths = result.depth_layers[valid_mask]
        changes = result.volume_changes_per_layer[valid_mask]

        # Get top contributors by absolute value
        abs_changes = np.abs(changes)
        top_indices = np.argsort(abs_changes)[-top_n:][::-1]

        top_depths = depths[top_indices]
        top_changes = changes[top_indices]

        colors = ['red' if x < 0 else 'blue' for x in top_changes]

        ax.barh(range(len(top_changes)), top_changes, color=colors, alpha=0.7)
        ax.set_yticks(range(len(top_changes)))
        ax.set_yticklabels([f'{d:.0f}m' for d in top_depths])
        ax.set_xlabel('Volume Change (km³)', fontsize=12)
        ax.set_ylabel('Depth Layer', fontsize=12)
        ax.set_title(
            f'Top {top_n} Contributing Depth Layers',
            fontsize=14,
            fontweight='bold'
        )
        ax.axvline(x=0, color='k', linestyle='-', alpha=0.3)
        ax.grid(True, alpha=0.3, axis='x')

        plt.tight_layout()

        output_path = self.output_dir / 'layer_contribution.png'
        plt.savefig(output_path, dpi=self.dpi, bbox_inches='tight')
        plt.close()

        logger.info(f"Layer contribution plot saved to {output_path}")
        return output_path

    def plot_summary_dashboard(self, result: AnalysisResult) -> Path:
        """Create summary dashboard with multiple subplots

        Args:
            result: Analysis result

        Returns:
            Path to saved figure
        """
        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)

        valid_mask = ~np.isnan(result.volume_changes_per_layer)
        depths = result.depth_layers[valid_mask]
        changes = result.volume_changes_per_layer[valid_mask]
        cumulative = np.cumsum(changes)

        # Subplot 1: Depth profile
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.plot(changes, depths, 'b-', linewidth=2)
        ax1.axvline(x=0, color='k', linestyle='--', alpha=0.3)
        ax1.set_xlabel('Volume Change (km³)')
        ax1.set_ylabel('Depth (m)')
        ax1.set_title('Volume Change by Depth')
        ax1.invert_yaxis()
        ax1.grid(True, alpha=0.3)

        # Subplot 2: Cumulative change
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.plot(cumulative, depths, 'r-', linewidth=2)
        ax2.axvline(x=0, color='k', linestyle='--', alpha=0.3)
        ax2.set_xlabel('Cumulative Change (km³)')
        ax2.set_ylabel('Depth (m)')
        ax2.set_title('Cumulative Expansion')
        ax2.invert_yaxis()
        ax2.grid(True, alpha=0.3)

        # Subplot 3: Histogram
        ax3 = fig.add_subplot(gs[1, 0])
        ax3.hist(changes, bins=50, color='green', alpha=0.7, edgecolor='black')
        ax3.axvline(x=0, color='k', linestyle='--', linewidth=2)
        ax3.set_xlabel('Volume Change (km³)')
        ax3.set_ylabel('Frequency')
        ax3.set_title('Distribution of Volume Changes')
        ax3.grid(True, alpha=0.3, axis='y')

        # Subplot 4: Summary statistics
        ax4 = fig.add_subplot(gs[1, 1])
        ax4.axis('off')

        summary_text = f"""
        SUMMARY STATISTICS

        Total Volume Change:  {result.total_volume_change_km3:.4f} km³
        Sea Level Rise:       {result.sea_level_rise_mm:.4f} mm
        Ocean Surface Area:   {result.ocean_surface_area_km2:,.0f} km²
        Total Ocean Volume:   {result.total_ocean_volume_km3:,.0f} km³

        Depth Layers:         {len(result.depth_layers)}
        Depth Range:          {depths[0]:.0f} - {depths[-1]:.0f} m
        Mean Change/Layer:    {np.mean(changes):.6f} km³
        Max Positive Change:  {np.max(changes):.6f} km³
        Max Negative Change:  {np.min(changes):.6f} km³
        """

        ax4.text(
            0.1, 0.5, summary_text,
            fontsize=11,
            family='monospace',
            verticalalignment='center',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3)
        )

        fig.suptitle(
            'Ocean Thermal Expansion Analysis Dashboard',
            fontsize=16,
            fontweight='bold'
        )

        output_path = self.output_dir / 'summary_dashboard.png'
        plt.savefig(output_path, dpi=self.dpi, bbox_inches='tight')
        plt.close()

        logger.info(f"Summary dashboard saved to {output_path}")
        return output_path

    def generate_all_plots(self, result: AnalysisResult) -> dict[str, Path]:
        """Generate all available plots

        Args:
            result: Analysis result

        Returns:
            Dictionary mapping plot names to file paths
        """
        plots = {}

        logger.info("Generating visualizations...")

        plots['depth_profile'] = self.plot_depth_profile(result)
        plots['cumulative_change'] = self.plot_cumulative_change(result)
        plots['layer_contribution'] = self.plot_layer_contribution(result)
        plots['summary_dashboard'] = self.plot_summary_dashboard(result)

        logger.info(f"Generated {len(plots)} plots")

        return plots
