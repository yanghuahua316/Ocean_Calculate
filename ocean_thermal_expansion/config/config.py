"""Configuration data models"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class DataPaths:
    """Data file paths configuration"""
    gebco_file: Path
    temp_2008_file: Path
    temp_2024_file: Path
    salt_2008_file: Path
    salt_2024_file: Path

    def validate(self) -> bool:
        """Validate that all data files exist

        Returns:
            Whether all files exist
        """
        files = [
            self.gebco_file,
            self.temp_2008_file,
            self.temp_2024_file,
            self.salt_2008_file,
            self.salt_2024_file
        ]

        missing = [f for f in files if not f.exists()]

        if missing:
            raise FileNotFoundError(
                f"Missing data files: {[str(f) for f in missing]}"
            )

        return True


@dataclass
class ComputeConfig:
    """Computation configuration"""
    device_ids: Optional[list[int]] = None
    use_mixed_precision: bool = True
    batch_size: int = 5
    max_workers: int = 2
    earth_radius: float = 6371000.0


@dataclass
class OutputConfig:
    """Output configuration"""
    output_dir: Path = Path('output')
    save_intermediate: bool = False
    generate_plots: bool = True
    csv_output: bool = True


@dataclass
class Config:
    """Main configuration class"""
    data_paths: DataPaths
    compute: ComputeConfig = field(default_factory=ComputeConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    log_level: str = 'INFO'
    log_file: Optional[Path] = None

    def validate(self) -> bool:
        """Validate configuration

        Returns:
            Whether configuration is valid
        """
        # Validate data paths
        self.data_paths.validate()

        # Validate compute config
        if self.compute.batch_size <= 0:
            raise ValueError("batch_size must be positive")

        if self.compute.max_workers <= 0:
            raise ValueError("max_workers must be positive")

        # Create output directory
        self.output.output_dir.mkdir(parents=True, exist_ok=True)

        return True
