"""GPU resource management and scheduling"""

import logging
from typing import Optional

import torch

logger = logging.getLogger(__name__)


class GPUManager:
    """GPU Manager - Responsible for GPU resource allocation and management"""

    def __init__(self, device_ids: Optional[list[int]] = None):
        """Initialize GPU manager

        Args:
            device_ids: List of GPU device IDs to use, None means use all available GPUs
        """
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")

        self.total_devices = torch.cuda.device_count()

        if device_ids is None:
            self.device_ids = list(range(self.total_devices))
        else:
            self.device_ids = device_ids
            # Validate device IDs
            for device_id in self.device_ids:
                if device_id >= self.total_devices:
                    raise ValueError(
                        f"GPU {device_id} does not exist. "
                        f"Available GPUs: {self.total_devices}"
                    )

        self.initialize_devices()

    def initialize_devices(self):
        """Initialize all GPU devices"""
        logger.info(f"Initializing {len(self.device_ids)} GPU(s)")

        for device_id in self.device_ids:
            torch.cuda.set_device(device_id)
            torch.cuda.empty_cache()

            props = torch.cuda.get_device_properties(device_id)
            memory_gb = props.total_memory / (1024**3)

            logger.info(
                f"GPU {device_id}: {props.name}, "
                f"{memory_gb:.1f}GB VRAM"
            )

        # Enable cuDNN benchmark
        torch.backends.cudnn.benchmark = True
        logger.info("cuDNN benchmark enabled")

    def select_device(self, task_id: int) -> int:
        """Select GPU device for task (round-robin scheduling)

        Args:
            task_id: Task ID

        Returns:
            Selected GPU device ID
        """
        return self.device_ids[task_id % len(self.device_ids)]

    def get_device_info(self, device_id: int) -> dict:
        """Get detailed information for specified GPU

        Args:
            device_id: GPU device ID

        Returns:
            GPU information dictionary
        """
        if device_id not in self.device_ids:
            raise ValueError(f"GPU {device_id} is not managed by this manager")

        props = torch.cuda.get_device_properties(device_id)
        total_mem = props.total_memory / (1024**3)
        reserved_mem = torch.cuda.memory_reserved(device_id) / (1024**3)
        allocated_mem = torch.cuda.memory_allocated(device_id) / (1024**3)
        free_mem = total_mem - reserved_mem

        return {
            'device_id': device_id,
            'name': props.name,
            'compute_capability': f"{props.major}.{props.minor}",
            'total_memory_gb': total_mem,
            'reserved_memory_gb': reserved_mem,
            'allocated_memory_gb': allocated_mem,
            'free_memory_gb': free_mem,
            'memory_usage_percent': (reserved_mem / total_mem) * 100
        }

    def get_all_devices_info(self) -> list[dict]:
        """Get information for all managed GPUs

        Returns:
            List of GPU information dictionaries
        """
        return [self.get_device_info(dev_id) for dev_id in self.device_ids]

    def cleanup_device(self, device_id: int):
        """Clean up specified GPU cache

        Args:
            device_id: GPU device ID
        """
        try:
            torch.cuda.set_device(device_id)
            torch.cuda.empty_cache()
            logger.debug(f"Cleaned up GPU {device_id} cache")
        except Exception as e:
            logger.error(f"Failed to cleanup GPU {device_id}: {e}")

    def cleanup_all(self):
        """Clean up all GPU caches"""
        for device_id in self.device_ids:
            self.cleanup_device(device_id)

    @property
    def device_count(self) -> int:
        """Number of managed GPUs"""
        return len(self.device_ids)

    def __repr__(self) -> str:
        return (
            f"GPUManager(devices={self.device_ids}, "
            f"total={self.device_count})"
        )
