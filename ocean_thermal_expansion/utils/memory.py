"""Memory monitoring and management"""

import gc
import logging
import time
from typing import Optional

import psutil
import torch

logger = logging.getLogger(__name__)


class MemoryMonitor:
    """Memory monitor - Intelligent memory management"""

    def __init__(
        self,
        warning_threshold: float = 75.0,
        critical_threshold: float = 90.0
    ):
        """Initialize memory monitor

        Args:
            warning_threshold: Memory usage warning threshold (percentage)
            critical_threshold: Memory usage critical threshold (percentage)
        """
        self.warning_threshold = warning_threshold
        self.critical_threshold = critical_threshold
        self.last_cleanup_time = time.time()
        self.cleanup_count = 0

    def check_and_cleanup(
        self,
        force_cleanup_interval: float = 300.0
    ) -> bool:
        """Check memory usage and cleanup if needed

        Args:
            force_cleanup_interval: Force cleanup time interval (seconds)

        Returns:
            Whether cleanup was performed
        """
        memory = psutil.virtual_memory()
        percent = memory.percent

        # Get GPU memory info
        gpu_info = self.get_gpu_memory_info()

        # Determine if cleanup is needed
        needs_cleanup = False
        is_critical = False

        if percent >= self.critical_threshold:
            logger.warning(
                f"Memory usage critical: {percent:.1f}%, "
                "performing emergency cleanup"
            )
            needs_cleanup = True
            is_critical = True

        elif percent >= self.warning_threshold:
            logger.warning(
                f"Memory usage high: {percent:.1f}%, "
                "performing preventive cleanup"
            )
            needs_cleanup = True

        elif any(
            info['used_percent'] > self.warning_threshold
            for info in gpu_info
        ):
            logger.warning("GPU memory usage high, performing cleanup")
            needs_cleanup = True

        elif time.time() - self.last_cleanup_time >= force_cleanup_interval:
            elapsed = time.time() - self.last_cleanup_time
            logger.info(
                f"Periodic cleanup triggered ({elapsed:.1f}s since last cleanup)"
            )
            needs_cleanup = True

        if needs_cleanup:
            self.cleanup_memory(critical=is_critical)
            self.last_cleanup_time = time.time()
            self.cleanup_count += 1
            return True

        return False

    def get_system_memory_info(self) -> dict:
        """Get system memory information

        Returns:
            Memory information dictionary
        """
        memory = psutil.virtual_memory()
        return {
            'total_gb': memory.total / (1024**3),
            'used_gb': memory.used / (1024**3),
            'available_gb': memory.available / (1024**3),
            'percent': memory.percent
        }

    def get_gpu_memory_info(self) -> list[dict]:
        """Get memory information for all GPUs

        Returns:
            List of GPU memory information dictionaries
        """
        if not torch.cuda.is_available():
            return []

        gpu_info = []
        for i in range(torch.cuda.device_count()):
            try:
                props = torch.cuda.get_device_properties(i)
                total_mem = props.total_memory / (1024**3)
                reserved_mem = torch.cuda.memory_reserved(i) / (1024**3)
                allocated_mem = torch.cuda.memory_allocated(i) / (1024**3)
                free_mem = total_mem - reserved_mem
                used_percent = (reserved_mem / total_mem) * 100

                gpu_info.append({
                    'device': i,
                    'name': props.name,
                    'total_gb': total_mem,
                    'reserved_gb': reserved_mem,
                    'allocated_gb': allocated_mem,
                    'free_gb': free_mem,
                    'used_percent': used_percent
                })
            except Exception as e:
                logger.error(f"Failed to get GPU {i} memory info: {e}")

        return gpu_info

    def cleanup_memory(self, critical: bool = False):
        """Clean up memory

        Args:
            critical: Whether this is an emergency cleanup
        """
        # Clean all GPU caches
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                try:
                    torch.cuda.set_device(i)
                    torch.cuda.empty_cache()
                except Exception as e:
                    logger.error(f"Failed to clear GPU {i} cache: {e}")

        # Python garbage collection
        if critical:
            # Emergency cleanup: perform full garbage collection
            for generation in range(3):
                gc.collect(generation)
            time.sleep(0.5)  # Give system time to reclaim resources
        else:
            # Routine cleanup
            gc.collect()

        # Log cleanup status
        memory = psutil.virtual_memory()
        logger.info(
            f"Memory cleanup #{self.cleanup_count + 1} "
            f"({'emergency' if critical else 'routine'}): "
            f"used {memory.used / (1024**3):.1f}GB, "
            f"{memory.percent:.1f}%"
        )

    def log_memory_status(self):
        """Log current memory status"""
        sys_mem = self.get_system_memory_info()
        gpu_mem = self.get_gpu_memory_info()

        logger.info(
            f"System Memory: "
            f"{sys_mem['used_gb']:.1f}/{sys_mem['total_gb']:.1f}GB "
            f"({sys_mem['percent']:.1f}%)"
        )

        for gpu in gpu_mem:
            logger.info(
                f"GPU {gpu['device']} ({gpu['name']}): "
                f"{gpu['reserved_gb']:.1f}/{gpu['total_gb']:.1f}GB "
                f"({gpu['used_percent']:.1f}%)"
            )


def get_available_gpu_memory(device_id: int) -> float:
    """Get available memory for specified GPU (GB)

    Args:
        device_id: GPU device ID

    Returns:
        Available memory in GB
    """
    if not torch.cuda.is_available():
        return 0.0

    props = torch.cuda.get_device_properties(device_id)
    total_mem = props.total_memory
    reserved_mem = torch.cuda.memory_reserved(device_id)
    free_mem = (total_mem - reserved_mem) / (1024**3)

    return free_mem
