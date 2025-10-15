#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
GPU configuration utilities
"""

import torch


def configure_gpu():
    """
    Configure PyTorch GPU usage

    Returns:
        device: torch.device object
        multi_gpu: Boolean indicating if multiple GPUs are available
    """
    print("=== PyTorch GPU Configuration ===")

    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        print(f"Detected {num_gpus} GPU device(s)")

        for i in range(num_gpus):
            gpu_name = torch.cuda.get_device_name(i)
            print(f"GPU {i}: {gpu_name}")

        device = torch.device("cuda:0")
        print(f"Using device: {device}")
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

        return device, num_gpus > 1
    else:
        print("No GPU detected, using CPU")
        return torch.device("cpu"), False
