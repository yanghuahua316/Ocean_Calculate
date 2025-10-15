#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Configuration file for LSTM ocean data extrapolation system
Contains all hyperparameters, file paths, and training configurations
"""


class Config:
    """Configuration class for the extrapolation system"""

    # File paths
    FILE_PATHS = {
        'temp_2008': "your_path",
        'salt_2008': "your_path",
        'temp_2024': "your_path",
        'salt_2024': "your_path"
    }

    # Extrapolation parameters
    TARGET_DEPTH = 10000  # meters
    DEPTH_INTERVAL = 100  # meters
    TRAIN_DEPTH_MIN = 5000  # meters
    TRAIN_DEPTH_MAX = 6000  # meters

    # Model hyperparameters
    INPUT_SIZE = 2
    HIDDEN_SIZE = 64
    NUM_LAYERS = 2
    DROPOUT = 0.2
    SEQUENCE_LENGTH = 8

    # Training parameters
    BATCH_SIZE = 64
    NUM_EPOCHS = 100
    LEARNING_RATE = 0.001
    PATIENCE = 15
    TRAIN_SPLIT = 0.8

    # Optimization parameters
    BATCH_SIZE_PREDICT = 512  # Batch size for prediction
    MAX_MEMORY_PROFILES = 1000  # Maximum profiles in memory
    MAX_EXTRAPOLATION_STEPS = 200

    # Boundary parameters
    BOUNDARY_DEPTH = 6000  # meters
    BOUNDARY_TOLERANCE = 200  # meters

    # Deep layer constraints
    MAX_TOTAL_DEEP_CHANGE_TEMP = 0.05
    MAX_TOTAL_DEEP_CHANGE_SALT = 0.01

    # Output files
    OUTPUT_FILES = {
        'temp_2008': 'your_path',
        'temp_2024': 'your_path',
        'salt_2008': 'your_path',
        'salt_2024': 'your_path'
    }
