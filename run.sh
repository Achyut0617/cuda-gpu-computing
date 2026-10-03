#!/bin/bash

set -e

echo "Building CUDA Signal Processing Project..."
nvcc -std=c++17 src/main.cu src/signal_processor.cu -o signal_processor

echo "Running GPU signal processing..."
./signal_processor data/input data/output 5