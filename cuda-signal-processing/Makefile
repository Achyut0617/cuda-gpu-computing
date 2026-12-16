# Build:  make            (defaults to sm_86, e.g. RTX 2050 / 30-series)
#         make ARCH=sm_89 (40-series)   make ARCH=sm_75 (20-series, GTX 16xx)
# Run:    make run        (filters every CSV in data/input with window 5)
# Test:   make test       (host-side unit tests, no GPU or CUDA needed)
NVCC   ?= nvcc
ARCH   ?= sm_86
FLAGS  ?= -O3 -std=c++17 -arch=$(ARCH) -lineinfo
TARGET := signal_processor
SRC    := src/main.cu src/signal_processor.cu
HDR    := src/batch_window.h src/signal_processor.cuh src/signal_reference.h src/csv_io.h

all: $(TARGET)

$(TARGET): $(SRC) $(HDR)
	$(NVCC) $(FLAGS) $(SRC) -o $@

run: $(TARGET)
	./$(TARGET) data/input data/output 5

CXX    ?= g++

test: tests/test_host.cpp src/batch_window.h src/csv_io.h src/signal_reference.h
	$(CXX) -std=c++17 -O2 -Wall -Wextra -Werror tests/test_host.cpp -o tests/test_host
	./tests/test_host

clean:
	rm -f $(TARGET) tests/test_host

.PHONY: all run test clean
