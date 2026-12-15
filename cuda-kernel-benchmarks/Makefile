# Build:  make            (defaults to sm_86, e.g. RTX 2050 / 30-series)
#         make ARCH=sm_89 (40-series)   make ARCH=sm_75 (20-series, GTX 16xx)
# Run:    make run        (runs every benchmark, saves output to results/)
NVCC  ?= nvcc
ARCH  ?= sm_86
FLAGS := -O3 -std=c++17 -arch=$(ARCH) -lineinfo -Iinclude
BINS  := reduction matmul softmax

all: $(addprefix bin/,$(BINS))

bin/%: src/%.cu include/common.cuh
	@mkdir -p bin
	$(NVCC) $(FLAGS) $< -o $@

run: all
	@mkdir -p results
	@for b in $(BINS); do ./bin/$$b | tee results/$$b.txt; echo; done

clean:
	rm -rf bin

.PHONY: all run clean
