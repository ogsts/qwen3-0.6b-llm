CC      ?= gcc
CFLAGS  ?= -O3 -march=native -ffp-contract=off -fopenmp
LDLIBS  := -lm
CUDA    ?= /usr/local/cuda

qwen3_engine: engine.c
	$(CC) $(CFLAGS) -o $@ $< $(LDLIBS)

# NVIDIA GPU build: the whole forward pass runs on the GPU (needs nvcc); the vision tower stays on the CPU
qwen3_engine_cuda: engine.c gpu.cu
	$(CUDA)/bin/nvcc -O3 -arch=native -c -o gpu.o gpu.cu
	$(CC) $(CFLAGS) -DUSE_CUDA -c -o engine_cuda.o engine.c
	$(CC) $(CFLAGS) -o $@ engine_cuda.o gpu.o -L$(CUDA)/lib64 -lcudart -lstdc++ $(LDLIBS)

clean:
	rm -f qwen3_engine qwen3_engine_cuda *.o

.PHONY: clean
