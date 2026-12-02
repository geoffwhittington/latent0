ARCH ?= sm_75
NVCC ?= nvcc
NVCCFLAGS = -O3 -std=c++17 -arch=$(ARCH)

all: latent0_cuda_bench

latent0_cuda_bench: latent0_cuda_bench.cu
	$(NVCC) $(NVCCFLAGS) $< -o $@

run: latent0_cuda_bench
	./latent0_cuda_bench

clean:
	rm -f latent0_cuda_bench nvidia_bench_result.json
