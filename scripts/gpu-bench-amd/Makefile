HIPCC ?= hipcc
HIPFLAGS = -O3 -std=c++17
ifneq ($(OFFLOAD_ARCH),)
HIPFLAGS += --offload-arch=$(OFFLOAD_ARCH)
endif

all: latent0_rocm_bench

latent0_rocm_bench: latent0_rocm_bench.hip
	$(HIPCC) $(HIPFLAGS) $< -o $@

run: latent0_rocm_bench
	./latent0_rocm_bench

clean:
	rm -f latent0_rocm_bench amd_rocm_bench_result.json
