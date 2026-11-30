# strata-vk-peer / vk-helper - the Vulkan expert-helper tier, measured as a separate
# engine. See README.md. Needs: Vulkan loader headers, glslc, g++ with OpenMP.
# `make bin` installs the engine where Strata keeps its engines (engine-cuda12/);
# `make install-config` drops the run config next to the other strata-*.json files.
CXX ?= g++
CXXFLAGS = -O2 -std=c++17 -Wall -fopenmp
LDFLAGS = -lvulkan -fopenmp
STRATA_ROOT = $(abspath ../..)

all: expert_spv.h vk-helper-demo cuda_probe

cuda_probe: cuda_probe.cpp
	$(CXX) -O2 -std=c++17 cuda_probe.cpp -o cuda_probe -I/usr/local/cuda/include -lcuda

expert_spv.h: expert.comp
	glslc -O -fshader-stage=comp expert.comp -o expert.spv
	xxd -i expert.spv > expert_spv.h

vk-helper-demo: demo.cpp helper.cpp helper.hpp expert_spv.h
	$(CXX) $(CXXFLAGS) demo.cpp helper.cpp -o vk-helper-demo $(LDFLAGS)

# The engine, named as Strata names them and living where they live.
strata-vk-peer: engine_main.cpp helper.cpp helper.hpp expert_spv.h
	$(CXX) $(CXXFLAGS) engine_main.cpp helper.cpp -o strata-vk-peer $(LDFLAGS)

bin: strata-vk-peer
	install -D -m 0755 strata-vk-peer $(STRATA_ROOT)/engine-cuda12/strata-vk-peer

install-config: bin
	install -D -m 0644 strata-vk-peer.json $(STRATA_ROOT)/strata-vk-peer.json

# Bring up both cards + the dma-buf import (the way strata-naive --check validates).
check: bin
	$(STRATA_ROOT)/engine-cuda12/strata-vk-peer --check

test: vk-helper-demo
	./vk-helper-demo 4 2048 1408 200

clean:
	rm -f vk-helper-demo strata-vk-peer cuda_probe expert_spv.h expert.spv

.PHONY: all bin install-config check test clean
