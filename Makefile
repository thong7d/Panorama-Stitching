# ============================================================================
# CSC14120 - Parallel Programming
# Project: Panorama Image Stitching
# Authors: Pham Minh Thong (23120364), Nguyen Le Tan Tien (23120369),
#          Dao Quoc Tuan (23120392)
# External sources: GNU Make and NVIDIA nvcc documentation; original build rules.
# Targets:
#   make cuda  - Build with NVCC for Tesla T4 (sm_75) on Google Colab
#   make cpu   - Build with G++/Clang++ for CPU-only testing
#   make test  - Build and execute unit tests for CPU pipeline
#   make clean - Clean build artifacts
# ============================================================================

NVCC ?= nvcc
CXX ?= g++

# NVCC compiler flags for Tesla T4 (Turing, Compute Capability 7.5)
NVCC_FLAGS = -O3 -arch=sm_75 -std=c++17 -Xcompiler -Wall,-Wextra,-Wno-missing-field-initializers

# CPU host compiler flags
CXX_FLAGS = -O3 -std=c++17 -Wall -Wextra -Wno-missing-field-initializers

CPU_SRCS = src/main.cu src/stb_impl.cpp src/v0_sequential.cpp
CUDA_LIB_SRCS = src/stb_impl.cpp src/v0_sequential.cpp src/cuda_pipeline.cu src/cuda_stage1_preprocess.cu src/cuda_stage2_fast_nms_topk.cu src/cuda_stage3_orb.cu src/cuda_stage4_matching.cu src/cuda_stage5_ransac.cu src/cuda_stage6_warp.cu
CUDA_SRCS = src/main.cu $(CUDA_LIB_SRCS)
TARGET = stitch
TEST_TARGET = test_cpu
CUDA_TEST_TARGET = test_cuda

HAS_NVCC := $(shell which $(NVCC) 2>/dev/null)

all:
ifdef HAS_NVCC
	@$(MAKE) cuda
else
	@$(MAKE) cpu
endif

# Build CUDA binary for Google Colab Tesla T4
cuda: $(CUDA_SRCS)
	$(NVCC) $(NVCC_FLAGS) $(CUDA_SRCS) -o $(TARGET)
	@echo "[OK] Build complete with NVCC (CUDA): ./$(TARGET)"

# Build CPU-only binary for Host testing
cpu: $(CPU_SRCS)
	$(CXX) $(CXX_FLAGS) -x c++ $(CPU_SRCS) -o $(TARGET)
	@echo "[OK] Build complete with C++ (CPU Host-only): ./$(TARGET)"

# Build and execute CPU unit tests (if test sources are available)
test:
	@if [ -f tests/test_cpu.cpp ]; then \
		$(CXX) $(CXX_FLAGS) -x c++ -Isrc tests/test_cpu.cpp src/stb_impl.cpp src/v0_sequential.cpp -o $(TEST_TARGET) && ./$(TEST_TARGET); \
	else \
		echo "[INFO] tests/test_cpu.cpp không nằm trong gói nộp bài (chỉ dùng cho kiểm thử nội bộ)."; \
	fi

# Build and execute CUDA unit tests for Phase C (Tesla T4 / NVCC)
test_cuda: $(CUDA_LIB_SRCS) tests/test_cuda.cu
	$(NVCC) $(NVCC_FLAGS) -Isrc $(CUDA_LIB_SRCS) tests/test_cuda.cu -o $(CUDA_TEST_TARGET)
	@echo "[OK] Build complete for CUDA unit test: ./$(CUDA_TEST_TARGET)"

clean:
ifeq ($(OS),Windows_NT)
	-@del /f /q $(TARGET).exe $(TARGET) $(TEST_TARGET).exe $(TEST_TARGET) $(CUDA_TEST_TARGET).exe $(CUDA_TEST_TARGET) *.o *.obj 2>nul || exit 0
else
	rm -f $(TARGET) $(TEST_TARGET) $(CUDA_TEST_TARGET) *.o *.obj
endif
	@echo "[OK] Cleaned build artifacts."
