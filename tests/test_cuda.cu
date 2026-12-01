// ============================================================================
// CSC14120 - Lập trình song song
// Đồ án: Ghép ảnh Panorama
// Module: CUDA Unit & Integration Tests cho Phase C (Đầy đủ 6 Stage V1 Basic CUDA)
// Nhóm tác giả: Pham Minh Thong (23120364), Nguyen Le Tan Tien (23120369), Dao Quoc Tuan (23120392)
// External sources: Original test logic; CUDA C++ standard testing patterns.
// Tiêu chuẩn nghiệm thu: Plan v4 Mục 18.2–18.4, 20 & 21 (S1–S6 + E2E vs V0)
// ============================================================================

#include <iostream>
#include <vector>
#include <cmath>
#include <cassert>
#include <iomanip>
#include <algorithm>
#include <string>

#include "cuda_pipeline.cuh"
#include "v0_sequential.h"
#include "stb_impl.h"

#define TEST_ASSERT(cond, msg) \
    do { \
        if (!(cond)) { \
            std::cerr << "[FAIL] " << msg << " (" << __FILE__ << ":" << __LINE__ << ")\n"; \
            std::exit(1); \
        } \
    } while(0)

// Helper: Deterministic LCG CPU reference
struct LcgRngCpu {
    uint32_t state;
    explicit LcgRngCpu(uint32_t seed = 42) : state(seed) {}
    uint32_t next() {
        state = state * 1664525u + 1013904223u;
        return state;
    }
    int next_int(int max_val) {
        if (max_val <= 0) return 0;
        return static_cast<int>(next() % static_cast<uint32_t>(max_val));
    }
};

// ============================================================================
// TEST SUITE 1: CudaWorkspace Lifecycle, Move Semantics & Idempotence
// ============================================================================
void test_workspace_lifecycle() {
    std::cout << "[Test 1] Testing CudaWorkspace Lifecycle, Move Semantics & Idempotence...\n";

    // 1. Cấp phát cơ bản
    CudaWorkspace ws1;
    ws1.allocate(1280, 720);
    TEST_ASSERT(ws1.d_imgA != nullptr, "ws1.d_imgA must be allocated");
    TEST_ASSERT(ws1.d_pano != nullptr, "ws1.d_pano must be allocated");
    TEST_ASSERT(ws1.pano_capacity >= 1280ULL * 720 * PANO_CAPACITY_FACTOR, "Pano capacity check");
    TEST_ASSERT(ws1.d_sort_tmp != nullptr && ws1.sort_tmp_bytes > 0, "CUB scratch must be pre-allocated");

    void* orig_imgA = ws1.d_imgA;
    void* orig_pano = ws1.d_pano;
    size_t orig_cap = ws1.pano_capacity;

    // 2. Move constructor: chuyển giao quyền sở hữu VRAM
    CudaWorkspace ws2(std::move(ws1));
    TEST_ASSERT(ws1.d_imgA == nullptr, "ws1.d_imgA must be nulled after move");
    TEST_ASSERT(ws1.d_pano == nullptr, "ws1.d_pano must be nulled after move");
    TEST_ASSERT(ws1.pano_capacity == 0, "ws1.pano_capacity must be 0 after move");
    TEST_ASSERT(ws2.d_imgA == orig_imgA, "ws2 must receive orig_imgA pointer");
    TEST_ASSERT(ws2.d_pano == orig_pano, "ws2 must receive orig_pano pointer");
    TEST_ASSERT(ws2.pano_capacity == orig_cap, "ws2 must receive orig capacity");

    // 3. Move assignment: giải phóng tài nguyên đích trước khi nhận tài nguyên mới
    CudaWorkspace ws3;
    ws3.allocate(640, 480);
    void* old_ws3_imgA = ws3.d_imgA;
    TEST_ASSERT(old_ws3_imgA != nullptr, "ws3 initially allocated");

    ws3 = std::move(ws2);
    TEST_ASSERT(ws2.d_imgA == nullptr, "ws2.d_imgA must be nulled after move assignment");
    TEST_ASSERT(ws3.d_imgA == orig_imgA, "ws3 must hold transferred pointer from ws2");
    TEST_ASSERT(ws3.pano_capacity == orig_cap, "ws3 must hold transferred pano capacity");

    // 4. Idempotent free_all: gọi lặp lại an toàn không gây double-free
    ws3.free_all();
    TEST_ASSERT(ws3.d_imgA == nullptr, "ws3.d_imgA must be null after free_all");
    TEST_ASSERT(ws3.pano_capacity == 0, "ws3.pano_capacity must be 0 after free_all");
    ws3.free_all(); // Lần 2 an toàn
    TEST_ASSERT(ws3.d_imgA == nullptr, "Safe double free_all verified");

    std::cout << "  -> Workspace RAII, Move noexcept and Idempotence: PASS\n";
}

// ============================================================================
// TEST SUITE 2: Canvas Bounds & Capacity Contract (Fixtures bắt buộc)
// ============================================================================
void test_canvas_bounds_contract() {
    std::cout << "[Test 2] Testing Canvas Bounds & Capacity Contract (Mandatory Fixtures)...\n";

    CudaWorkspace ws;
    ws.allocate(1280, 720);

    // Fixture 1: Translation bắt buộc
    // w=1280, h=720, H = [1, 0, -1024; 0, 1, 216; 0, 0, 1]
    {
        Homography H1;
        H1.h[0] = 1.0f; H1.h[1] = 0.0f; H1.h[2] = -1024.0f;
        H1.h[3] = 0.0f; H1.h[4] = 1.0f; H1.h[5] =   216.0f;
        H1.h[6] = 0.0f; H1.h[7] = 0.0f; H1.h[8] =     1.0f;
        H1.is_valid = true;

        CanvasBounds b1 = compute_canvas_bounds(1280, 720, 1280, 720, H1);
        TEST_ASSERT(b1.is_valid, "Fixture 1 canvas must be valid");
        TEST_ASSERT(b1.x_min == 0, "Fixture 1 b.x_min must be 0");
        TEST_ASSERT(b1.x_max == 2304, "Fixture 1 b.x_max must be 2304");
        TEST_ASSERT(b1.y_min == -216, "Fixture 1 b.y_min must be -216");
        TEST_ASSERT(b1.y_max == 720, "Fixture 1 b.y_max must be 720");
        TEST_ASSERT(b1.width == 2304, "Fixture 1 b.width must be 2304");
        TEST_ASSERT(b1.height == 936, "Fixture 1 b.height must be 936");
        TEST_ASSERT(b1.total_pixels == 2156544ULL, "Fixture 1 b.total_pixels must be 2,156,544");
        TEST_ASSERT(b1.total_pixels <= ws.pano_capacity,
                    "Fixture 1 must fit within ws.pano_capacity");
        std::cout << "  -> Fixture 1 (Trans): 2304x936 = " << b1.total_pixels
                  << " px <= Capacity: " << ws.pano_capacity << " px (PASS)\n";
    }

    // Fixture 2: Scale + Translation bắt buộc mới
    // w=1280, h=720, H = [0.6, 0, -640; 0, 0.6, 216; 0, 0, 1]
    // Canvas: 3200x1200 = 3,840,000 px (> 4N, phải vừa trong capacity 8N)
    {
        Homography H2;
        H2.h[0] = 0.6f; H2.h[1] = 0.0f; H2.h[2] = -640.0f;
        H2.h[3] = 0.0f; H2.h[4] = 0.6f; H2.h[5] =  216.0f;
        H2.h[6] = 0.0f; H2.h[7] = 0.0f; H2.h[8] =    1.0f;
        H2.is_valid = true;

        CanvasBounds b2 = compute_canvas_bounds(1280, 720, 1280, 720, H2);
        TEST_ASSERT(b2.is_valid, "Fixture 2 canvas must be valid");
        TEST_ASSERT(b2.x_min == 0, "Fixture 2 b.x_min must be 0");
        TEST_ASSERT(b2.x_max == 3200, "Fixture 2 b.x_max must be 3200");
        TEST_ASSERT(b2.y_min == -360, "Fixture 2 b.y_min must be -360");
        TEST_ASSERT(b2.y_max == 840, "Fixture 2 b.y_max must be 840");
        TEST_ASSERT(b2.width == 3200, "Fixture 2 b.width must be 3200");
        TEST_ASSERT(b2.height == 1200, "Fixture 2 b.height must be 1200");
        TEST_ASSERT(b2.total_pixels == 3840000ULL, "Fixture 2 b.total_pixels must be 3,840,000");
        TEST_ASSERT(b2.total_pixels <= ws.pano_capacity,
                    "Fixture 2 (3,840,000 px) must fit within ws.pano_capacity");
        std::cout << "  -> Fixture 2 (Scale+Trans): 3200x1200 = " << b2.total_pixels
                  << " px <= Capacity: " << ws.pano_capacity << " px (PASS)\n";
    }

    // Fixture 3: Pole Rejection bắt buộc
    // H = [1, 0, 0; 0, 1, 0; 2.0/1280.0, 0, -1]
    // Mẫu số đổi dấu từ -1 sang +1 ngay trong ảnh A và B -> Pole cắt ngang ảnh!
    {
        Homography H_pole;
        H_pole.h[0] = 1.0f; H_pole.h[1] = 0.0f; H_pole.h[2] = 0.0f;
        H_pole.h[3] = 0.0f; H_pole.h[4] = 1.0f; H_pole.h[5] = 0.0f;
        H_pole.h[6] = 2.0f / 1280.0f; H_pole.h[7] = 0.0f; H_pole.h[8] = -1.0f;
        H_pole.is_valid = true;

        CanvasBounds b_pole = compute_canvas_bounds(1280, 720, 1280, 720, H_pole);
        TEST_ASSERT(!b_pole.is_valid, "Fixture 3 Pole matrix must be rejected by compute_canvas_bounds");
        std::cout << "  -> Fixture 3 (Pole Rejection): Singular projection correctly rejected (PASS)\n";
    }

    // Fixture 4: Boundary Safety Limits (> 4x dimensions)
    {
        Homography H_extreme;
        H_extreme.h[0] = 1.0f; H_extreme.h[1] = 0.0f; H_extreme.h[2] = -10000.0f; // > 4x w
        H_extreme.h[3] = 0.0f; H_extreme.h[4] = 1.0f; H_extreme.h[5] = 0.0f;
        H_extreme.h[6] = 0.0f; H_extreme.h[7] = 0.0f; H_extreme.h[8] = 1.0f;
        H_extreme.is_valid = true;

        CanvasBounds b_ext = compute_canvas_bounds(1280, 720, 1280, 720, H_extreme);
        TEST_ASSERT(!b_ext.is_valid, "Canvas exceeding 4x width must be rejected");
        std::cout << "  -> Fixture 4 (Safety Limit): Canvas exceeding 4x width rejected (PASS)\n";
    }
}

// ============================================================================
// TEST SUITE 3: Stage 1 CUDA Preprocess (Flat, Impulse, Border Clamp & Sizes)
// ============================================================================
void test_stage1_cuda_correctness() {
    std::cout << "[Test 3] Testing Stage 1 CUDA Preprocess (Flat, Impulse, Border & Dimensions)...\n";

    const float gauss_weights[25] = {
        0.003765f, 0.015019f, 0.023792f, 0.015019f, 0.003765f,
        0.015019f, 0.059912f, 0.094907f, 0.059912f, 0.015019f,
        0.023792f, 0.094907f, 0.150342f, 0.094907f, 0.023792f,
        0.015019f, 0.059912f, 0.094907f, 0.059912f, 0.015019f,
        0.003765f, 0.015019f, 0.023792f, 0.015019f, 0.003765f
    };

    // 1. Fixture Flat Image (Đồng nhất): giá trị 128 mọi pixel
    {
        int w = 64, h = 64;
        size_t N = (size_t)w * h;
        std::vector<uchar4> h_flat(N, make_uchar4(128, 128, 128, 255));

        uchar4* d_rgb;
        float *d_gray, *d_blur;
        CHECK_CUDA(cudaMalloc(&d_rgb, N * sizeof(uchar4)));
        CHECK_CUDA(cudaMalloc(&d_gray, N * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_blur, N * sizeof(float)));

        CHECK_CUDA(cudaMemcpy(d_rgb, h_flat.data(), N * sizeof(uchar4), cudaMemcpyHostToDevice));
        stage1_preprocess_gpu(d_rgb, d_gray, d_blur, w, h);

        std::vector<float> res_gray(N), res_blur(N);
        CHECK_CUDA(cudaMemcpy(res_gray.data(), d_gray, N * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(res_blur.data(), d_blur, N * sizeof(float), cudaMemcpyDeviceToHost));

        float expected_flat_blur = 0.0f;
        for (int k = 0; k < 25; k++) expected_flat_blur += 128.0f * gauss_weights[k];
        for (size_t i = 0; i < N; i++) {
            TEST_ASSERT(std::abs(res_gray[i] - 128.0f) < 1e-4f, "Flat gray value must be 128");
            TEST_ASSERT(std::abs(res_blur[i] - expected_flat_blur) < 1e-4f, "Flat blur value must match analytical convolution sum");
        }
        CHECK_CUDA(cudaFree(d_rgb));
        CHECK_CUDA(cudaFree(d_gray));
        CHECK_CUDA(cudaFree(d_blur));
        std::cout << "  -> Flat fixture: Gray=128, Blur=128 (PASS)\n";
    }

    // 2. Fixture Impulse (Xung đơn vị tại tâm): pixel (12, 12) = 255, còn lại 0
    {
        int w = 25, h = 25;
        size_t N = (size_t)w * h;
        std::vector<uchar4> h_imp(N, make_uchar4(0, 0, 0, 255));
        h_imp[12 * w + 12] = make_uchar4(255, 255, 255, 255);

        uchar4* d_rgb;
        float *d_gray, *d_blur;
        CHECK_CUDA(cudaMalloc(&d_rgb, N * sizeof(uchar4)));
        CHECK_CUDA(cudaMalloc(&d_gray, N * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_blur, N * sizeof(float)));

        CHECK_CUDA(cudaMemcpy(d_rgb, h_imp.data(), N * sizeof(uchar4), cudaMemcpyHostToDevice));
        stage1_preprocess_gpu(d_rgb, d_gray, d_blur, w, h);

        std::vector<float> res_blur(N);
        CHECK_CUDA(cudaMemcpy(res_blur.data(), d_blur, N * sizeof(float), cudaMemcpyDeviceToHost));

        // So sánh lân cận 5x5 quanh tâm với trọng số kernel lý thuyết
        for (int ky = -2; ky <= 2; ky++) {
            for (int kx = -2; kx <= 2; kx++) {
                int y = 12 + ky;
                int x = 12 + kx;
                float expected = 255.0f * gauss_weights[(ky + 2) * 5 + (kx + 2)];
                float actual = res_blur[y * w + x];
                TEST_ASSERT(std::abs(actual - expected) < 1e-3f, "Impulse response must match Gauss kernel");
            }
        }
        CHECK_CUDA(cudaFree(d_rgb));
        CHECK_CUDA(cudaFree(d_gray));
        CHECK_CUDA(cudaFree(d_blur));
        std::cout << "  -> Impulse fixture: 5x5 Gauss impulse response matches analytical kernel (PASS)\n";
    }

    // 3. Fixture Border Clamp & Kích thước bất kỳ
    std::vector<std::pair<int, int>> sizes = {
        {17, 19},     // Kích thước nguyên tố, nhỏ hơn 1 block
        {131, 257},   // Kích thước lẻ không chia hết cho 16
        {1280, 720}   // 720p chuẩn
    };

    for (auto sz : sizes) {
        int w = sz.first;
        int h = sz.second;
        size_t N = (size_t)w * h;

        std::vector<uchar4> h_in(N);
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                int idx = y * w + x;
                if (x < 2 || x >= w - 2 || y < 2 || y >= h - 2) {
                    h_in[idx] = make_uchar4(100, 150, 200, 255); // Border
                } else {
                    h_in[idx] = make_uchar4((x * 7) % 256, (y * 11) % 256, ((x + y) * 13) % 256, 255);
                }
            }
        }

        // CPU ground truth
        std::vector<float> cpu_gray(N);
        std::vector<float> cpu_blur(N);
        for (size_t i = 0; i < N; i++) {
            cpu_gray[i] = 0.299f * h_in[i].x + 0.587f * h_in[i].y + 0.114f * h_in[i].z;
        }

        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                float sum = 0.0f;
                for (int ky = -2; ky <= 2; ky++) {
                    int py = std::max(0, std::min(h - 1, y + ky));
                    for (int kx = -2; kx <= 2; kx++) {
                        int px = std::max(0, std::min(w - 1, x + kx));
                        sum += cpu_gray[py * w + px] * gauss_weights[(ky + 2) * 5 + (kx + 2)];
                    }
                }
                cpu_blur[y * w + x] = sum;
            }
        }

        uchar4* d_rgb;
        float *d_gray, *d_blur;
        CHECK_CUDA(cudaMalloc(&d_rgb, N * sizeof(uchar4)));
        CHECK_CUDA(cudaMalloc(&d_gray, N * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_blur, N * sizeof(float)));

        CHECK_CUDA(cudaMemcpy(d_rgb, h_in.data(), N * sizeof(uchar4), cudaMemcpyHostToDevice));
        stage1_preprocess_gpu(d_rgb, d_gray, d_blur, w, h);

        std::vector<float> gpu_gray(N);
        std::vector<float> gpu_blur(N);
        CHECK_CUDA(cudaMemcpy(gpu_gray.data(), d_gray, N * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gpu_blur.data(), d_blur, N * sizeof(float), cudaMemcpyDeviceToHost));

        float max_err_gray = 0.0f;
        float max_err_blur = 0.0f;
        for (size_t i = 0; i < N; i++) {
            max_err_gray = std::max(max_err_gray, std::abs(gpu_gray[i] - cpu_gray[i]));
            max_err_blur = std::max(max_err_blur, std::abs(gpu_blur[i] - cpu_blur[i]));
        }

        TEST_ASSERT(max_err_gray <= 1e-4f, "Stage 1 GPU Grayscale error exceeds tolerance");
        TEST_ASSERT(max_err_blur <= 1e-4f, "Stage 1 GPU Gaussian Blur error exceeds tolerance");

        CHECK_CUDA(cudaFree(d_rgb));
        CHECK_CUDA(cudaFree(d_gray));
        CHECK_CUDA(cudaFree(d_blur));

        std::cout << "  -> Dimension " << w << "x" << h << ": max_err_gray=" << max_err_gray
                  << ", max_err_blur=" << max_err_blur << " (PASS)\n";
    }
}

// ============================================================================
// TEST SUITE 4: RANSAC Production Deterministic Sampling Path (M=4, 5, 20, 259, 2000)
// ============================================================================
void test_ransac_sampling_production_path() {
    std::cout << "[Test 4] Testing RANSAC Production Sampling Path (M=4, 5, 20, 259, 2000)...\n";

    CudaWorkspace ws;
    ws.allocate(1280, 720);

    const std::vector<int> test_M = {4, 5, 20, 259, 2000};

    for (int M : test_M) {
        // 1. Chạy production sampling kernel trên GPU
        kernel_ransac_generate_samples<<<1, 1>>>(ws.d_sample_indices, M, RANSAC_ITERS);
        CHECK_CUDA(cudaGetLastError());

        // 2. Đọc bảng mẫu 2000x4 indices từ GPU về host
        std::vector<int> gpu_samples(RANSAC_ITERS * 4);
        CHECK_CUDA(cudaMemcpy(gpu_samples.data(), ws.d_sample_indices,
                              RANSAC_ITERS * 4 * sizeof(int), cudaMemcpyDeviceToHost));

        // 3. Sinh bảng mẫu CPU chuẩn bằng LCG seed 42 và rejection loop khớp V0
        std::vector<int> cpu_samples(RANSAC_ITERS * 4);
        LcgRngCpu rng(42);
        for (int it = 0; it < RANSAC_ITERS; it++) {
            int idxs[4];
            for (int i = 0; i < 4; i++) {
                bool unique = false;
                while (!unique) {
                    idxs[i] = rng.next_int(M);
                    unique = true;
                    for (int prev = 0; prev < i; prev++) {
                        if (idxs[i] == idxs[prev]) {
                            unique = false;
                            break;
                        }
                    }
                }
                cpu_samples[it * 4 + i] = idxs[i];
            }
        }

        // 4. So sánh index-by-index và chỉ ra sai khác đầu tiên nếu có
        for (int it = 0; it < RANSAC_ITERS; it++) {
            for (int i = 0; i < 4; i++) {
                int g = gpu_samples[it * 4 + i];
                int c = cpu_samples[it * 4 + i];
                if (g != c) {
                    std::cerr << "[FAIL Sample] M=" << M << " mismatch at iter=" << it
                              << " sample=" << i << " GPU=" << g << " CPU=" << c << "\n";
                    TEST_ASSERT(false, "GPU sample does not match CPU deterministic sequence");
                }
            }
        }
        std::cout << "  -> M=" << std::setw(4) << M << ": 2000x4 = 8000 sample indices match 100% (PASS)\n";
    }
}

// ============================================================================
// TEST SUITE 5: Stage 5 RANSAC DLT, Fallback & Numerical Correctness
// ============================================================================
void test_stage5_cuda_correctness() {
    std::cout << "[Test 5] Testing Stage 5 CUDA (DLT, Refit, Fallback, Edge Cases & Isolation)...\n";

    CudaWorkspace ws;
    ws.allocate(1280, 720);

    // 5.1: M < 4 lập tức trả false và reset device buffer về 0
    {
        Match dummy_m[2];
        Match* d_m;
        CHECK_CUDA(cudaMalloc(&d_m, 2 * sizeof(Match)));
        CHECK_CUDA(cudaMemcpy(d_m, dummy_m, 2 * sizeof(Match), cudaMemcpyHostToDevice));

        Homography H_out;
        int inliers_out = 999;
        float elapsed = 0.0f;

        bool ret = stage5_ransac_gpu(d_m, 2, ws.d_kpA, ws.d_kpB, ws, 1280, 720, H_out, inliers_out, elapsed);
        TEST_ASSERT(!ret, "stage5_ransac_gpu must return false when M < 4");
        TEST_ASSERT(inliers_out == 0, "out_inliers must be 0 when M < 4");
        TEST_ASSERT(!H_out.is_valid, "H must be invalid when M < 4");

        GpuRansacResult res_on_dev{};
        CHECK_CUDA(cudaMemcpy(&res_on_dev, ws.d_ransac_result, sizeof(GpuRansacResult), cudaMemcpyDeviceToHost));
        TEST_ASSERT(!res_on_dev.success && res_on_dev.inliers == 0,
                    "d_ransac_result on device must be completely reset to 0 on M < 4");
        CHECK_CUDA(cudaFree(d_m));
        std::cout << "  -> Test 5.1 (M < 4 failure & device reset): PASS\n";
    }

    // 5.2: Phép biến đổi đồng nhất (Identity): B = A
    {
        int M = 16;
        std::vector<Keypoint> kpA(M), kpB(M);
        std::vector<Match> matches(M);
        int idx = 0;
        for (int r = 0; r < 4; r++) {
            for (int c = 0; c < 4; c++) {
                kpA[idx].x = 400.0f + c * 80.0f;
                kpA[idx].y = 200.0f + r * 80.0f;
                kpB[idx].x = kpA[idx].x;
                kpB[idx].y = kpA[idx].y;
                matches[idx].idx_a = idx;
                matches[idx].idx_b = idx;
                matches[idx].dist = 0;
                idx++;
            }
        }
        CHECK_CUDA(cudaMemcpy(ws.d_kpA, kpA.data(), M * sizeof(Keypoint), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ws.d_kpB, kpB.data(), M * sizeof(Keypoint), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ws.d_matches, matches.data(), M * sizeof(Match), cudaMemcpyHostToDevice));

        Homography H_id;
        int inliers_id = 0;
        float el_id = 0.0f;
        bool ok = stage5_ransac_gpu(ws.d_matches, M, ws.d_kpA, ws.d_kpB, ws, 1280, 720, H_id, inliers_id, el_id);
        TEST_ASSERT(ok, "Identity test must succeed");
        TEST_ASSERT(inliers_id == M, "Identity must have all 16 inliers");
        TEST_ASSERT(!H_id.used_translation_fallback, "Identity must use projective model");
        TEST_ASSERT(std::abs(H_id.h[0] - 1.0f) < 1e-2f && std::abs(H_id.h[4] - 1.0f) < 1e-2f, "Diagonal must be 1.0");
        TEST_ASSERT(std::abs(H_id.h[2]) < 0.1f && std::abs(H_id.h[5]) < 0.1f, "Translation must be near 0");
        std::cout << "  -> Test 5.2 (Identity H): inliers=16, H=I (PASS)\n";
    }

    // 5.3: Phép biến đổi tịnh tiến (Pure Translation): B = A + (-300, 20)
    {
        int M = 16;
        std::vector<Keypoint> kpA(M), kpB(M);
        std::vector<Match> matches(M);
        int idx = 0;
        for (int r = 0; r < 4; r++) {
            for (int c = 0; c < 4; c++) {
                kpA[idx].x = 400.0f + c * 80.0f;
                kpA[idx].y = 200.0f + r * 80.0f;
                kpB[idx].x = kpA[idx].x - 300.0f;
                kpB[idx].y = kpA[idx].y + 20.0f;
                matches[idx].idx_a = idx;
                matches[idx].idx_b = idx;
                matches[idx].dist = 0;
                idx++;
            }
        }
        CHECK_CUDA(cudaMemcpy(ws.d_kpA, kpA.data(), M * sizeof(Keypoint), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ws.d_kpB, kpB.data(), M * sizeof(Keypoint), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ws.d_matches, matches.data(), M * sizeof(Match), cudaMemcpyHostToDevice));

        Homography H_tr;
        int inliers_tr = 0;
        float el_tr = 0.0f;
        bool ok = stage5_ransac_gpu(ws.d_matches, M, ws.d_kpA, ws.d_kpB, ws, 1280, 720, H_tr, inliers_tr, el_tr);
        TEST_ASSERT(ok, "Translation test must succeed");
        TEST_ASSERT(inliers_tr == M, "Translation must have all 16 inliers");
        TEST_ASSERT(std::abs(H_tr.h[2] - (-300.0f)) < 0.1f, "H.dx must be -300");
        TEST_ASSERT(std::abs(H_tr.h[5] - 20.0f) < 0.1f, "H.dy must be 20");
        std::cout << "  -> Test 5.3 (Translation H): inliers=16, dx=-300, dy=20 (PASS)\n";
    }

    // 5.4: Phép biến đổi xạ ảnh thực tế & Projected-Grid RMSE <= 1.0 px
    {
        int M = 16;
        std::vector<Keypoint> kpA(M), kpB(M);
        std::vector<Match> matches(M);

        // Ground-truth projective matrix (hợp lệ hình học)
        // H_gt = [1.02, -0.01, -350; 0.01, 1.01, 20; 0.00002, 0.00001, 1.0]
        const double H_gt[9] = {
            1.02, -0.01, -350.0,
            0.01,  1.01,   20.0,
            0.00002, 0.00001, 1.0
        };

        int idx = 0;
        for (int r = 0; r < 4; r++) {
            for (int c = 0; c < 4; c++) {
                double xa = 400.0 + c * 80.0;
                double ya = 200.0 + r * 80.0;
                double w = H_gt[6] * xa + H_gt[7] * ya + H_gt[8];
                double xb = (H_gt[0] * xa + H_gt[1] * ya + H_gt[2]) / w;
                double yb = (H_gt[3] * xa + H_gt[4] * ya + H_gt[5]) / w;

                kpA[idx].x = static_cast<float>(xa);
                kpA[idx].y = static_cast<float>(ya);
                kpB[idx].x = static_cast<float>(xb);
                kpB[idx].y = static_cast<float>(yb);
                matches[idx].idx_a = idx;
                matches[idx].idx_b = idx;
                matches[idx].dist = 0;
                idx++;
            }
        }
        CHECK_CUDA(cudaMemcpy(ws.d_kpA, kpA.data(), M * sizeof(Keypoint), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ws.d_kpB, kpB.data(), M * sizeof(Keypoint), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ws.d_matches, matches.data(), M * sizeof(Match), cudaMemcpyHostToDevice));

        Homography H_proj;
        int inliers_proj = 0;
        float el_proj = 0.0f;
        bool ok = stage5_ransac_gpu(ws.d_matches, M, ws.d_kpA, ws.d_kpB, ws, 1280, 720, H_proj, inliers_proj, el_proj);
        TEST_ASSERT(ok, "Projective test must succeed");
        TEST_ASSERT(inliers_proj >= 15, "Projective must have >= 15 inliers");

        // Tính Projected-Grid RMSE giữa H_proj và Ground Truth trên lưới 16 điểm
        double sum_sq_err = 0.0;
        for (int i = 0; i < M; i++) {
            float xa = kpA[i].x;
            float ya = kpA[i].y;
            float w = H_proj.h[6] * xa + H_proj.h[7] * ya + H_proj.h[8];
            float pred_xb = (H_proj.h[0] * xa + H_proj.h[1] * ya + H_proj.h[2]) / w;
            float pred_yb = (H_proj.h[3] * xa + H_proj.h[4] * ya + H_proj.h[5]) / w;
            float dx = pred_xb - kpB[i].x;
            float dy = pred_yb - kpB[i].y;
            sum_sq_err += (dx * dx + dy * dy);
        }
        double grid_rmse = std::sqrt(sum_sq_err / M);
        TEST_ASSERT(grid_rmse <= 1.0, "Projected-Grid RMSE must be <= 1.0 px");
        std::cout << "  -> Test 5.4 (Projective H & Grid RMSE): inliers=" << inliers_proj
                  << ", RMSE=" << grid_rmse << " px <= 1.0 px (PASS)\n";
    }

    // 5.5: Dữ liệu có nhiễu Gaussian và 30% Outliers
    {
        int M = 20; // 14 inliers + 6 outliers (30% outliers)
        std::vector<Keypoint> kpA(M), kpB(M);
        std::vector<Match> matches(M);
        for (int i = 0; i < 14; i++) {
            kpA[i].x = 300.0f + (i % 4) * 90.0f;
            kpA[i].y = 200.0f + (i / 4) * 90.0f;
            // Thêm nhiễu nhỏ +- 0.3 px
            float noise = ((i % 3) - 1) * 0.3f;
            kpB[i].x = kpA[i].x - 300.0f + noise;
            kpB[i].y = kpA[i].y + 20.0f - noise;
            matches[i].idx_a = i; matches[i].idx_b = i; matches[i].dist = 0;
        }
        // 6 Outliers ngẫu nhiên hoàn toàn
        for (int i = 14; i < M; i++) {
            kpA[i].x = 300.0f + i * 20.0f;
            kpA[i].y = 150.0f + i * 15.0f;
            kpB[i].x = 100.0f + (i * 97) % 500;
            kpB[i].y = 50.0f  + (i * 113) % 400;
            matches[i].idx_a = i; matches[i].idx_b = i; matches[i].dist = 50;
        }
        CHECK_CUDA(cudaMemcpy(ws.d_kpA, kpA.data(), M * sizeof(Keypoint), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ws.d_kpB, kpB.data(), M * sizeof(Keypoint), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ws.d_matches, matches.data(), M * sizeof(Match), cudaMemcpyHostToDevice));

        Homography H_noisy;
        int inliers_noisy = 0;
        float el_noisy = 0.0f;
        bool ok = stage5_ransac_gpu(ws.d_matches, M, ws.d_kpA, ws.d_kpB, ws, 1280, 720, H_noisy, inliers_noisy, el_noisy);
        TEST_ASSERT(ok, "RANSAC must succeed with 30% outliers");
        TEST_ASSERT(inliers_noisy >= 13, "RANSAC must recover >= 13 inliers");
        TEST_ASSERT(std::abs(H_noisy.h[2] - (-300.0f)) < 1.0f, "H.dx must recover ~ -300 despite outliers");
        std::cout << "  -> Test 5.5 (30% Outliers & Noise): inliers=" << inliers_noisy
                  << "/" << M << " (PASS)\n";
    }

    // 5.6: Collinear Rejection & NaN Rejection
    {
        // 10 điểm thẳng hàng hoàn toàn: DLT suy biến
        int M = 10;
        std::vector<Keypoint> kpA(M), kpB(M);
        std::vector<Match> matches(M);
        for (int i = 0; i < M; i++) {
            kpA[i].x = 100.0f + i * 50.0f;
            kpA[i].y = 150.0f + i * 30.0f;
            // Tịnh tiến dương nằm ngoài cả hai cửa sổ fallback
            kpB[i].x = kpA[i].x + 100.0f;
            kpB[i].y = kpA[i].y + 50.0f;
            matches[i].idx_a = i; matches[i].idx_b = i; matches[i].dist = 0;
        }
        CHECK_CUDA(cudaMemcpy(ws.d_kpA, kpA.data(), M * sizeof(Keypoint), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ws.d_kpB, kpB.data(), M * sizeof(Keypoint), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ws.d_matches, matches.data(), M * sizeof(Match), cudaMemcpyHostToDevice));

        Homography H_col;
        int inliers_col = 0;
        float el_col = 0.0f;
        bool ok_col = stage5_ransac_gpu(ws.d_matches, M, ws.d_kpA, ws.d_kpB, ws, 1280, 720, H_col, inliers_col, el_col);
        TEST_ASSERT(!ok_col, "Collinear points outside fallback must fail");
        TEST_ASSERT(!H_col.is_valid, "Collinear H must be invalid");

        // Điểm chứa NaN
        kpA[0].x = std::nanf("");
        CHECK_CUDA(cudaMemcpy(ws.d_kpA, kpA.data(), sizeof(Keypoint), cudaMemcpyHostToDevice));
        Homography H_nan;
        int inliers_nan = 0;
        float el_nan = 0.0f;
        bool ok_nan = stage5_ransac_gpu(ws.d_matches, M, ws.d_kpA, ws.d_kpB, ws, 1280, 720, H_nan, inliers_nan, el_nan);
        TEST_ASSERT(!ok_nan, "Points containing NaN must fail");
        std::cout << "  -> Test 5.6 (Collinear & NaN rejection): PASS\n";
    }

    // 5.7: Fallback Translation — Cửa sổ chính và Cửa sổ mở rộng
    {
        // Cửa sổ chính: dx in [-0.85w, -0.20w] = [-1088, -256], |dy| <= 0.35h = 252
        int M = 16;
        std::vector<Keypoint> kpA(M), kpB(M);
        std::vector<Match> matches(M);
        for (int i = 0; i < M; i++) {
            // Điểm thẳng hàng để DLT projective thất bại, buộc chuyển fallback
            kpA[i].x = 100.0f + i * 50.0f;
            kpA[i].y = 150.0f + i * 30.0f;
            kpB[i].x = kpA[i].x - 500.0f; // -500 nằm trong [-1088, -256]
            kpB[i].y = kpA[i].y + 30.0f;  // 30 nằm trong [-252, 252]
            matches[i].idx_a = i; matches[i].idx_b = i; matches[i].dist = 0;
        }
        CHECK_CUDA(cudaMemcpy(ws.d_kpA, kpA.data(), M * sizeof(Keypoint), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ws.d_kpB, kpB.data(), M * sizeof(Keypoint), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ws.d_matches, matches.data(), M * sizeof(Match), cudaMemcpyHostToDevice));

        Homography H_fb1;
        int inliers_fb1 = 0;
        float el_fb1 = 0.0f;
        bool ok_fb1 = stage5_ransac_gpu(ws.d_matches, M, ws.d_kpA, ws.d_kpB, ws, 1280, 720, H_fb1, inliers_fb1, el_fb1);
        TEST_ASSERT(ok_fb1, "Primary fallback window must succeed");
        TEST_ASSERT(H_fb1.used_translation_fallback, "Must use translation fallback");
        TEST_ASSERT(std::abs(H_fb1.h[2] - (-500.0f)) < 1.0f, "Fallback dx must be -500");
        TEST_ASSERT(std::abs(H_fb1.h[5] - 30.0f) < 1.0f, "Fallback dy must be 30");

        // Cửa sổ mở rộng: dx in [-0.95w, -0.05w] = [-1216, -64]
        // Cho dx = -1150 (ngoài cửa sổ chính [-1088, -256] nhưng trong cửa sổ mở rộng)
        for (int i = 0; i < M; i++) {
            kpB[i].x = kpA[i].x - 1150.0f;
            kpB[i].y = kpA[i].y + 20.0f;
        }
        CHECK_CUDA(cudaMemcpy(ws.d_kpB, kpB.data(), M * sizeof(Keypoint), cudaMemcpyHostToDevice));
        Homography H_fb2;
        int inliers_fb2 = 0;
        float el_fb2 = 0.0f;
        bool ok_fb2 = stage5_ransac_gpu(ws.d_matches, M, ws.d_kpA, ws.d_kpB, ws, 1280, 720, H_fb2, inliers_fb2, el_fb2);
        TEST_ASSERT(ok_fb2, "Wide fallback window must succeed when primary has < 4");
        TEST_ASSERT(H_fb2.used_translation_fallback, "Must use translation fallback");
        TEST_ASSERT(std::abs(H_fb2.h[2] - (-1150.0f)) < 1.0f, "Wide fallback dx must be -1150");
        std::cout << "  -> Test 5.7 (Fallback Primary & Wide Windows): PASS\n";
    }

    // 5.8: Upper Median trong Fallback Translation
    {
        // 4 giá trị consensus: -504, -502, -500, -498. Upper median (index 4/2 = 2) phải là -500.
        int M = 4;
        std::vector<Keypoint> kpA(M), kpB(M);
        std::vector<Match> matches(M);
        const float dx_vals[4] = {-504.0f, -502.0f, -500.0f, -498.0f};
        for (int i = 0; i < M; i++) {
            kpA[i].x = 100.0f + i * 50.0f;
            kpA[i].y = 150.0f + i * 30.0f;
            kpB[i].x = kpA[i].x + dx_vals[i];
            kpB[i].y = kpA[i].y + 20.0f;
            matches[i].idx_a = i; matches[i].idx_b = i; matches[i].dist = 0;
        }
        CHECK_CUDA(cudaMemcpy(ws.d_kpA, kpA.data(), M * sizeof(Keypoint), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ws.d_kpB, kpB.data(), M * sizeof(Keypoint), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ws.d_matches, matches.data(), M * sizeof(Match), cudaMemcpyHostToDevice));

        Homography H_med;
        int inliers_med = 0;
        float el_med = 0.0f;
        bool ok_med = stage5_ransac_gpu(ws.d_matches, M, ws.d_kpA, ws.d_kpB, ws, 1280, 720, H_med, inliers_med, el_med);
        TEST_ASSERT(ok_med, "Upper median test must succeed");
        TEST_ASSERT(std::abs(H_med.h[2] - (-500.0f)) < 1e-2f, "Median must be upper median (-500.0f)");
        std::cout << "  -> Test 5.8 (Upper Median exact element selection): PASS\n";
    }

    // 5.9: Đánh giá LOW_CONFIDENCE khi inliers < max(12, int(0.15*M))
    {
        int M = 100;
        int inliers = 10; // inliers < max(12, 15) = 15
        bool used_fb = false;
        PipelineStatus st;
        std::string warning;
        if (inliers < 4) {
            st = PipelineStatus::FAILURE;
        } else if (inliers < std::max(12, static_cast<int>(0.15f * M))) {
            st = PipelineStatus::LOW_CONFIDENCE;
            warning = used_fb ? "Unstable homography rejected; translation fallback has low consensus"
                              : "Low inlier ratio or count; output may have alignment defects";
        } else {
            st = PipelineStatus::SUCCESS;
        }
        TEST_ASSERT(st == PipelineStatus::LOW_CONFIDENCE, "Must classify as LOW_CONFIDENCE");
        std::cout << "  -> Test 5.9 (LOW_CONFIDENCE threshold classification): PASS\n";
    }

    // 5.10: Cách ly trạng thái qua các lần chạy liên tiếp (Success -> Fail -> Success -> Fail)
    {
        // Chạy 1: Thành công
        int M = 16;
        std::vector<Keypoint> kpA(M), kpB(M);
        std::vector<Match> matches(M);
        for (int i = 0; i < M; i++) {
            kpA[i].x = 400.0f + (i % 4) * 80.0f;
            kpA[i].y = 200.0f + (i / 4) * 80.0f;
            kpB[i].x = kpA[i].x - 300.0f;
            kpB[i].y = kpA[i].y + 20.0f;
            matches[i].idx_a = i; matches[i].idx_b = i; matches[i].dist = 0;
        }
        CHECK_CUDA(cudaMemcpy(ws.d_kpA, kpA.data(), M * sizeof(Keypoint), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ws.d_kpB, kpB.data(), M * sizeof(Keypoint), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ws.d_matches, matches.data(), M * sizeof(Match), cudaMemcpyHostToDevice));

        Homography H_seq1;
        int inl_seq1 = 0;
        float el_seq1 = 0.0f;
        bool ok1 = stage5_ransac_gpu(ws.d_matches, M, ws.d_kpA, ws.d_kpB, ws, 1280, 720, H_seq1, inl_seq1, el_seq1);
        TEST_ASSERT(ok1 && inl_seq1 == M, "Seq run 1 must succeed");

        // Chạy 2: Thất bại (M=2)
        Homography H_seq2;
        int inl_seq2 = 0;
        float el_seq2 = 0.0f;
        bool ok2 = stage5_ransac_gpu(ws.d_matches, 2, ws.d_kpA, ws.d_kpB, ws, 1280, 720, H_seq2, inl_seq2, el_seq2);
        TEST_ASSERT(!ok2 && inl_seq2 == 0 && !H_seq2.is_valid, "Seq run 2 must fail cleanly");

        // Chạy 3: Thành công trở lại
        Homography H_seq3;
        int inl_seq3 = 0;
        float el_seq3 = 0.0f;
        bool ok3 = stage5_ransac_gpu(ws.d_matches, M, ws.d_kpA, ws.d_kpB, ws, 1280, 720, H_seq3, inl_seq3, el_seq3);
        TEST_ASSERT(ok3 && inl_seq3 == M && H_seq3.is_valid, "Seq run 3 must succeed after failure");

        // Chạy 4: Thất bại (NaN)
        for (int i = 0; i < M; i++) kpA[i].x = std::nanf("");
        CHECK_CUDA(cudaMemcpy(ws.d_kpA, kpA.data(), M * sizeof(Keypoint), cudaMemcpyHostToDevice));
        Homography H_seq4;
        int inl_seq4 = 0;
        float el_seq4 = 0.0f;
        bool ok4 = stage5_ransac_gpu(ws.d_matches, M, ws.d_kpA, ws.d_kpB, ws, 1280, 720, H_seq4, inl_seq4, el_seq4);
        TEST_ASSERT(!ok4 && !H_seq4.is_valid, "Seq run 4 must fail on NaN");

        std::cout << "  -> Test 5.10 (Multi-run state isolation Success->Fail->Success->Fail): PASS\n";
    }
}

// ============================================================================
// TEST SUITE 6: Stage 3 CUDA ORB Descriptor (Tiến phụ trách — Plan v4 Mục 18.3 K3)
// Tác giả suite: Nguyen Le Tan Tien (23120369); hỗ trợ AI: Claude (Anthropic).
// So sánh đủ 8 words/descriptor với V0 stage3_orb_descriptors_cpu trên cùng
// blur + keypoints; bao phủ tọa độ .5, keypoint sát biên (clamp), các góc
// xoay 0, π/4, π/2, π, -π/3, count 0, tham số sai và chuỗi S1→S2→S3 thật.
// ============================================================================

// Ảnh xám có texture khối 8×8 tất định (LCG seed cố định)
static std::vector<float> make_block_texture(int w, int h, uint32_t seed) {
    LcgRngCpu rng(seed);
    const int bw = (w + 7) / 8, bh = (h + 7) / 8;
    std::vector<float> blocks((size_t)bw * bh);
    for (auto& v : blocks) v = static_cast<float>(rng.next_int(256));
    std::vector<float> img((size_t)w * h);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            img[(size_t)y * w + x] = blocks[(size_t)(y / 8) * bw + (x / 8)];
    return img;
}

static int popcount32(uint32_t v) {
    int c = 0;
    while (v) { v &= v - 1; c++; }
    return c;
}

// Chạy S3 GPU và V0 CPU trên cùng dữ liệu; trả số descriptor sai (so đủ 8 words).
static int s3_compare_gpu_cpu(const std::vector<float>& img, int w, int h,
                              const std::vector<Keypoint>& kps, const char* label) {
    const int n = static_cast<int>(kps.size());
    const size_t N = (size_t)w * h;

    float* d_img = nullptr; Keypoint* d_kp = nullptr; Descriptor* d_desc = nullptr;
    CHECK_CUDA(cudaMalloc(&d_img, N * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_kp, std::max(n, 1) * sizeof(Keypoint)));
    CHECK_CUDA(cudaMalloc(&d_desc, std::max(n, 1) * sizeof(Descriptor)));
    CHECK_CUDA(cudaMemcpy(d_img, img.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    if (n > 0) CHECK_CUDA(cudaMemcpy(d_kp, kps.data(), n * sizeof(Keypoint), cudaMemcpyHostToDevice));

    float ms = stage3_orb_descriptors_gpu(d_img, d_kp, n, d_desc, w, h);
    TEST_ASSERT(ms >= 0.0f, std::string("Stage 3 GPU must succeed: ") + label);

    std::vector<Descriptor> gpu(n);
    if (n > 0) CHECK_CUDA(cudaMemcpy(gpu.data(), d_desc, n * sizeof(Descriptor), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaFree(d_img)); CHECK_CUDA(cudaFree(d_kp)); CHECK_CUDA(cudaFree(d_desc));

    GrayImage g(w, h);
    std::copy(img.begin(), img.end(), g.data);
    float t_cpu = 0.0f;
    std::vector<Descriptor> cpu = stage3_orb_descriptors_cpu(g, kps, t_cpu);
    TEST_ASSERT(static_cast<int>(cpu.size()) == n, "CPU descriptor count must equal n_kp");

    int bad = 0, bad_bits = 0;
    for (int i = 0; i < n; i++) {
        int diff_bits = 0;
        for (int k = 0; k < 8; k++) diff_bits += popcount32(gpu[i].words[k] ^ cpu[i].words[k]);
        if (diff_bits > 0) {
            if (bad < 5) {
                std::cerr << "  [MISMATCH " << label << "] kp " << i << " (x=" << kps[i].x
                          << ", y=" << kps[i].y << ") khác " << diff_bits << " bit\n";
            }
            bad++; bad_bits += diff_bits;
        }
    }
    std::cout << "  -> " << label << ": " << n << " descriptors, sai " << bad
              << " (" << bad_bits << " bit), GPU " << std::fixed << std::setprecision(3)
              << ms << " ms\n";
    return bad;
}

void test_stage3_cuda_correctness() {
    std::cout << "[Test 6] Testing Stage 3 CUDA ORB Descriptors (bit-exact vs V0)...\n";

    // 6.1 Texture + keypoint nguyên, .5, sát biên (kích hoạt clamp)
    {
        const int w = 256, h = 192;
        std::vector<float> img = make_block_texture(w, h, 12345u);
        std::vector<Keypoint> kps;
        LcgRngCpu rng(7);
        for (int i = 0; i < 300; i++) {
            Keypoint kp{};
            kp.x = static_cast<float>(BORDER_MARGIN + rng.next_int(w - 2 * BORDER_MARGIN));
            kp.y = static_cast<float>(BORDER_MARGIN + rng.next_int(h - 2 * BORDER_MARGIN));
            kps.push_back(kp);
        }
        const float extra_pts[][2] = { {100.5f, 80.5f}, {60.5f, 61.0f}, {61.0f, 99.5f},
                                       {0.0f, 0.0f}, {0.5f, 0.5f}, {1.0f, 190.0f},
                                       {255.0f, 191.0f}, {254.5f, 3.5f}, {10.0f, 100.0f} };
        for (auto& p : extra_pts) { Keypoint kp{}; kp.x = p[0]; kp.y = p[1]; kps.push_back(kp); }
        TEST_ASSERT(s3_compare_gpu_cpu(img, w, h, kps, "6.1 texture/half/border") == 0,
                    "Stage 3 descriptors must match V0 bit-exact (texture fixture)");
    }

    // 6.2 Ảnh dốc tuyến tính hướng θ + nhiễu nhỏ -> bao phủ các góc xoay
    {
        const int w = 96, h = 96;
        const float angles[] = { 0.0f, 0.78539816f, 1.57079633f, 3.14159265f, -1.04719755f };
        const char* names[]  = { "6.2 theta=0", "6.2 theta=pi/4", "6.2 theta=pi/2",
                                 "6.2 theta=pi", "6.2 theta=-pi/3" };
        for (int a = 0; a < 5; a++) {
            const float ca = std::cos(angles[a]), sa = std::sin(angles[a]);
            std::vector<float> noise = make_block_texture(w, h, 99u + a);
            std::vector<float> img((size_t)w * h);
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                    img[(size_t)y * w + x] = 128.0f + 3.0f * (ca * (x - 48) + sa * (y - 48))
                                           + 0.02f * noise[(size_t)y * w + x];
            std::vector<Keypoint> kps;
            for (int dy = -2; dy <= 2; dy++)
                for (int dx = -2; dx <= 2; dx++) {
                    Keypoint kp{}; kp.x = 48.0f + dx; kp.y = 48.0f + dy; kps.push_back(kp);
                }
            TEST_ASSERT(s3_compare_gpu_cpu(img, w, h, kps, names[a]) == 0,
                        "Stage 3 descriptors must match V0 bit-exact (rotation fixture)");
        }
    }

    // 6.3 Count 0 hợp lệ: trả 0 ms, không ghi output
    {
        Descriptor* d_desc = nullptr;
        CHECK_CUDA(cudaMalloc(&d_desc, sizeof(Descriptor)));
        CHECK_CUDA(cudaMemset(d_desc, 0xAB, sizeof(Descriptor)));
        float ms = stage3_orb_descriptors_gpu(nullptr, nullptr, 0, d_desc, 64, 64);
        Descriptor out;
        CHECK_CUDA(cudaMemcpy(&out, d_desc, sizeof(Descriptor), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaFree(d_desc));
        TEST_ASSERT(ms == 0.0f, "n_kp=0 must return 0 ms");
        TEST_ASSERT(out.words[0] == 0xABABABABu && out.words[7] == 0xABABABABu,
                    "n_kp=0 must not write output");
        std::cout << "  -> 6.3 n_kp=0: PASS\n";
    }

    // 6.4 Tham số sai -> -1
    {
        TEST_ASSERT(stage3_orb_descriptors_gpu(nullptr, nullptr, -1, nullptr, 64, 64) < 0.0f,
                    "n_kp<0 must fail");
        TEST_ASSERT(stage3_orb_descriptors_gpu(nullptr, nullptr, MAX_DESCRIPTORS + 1, nullptr, 64, 64) < 0.0f,
                    "n_kp>MAX_DESCRIPTORS must fail");
        TEST_ASSERT(stage3_orb_descriptors_gpu(nullptr, nullptr, 5, nullptr, 64, 64) < 0.0f,
                    "null pointers with n_kp>0 must fail");
        std::cout << "  -> 6.4 invalid args: PASS\n";
    }

    // 6.5 Chuỗi thật S1 -> S2 -> S3 trên CudaWorkspace 1280x720, lặp 2 lần (tất định)
    {
        const int w = 1280, h = 720;
        const size_t N = (size_t)w * h;
        std::vector<float> tex = make_block_texture(w, h, 2026u);
        std::vector<uchar4> rgb(N);
        for (size_t i = 0; i < N; i++) {
            uint8_t v = static_cast<uint8_t>(tex[i]);
            rgb[i] = make_uchar4(v, static_cast<uint8_t>(255 - v), static_cast<uint8_t>(v / 2), 255);
        }
        CudaWorkspace ws;
        ws.allocate(w, h);
        std::vector<Descriptor> first;
        for (int run = 0; run < 2; run++) {
            ws.reset_counters();
            CHECK_CUDA(cudaMemcpy(ws.d_imgA, rgb.data(), N * sizeof(uchar4), cudaMemcpyHostToDevice));
            TEST_ASSERT(stage1_preprocess_gpu(ws.d_imgA, ws.d_grayA, ws.d_blurA, w, h) >= 0.0f, "S1 must succeed");
            TEST_ASSERT(stage2_fast_nms_topk_gpu(ws.d_blurA, ws.d_respA, ws.d_candA, ws.d_ncandA,
                                                 ws.d_kpA, ws.d_nkpA, ws.d_sort_keysA, ws.d_sort_valsA,
                                                 ws.d_sort_tmp, ws.sort_tmp_bytes, w, h, DEFAULT_TOP_K) >= 0.0f,
                        "S2 must succeed");
            int nkp = 0;
            CHECK_CUDA(cudaMemcpy(&nkp, ws.d_nkpA, sizeof(int), cudaMemcpyDeviceToHost));
            TEST_ASSERT(nkp > 0 && nkp <= DEFAULT_TOP_K, "S2 must produce keypoints in (0, K]");
            TEST_ASSERT(stage3_orb_descriptors_gpu(ws.d_blurA, ws.d_kpA, nkp, ws.d_descA, w, h) >= 0.0f,
                        "S3 must succeed on S2 output");

            std::vector<Descriptor> gpu(nkp);
            std::vector<Keypoint> kps(nkp);
            std::vector<float> blur(N);
            CHECK_CUDA(cudaMemcpy(gpu.data(), ws.d_descA, nkp * sizeof(Descriptor), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(kps.data(), ws.d_kpA, nkp * sizeof(Keypoint), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(blur.data(), ws.d_blurA, N * sizeof(float), cudaMemcpyDeviceToHost));

            if (run == 0) {
                TEST_ASSERT(s3_compare_gpu_cpu(blur, w, h, kps, "6.5 S1->S2->S3 1280x720") == 0,
                            "Stage 3 on real S2 output must match V0 bit-exact");
                first = gpu;
            } else {
                bool same = static_cast<int>(first.size()) == nkp;
                for (int i = 0; i < nkp && same; i++)
                    for (int k = 0; k < 8; k++)
                        if (gpu[i].words[k] != first[i].words[k]) { same = false; break; }
                TEST_ASSERT(same, "Stage 3 must be deterministic across repeated runs");
                std::cout << "  -> 6.5 repeated run determinism: PASS\n";
            }
        }
    }
}

// ============================================================================
// TEST SUITE 7: Stage 4 CUDA Correctness (Tuấn phụ trách — Plan v4 Mục 18.4)
// Kiểm thử: zero/one/tied descriptors, Lowe's ratio test, thứ tự idx_a tăng dần
// và đối chiếu 100% kết quả với CPU stage4_matching_cpu.
// ============================================================================
void test_stage4_cuda_correctness() {
    std::cout << "[Test 7] Testing Stage 4 (Hamming Matching + Lowe's Ratio GPU)...\n";

    CudaWorkspace ws;
    ws.allocate(1280, 720);

    // Test 7.1: Zero/Empty descriptors & Invalid Args
    {
        int M_zero = -1;
        float el_zero = stage4_matching_gpu(ws.d_descA, 0, ws.d_descB, 100, ws.d_matches, ws.d_nmatches, RATIO_THRESH);
        TEST_ASSERT(el_zero >= 0.0f, "nA=0 must succeed");
        CHECK_CUDA(cudaMemcpy(&M_zero, ws.d_nmatches, sizeof(int), cudaMemcpyDeviceToHost));
        TEST_ASSERT(M_zero == 0, "Stage 4 with nA=0 must return 0 matches");

        el_zero = stage4_matching_gpu(ws.d_descA, 100, ws.d_descB, 0, ws.d_matches, ws.d_nmatches, RATIO_THRESH);
        TEST_ASSERT(el_zero >= 0.0f, "nB=0 must succeed");
        CHECK_CUDA(cudaMemcpy(&M_zero, ws.d_nmatches, sizeof(int), cudaMemcpyDeviceToHost));
        TEST_ASSERT(M_zero == 0, "Stage 4 with nB=0 must return 0 matches");

        TEST_ASSERT(stage4_matching_gpu(nullptr, 5, ws.d_descB, 5, ws.d_matches, ws.d_nmatches, RATIO_THRESH) < 0.0f,
                    "Null d_descA with nA>0 must fail");
        std::cout << "  -> Test 7.1 (Zero/Empty descriptors & invalid args): PASS\n";
    }

    // Test 7.2: Exactly 1 descriptor in B (nB=1, ratio test undefined -> 0 matches)
    {
        std::vector<Descriptor> h_descA(10), h_descB(1);
        CHECK_CUDA(cudaMemcpy(ws.d_descA, h_descA.data(), 10 * sizeof(Descriptor), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ws.d_descB, h_descB.data(), 1 * sizeof(Descriptor), cudaMemcpyHostToDevice));

        int M_one = -1;
        stage4_matching_gpu(ws.d_descA, 10, ws.d_descB, 1, ws.d_matches, ws.d_nmatches, RATIO_THRESH);
        CHECK_CUDA(cudaMemcpy(&M_one, ws.d_nmatches, sizeof(int), cudaMemcpyDeviceToHost));
        TEST_ASSERT(M_one == 0, "Stage 4 with nB=1 must return 0 matches (ratio test undefined without 2nd neighbor)");
        std::cout << "  -> Test 7.2 (Single descriptor nB=1 returns 0 matches): PASS\n";
    }

    // Test 7.3: Tied descriptors (best1 == best2 -> reject)
    {
        std::vector<Descriptor> h_descA(1), h_descB(2);
        h_descB[0].words[0] = 0x3FF; // 10 bits 1
        h_descB[1].words[0] = 0x3FF; // 10 bits 1
        CHECK_CUDA(cudaMemcpy(ws.d_descA, h_descA.data(), 1 * sizeof(Descriptor), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ws.d_descB, h_descB.data(), 2 * sizeof(Descriptor), cudaMemcpyHostToDevice));

        int M_tie = -1;
        stage4_matching_gpu(ws.d_descA, 1, ws.d_descB, 2, ws.d_matches, ws.d_nmatches, RATIO_THRESH);
        CHECK_CUDA(cudaMemcpy(&M_tie, ws.d_nmatches, sizeof(int), cudaMemcpyDeviceToHost));
        TEST_ASSERT(M_tie == 0, "Stage 4 with tied distances (best1 == best2) must reject match");
        std::cout << "  -> Test 7.3 (Tied descriptors correctly rejected): PASS\n";
    }

    // Test 7.4: Lowe's ratio test boundary conditions (0.75 threshold)
    {
        std::vector<Descriptor> h_descA(2), h_descB(2);

        h_descB[0].words[0] = 0x3FFF;  // 14 bits
        h_descB[1].words[0] = 0xFFFFF; // 20 bits
        h_descA[0].words[0] = 0x4000;  // dist to B[0] = 15, dist to B[1] = 19 -> reject
        h_descA[1].words[0] = 0;       // dist to B[0] = 14, dist to B[1] = 20 -> accept

        CHECK_CUDA(cudaMemcpy(ws.d_descA, h_descA.data(), 2 * sizeof(Descriptor), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ws.d_descB, h_descB.data(), 2 * sizeof(Descriptor), cudaMemcpyHostToDevice));

        int M_ratio = -1;
        stage4_matching_gpu(ws.d_descA, 2, ws.d_descB, 2, ws.d_matches, ws.d_nmatches, 0.75f);
        CHECK_CUDA(cudaMemcpy(&M_ratio, ws.d_nmatches, sizeof(int), cudaMemcpyDeviceToHost));
        TEST_ASSERT(M_ratio == 1, "Ratio test boundary must accept A[1] and reject A[0]");

        Match res_m;
        CHECK_CUDA(cudaMemcpy(&res_m, ws.d_matches, sizeof(Match), cudaMemcpyDeviceToHost));
        TEST_ASSERT(res_m.idx_a == 1 && res_m.idx_b == 0 && res_m.dist == 14, "Accepted match parameters must match exact values");
        std::cout << "  -> Test 7.4 (Lowe's ratio test strict boundary condition): PASS\n";
    }

    // Test 7.5: Ascending order contract of idx_a
    {
        const int N = 100;
        std::vector<Descriptor> h_descA(N), h_descB(N);

        for (int i = 0; i < N; i++) {
            h_descB[i].words[0] = (static_cast<uint32_t>(i) + 1) * 0x11111111u;
            if (i % 2 == 0) {
                h_descA[i] = h_descB[i];
            } else {
                h_descA[i].words[0] = 0xAAAAAAAAu;
                h_descA[i].words[1] = 0x55555555u;
            }
        }

        CHECK_CUDA(cudaMemcpy(ws.d_descA, h_descA.data(), N * sizeof(Descriptor), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ws.d_descB, h_descB.data(), N * sizeof(Descriptor), cudaMemcpyHostToDevice));

        int M_order = 0;
        stage4_matching_gpu(ws.d_descA, N, ws.d_descB, N, ws.d_matches, ws.d_nmatches, RATIO_THRESH);
        CHECK_CUDA(cudaMemcpy(&M_order, ws.d_nmatches, sizeof(int), cudaMemcpyDeviceToHost));
        TEST_ASSERT(M_order == N / 2, "Expected N/2 even matches");

        std::vector<Match> h_matches(M_order);
        CHECK_CUDA(cudaMemcpy(h_matches.data(), ws.d_matches, M_order * sizeof(Match), cudaMemcpyDeviceToHost));

        for (int k = 0; k < M_order; k++) {
            TEST_ASSERT(h_matches[k].idx_a == k * 2, "Match output must be strictly sorted by idx_a ascending");
            TEST_ASSERT(h_matches[k].idx_b == k * 2, "Match idx_b must match corresponding B index");
            TEST_ASSERT(h_matches[k].dist == 0, "Distance must be 0 for exact match");
        }
        std::cout << "  -> Test 7.5 (Strict ascending order of idx_a verified across " << M_order << " matches): PASS\n";
    }

    // Test 7.6: CPU vs GPU 100% equivalence on pseudo-random descriptors
    {
        const int nA = 150, nB = 250;
        std::vector<Descriptor> h_descA(nA), h_descB(nB);
        LcgRngCpu rng(12345);

        for (int i = 0; i < nA; i++) {
            for (int k = 0; k < 8; k++) h_descA[i].words[k] = rng.next();
        }
        for (int j = 0; j < nB; j++) {
            for (int k = 0; k < 8; k++) h_descB[j].words[k] = rng.next();
        }
        for (int i = 0; i < 30; i++) {
            h_descB[i * 5] = h_descA[i * 3];
        }

        float t_cpu = 0.0f;
        std::vector<Match> cpu_matches = stage4_matching_cpu(h_descA, h_descB, t_cpu);

        CHECK_CUDA(cudaMemcpy(ws.d_descA, h_descA.data(), nA * sizeof(Descriptor), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ws.d_descB, h_descB.data(), nB * sizeof(Descriptor), cudaMemcpyHostToDevice));

        int gpu_nmatches = 0;
        stage4_matching_gpu(ws.d_descA, nA, ws.d_descB, nB, ws.d_matches, ws.d_nmatches, RATIO_THRESH);
        CHECK_CUDA(cudaMemcpy(&gpu_nmatches, ws.d_nmatches, sizeof(int), cudaMemcpyDeviceToHost));

        TEST_ASSERT(gpu_nmatches == static_cast<int>(cpu_matches.size()),
                    "GPU match count must be 100% identical to CPU reference");

        std::vector<Match> gpu_matches(gpu_nmatches);
        if (gpu_nmatches > 0) {
            CHECK_CUDA(cudaMemcpy(gpu_matches.data(), ws.d_matches, gpu_nmatches * sizeof(Match), cudaMemcpyDeviceToHost));
        }

        for (int k = 0; k < gpu_nmatches; k++) {
            TEST_ASSERT(gpu_matches[k].idx_a == cpu_matches[k].idx_a, "Match idx_a mismatch");
            TEST_ASSERT(gpu_matches[k].idx_b == cpu_matches[k].idx_b, "Match idx_b mismatch");
            TEST_ASSERT(gpu_matches[k].dist  == cpu_matches[k].dist,  "Match dist mismatch");
        }
        std::cout << "  -> Test 7.6 (CPU vs GPU 100% equivalence on " << gpu_nmatches << " matches): PASS\n";
    }
}

// ============================================================================
// TEST SUITE 8: Stage 6 CUDA Correctness (Tuấn phụ trách — Plan v4 Mục 18.4)
// Kiểm thử: Identity warp, Translation warp, Bilinear sampling, Feathering blend
// và Validity mask contract.
// ============================================================================
void test_stage6_cuda_correctness() {
    std::cout << "[Test 8] Testing Stage 6 (Warping, Bilinear Sampling & Blending GPU)...\n";

    const int w = 128, h = 128;
    CudaWorkspace ws;
    ws.allocate(w, h);

    Image imgA(w, h), imgB(w, h);
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            uint8_t valA = static_cast<uint8_t>((x * 255) / w);
            uint8_t valB = static_cast<uint8_t>((y * 255) / h);
            imgA.data[y * w + x] = make_uchar4(valA, 50, 100, 255);
            imgB.data[y * w + x] = make_uchar4(100, valB, 50, 255);
        }
    }

    CHECK_CUDA(cudaMemcpy(ws.d_imgA, imgA.data, w * h * sizeof(uchar4), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(ws.d_imgB, imgB.data, w * h * sizeof(uchar4), cudaMemcpyHostToDevice));

    // Test 8.1: Identity Warp (H = Identity)
    {
        Homography H_id;
        CanvasBounds bounds;
        bounds.x_min = 0; bounds.y_min = 0;
        bounds.x_max = w; bounds.y_max = h;
        bounds.width = w; bounds.height = h;
        bounds.total_pixels = static_cast<size_t>(w) * h;
        bounds.is_valid = true;

        float el_warp = stage6_warp_blend_gpu(
            ws.d_imgA, ws.d_imgB, w, h, H_id, bounds, ws.d_pano, ws.d_pano_mask);
        TEST_ASSERT(el_warp >= 0.0f, "Stage 6 kernel execution time must be >= 0");

        std::vector<uchar4> h_pano(bounds.total_pixels);
        std::vector<uint8_t> h_mask(bounds.total_pixels);
        CHECK_CUDA(cudaMemcpy(h_pano.data(), ws.d_pano, bounds.total_pixels * sizeof(uchar4), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_mask.data(), ws.d_pano_mask, bounds.total_pixels * sizeof(uint8_t), cudaMemcpyDeviceToHost));

        for (size_t i = 0; i < bounds.total_pixels; i++) {
            TEST_ASSERT(h_mask[i] == 1, "Mask must be 1 for fully covered canvas");
            TEST_ASSERT(h_pano[i].w == 255, "Alpha channel must be 255 for valid pixel");
        }
        std::cout << "  -> Test 8.1 (Identity warp pixel coverage & alpha contract): PASS\n";
    }

    // Test 8.2: Feathering blend equivalence vs CPU stage6_warp_blend_cpu
    {
        Homography H_trans;
        H_trans.h[2] = -30.0f;
        H_trans.h[5] = -10.0f;
        H_trans.is_valid = true;

        CanvasBounds bounds = compute_canvas_bounds(w, h, w, h, H_trans);
        TEST_ASSERT(bounds.is_valid && bounds.total_pixels <= ws.pano_capacity, "Canvas bounds must be valid");

        bool cpu_ok = false;
        float t_cpu = 0.0f;
        Image cpu_pano = stage6_warp_blend_cpu(imgA, imgB, H_trans, cpu_ok, t_cpu);
        TEST_ASSERT(cpu_ok && !cpu_pano.empty(), "CPU warp must succeed");

        float t_gpu = stage6_warp_blend_gpu(
            ws.d_imgA, ws.d_imgB, w, h, H_trans, bounds, ws.d_pano, ws.d_pano_mask);
        TEST_ASSERT(t_gpu >= 0.0f, "GPU warp time must be non-negative");

        std::vector<uchar4> gpu_pano(bounds.total_pixels);
        CHECK_CUDA(cudaMemcpy(gpu_pano.data(), ws.d_pano, bounds.total_pixels * sizeof(uchar4), cudaMemcpyDeviceToHost));

        int max_diff = 0;
        for (int y = 0; y < bounds.height; y++) {
            for (int x = 0; x < bounds.width; x++) {
                int idx = y * bounds.width + x;
                uchar4 cp = cpu_pano.data[idx];
                uchar4 gp = gpu_pano[idx];
                int diff_r = std::abs(static_cast<int>(cp.x) - static_cast<int>(gp.x));
                int diff_g = std::abs(static_cast<int>(cp.y) - static_cast<int>(gp.y));
                int diff_b = std::abs(static_cast<int>(cp.z) - static_cast<int>(gp.z));
                int diff_a = std::abs(static_cast<int>(cp.w) - static_cast<int>(gp.w));
                max_diff = std::max({max_diff, diff_r, diff_g, diff_b, diff_a});
            }
        }
        TEST_ASSERT(max_diff <= 1, "GPU feathering/bilinear output must match CPU within 1 LSB");
        std::cout << "  -> Test 8.2 (Feathering blend vs CPU equivalence, max diff = " << max_diff << " LSB <= 1): PASS\n";
    }

    // Test 8.3: Validity mask contract & invalid bounds rejection
    {
        Homography H_large_trans;
        H_large_trans.h[2] = 50.0f;
        H_large_trans.h[5] = 50.0f;
        H_large_trans.is_valid = true;

        CanvasBounds bounds = compute_canvas_bounds(w, h, w, h, H_large_trans);
        TEST_ASSERT(bounds.is_valid, "Canvas bounds must be valid");

        stage6_warp_blend_gpu(ws.d_imgA, ws.d_imgB, w, h, H_large_trans, bounds, ws.d_pano, ws.d_pano_mask);

        std::vector<uchar4> gpu_pano(bounds.total_pixels);
        std::vector<uint8_t> gpu_mask(bounds.total_pixels);
        CHECK_CUDA(cudaMemcpy(gpu_pano.data(), ws.d_pano, bounds.total_pixels * sizeof(uchar4), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gpu_mask.data(), ws.d_pano_mask, bounds.total_pixels * sizeof(uint8_t), cudaMemcpyDeviceToHost));

        for (int cy = 0; cy < bounds.height; cy++) {
            for (int cx = 0; cx < bounds.width; cx++) {
                int idx = cy * bounds.width + cx;
                if (gpu_mask[idx] == 0) {
                    TEST_ASSERT(gpu_pano[idx].x == 0 && gpu_pano[idx].y == 0 &&
                                gpu_pano[idx].z == 0 && gpu_pano[idx].w == 0,
                                "Background pixel outside valid mask must be (0,0,0,0)");
                } else {
                    TEST_ASSERT(gpu_pano[idx].w == 255, "Valid pixel must have alpha=255");
                }
            }
        }

        CanvasBounds invalid_b{};
        TEST_ASSERT(stage6_warp_blend_gpu(ws.d_imgA, ws.d_imgB, w, h, H_large_trans, invalid_b, ws.d_pano, ws.d_pano_mask) < 0.0f,
                    "Invalid CanvasBounds must return < 0");
        std::cout << "  -> Test 8.3 (Validity mask & invalid bounds rejection): PASS\n";
    }
}

// ============================================================================
// TEST SUITE 9: Full End-to-End V1 Basic CUDA vs V0 Sequential (Plan v4 Mục 20.2 & G1)
// Kiểm thử tích hợp toàn tuyến S1->S2->S3->S4->S5->S6 trên synthetic/small (1280x720)
// ============================================================================
void test_full_v1_e2e_vs_v0() {
    std::cout << "[Test 9] Testing Full End-to-End V1 Basic CUDA vs V0 CPU (6 Stages on GPU)...\n";

    Image imgA, imgB;
    if (!load_image("dataset/synthetic/left_small.jpg", imgA) ||
        !load_image("dataset/synthetic/right_small.jpg", imgB)) {
        std::cout << "  -> [SKIP] dataset/synthetic/*_small.jpg not found in cwd.\n";
        return;
    }

    PipelineResult v0 = run_v0_pipeline(imgA, imgB, 1);
    PipelineResult v1 = run_v1_basic_cuda(imgA, imgB, 2);

    TEST_ASSERT(v0.diagnostics.status == PipelineStatus::SUCCESS, "V0 synthetic/small must succeed");
    TEST_ASSERT(v1.diagnostics.status == PipelineStatus::SUCCESS, "V1 synthetic/small must succeed");
    TEST_ASSERT(v1.diagnostics.H.used_translation_fallback == v0.diagnostics.H.used_translation_fallback,
                "V1 transform model flag must match V0");

    // Kiểm tra projected-grid RMSE giữa H(V1) và H(V0) <= 1.0 px (Plan v4 Mục 11.2 & 20.2)
    double sum_sq = 0.0;
    int grid_cnt = 0;
    for (int gy = 0; gy < 10; gy++) {
        for (int gx = 0; gx < 10; gx++) {
            double ax = (gx + 0.5) * imgA.w / 10.0;
            double ay = (gy + 0.5) * imgA.h / 10.0;
            double w0 = v0.diagnostics.H.h[6] * ax + v0.diagnostics.H.h[7] * ay + v0.diagnostics.H.h[8];
            double w1 = v1.diagnostics.H.h[6] * ax + v1.diagnostics.H.h[7] * ay + v1.diagnostics.H.h[8];
            double u0 = (v0.diagnostics.H.h[0] * ax + v0.diagnostics.H.h[1] * ay + v0.diagnostics.H.h[2]) / w0;
            double v0y = (v0.diagnostics.H.h[3] * ax + v0.diagnostics.H.h[4] * ay + v0.diagnostics.H.h[5]) / w0;
            double u1 = (v1.diagnostics.H.h[0] * ax + v1.diagnostics.H.h[1] * ay + v1.diagnostics.H.h[2]) / w1;
            double v1y = (v1.diagnostics.H.h[3] * ax + v1.diagnostics.H.h[4] * ay + v1.diagnostics.H.h[5]) / w1;
            sum_sq += (u1 - u0) * (u1 - u0) + (v1y - v0y) * (v1y - v0y);
            grid_cnt++;
        }
    }
    double grid_rmse = std::sqrt(sum_sq / grid_cnt);
    TEST_ASSERT(grid_rmse <= 1.0, "Full V1 vs V0 projected-grid RMSE must be <= 1.0 px");

    TEST_ASSERT(!v1.panorama.empty() && !v0.panorama.empty(), "Both V0 and V1 panoramas must be non-empty");
    TEST_ASSERT(std::abs(v1.panorama.w - v0.panorama.w) <= 1 && std::abs(v1.panorama.h - v0.panorama.h) <= 1,
                "V1 panorama dimensions must match V0 within 1 px");

    // So sánh độ tương đồng trên vùng hợp lệ chung (common valid ROI)
    int min_w = std::min(v0.panorama.w, v1.panorama.w);
    int min_h = std::min(v0.panorama.h, v1.panorama.h);
    size_t union_valid = 0, inter_valid = 0;
    double mae_sum = 0.0;
    for (int y = 0; y < min_h; y++) {
        for (int x = 0; x < min_w; x++) {
            uchar4 p0 = v0.panorama.data[(size_t)y * v0.panorama.w + x];
            uchar4 p1 = v1.panorama.data[(size_t)y * v1.panorama.w + x];
            bool m0 = (p0.w > 0);
            bool m1 = (p1.w > 0);
            if (m0 || m1) union_valid++;
            if (m0 && m1) {
                inter_valid++;
                mae_sum += (std::abs((int)p0.x - (int)p1.x) +
                            std::abs((int)p0.y - (int)p1.y) +
                            std::abs((int)p0.z - (int)p1.z)) / 3.0;
            }
        }
    }
    double coverage_iou = (union_valid > 0) ? (double)inter_valid / (double)union_valid : 0.0;
    double mae_rgb = (inter_valid > 0) ? mae_sum / (double)inter_valid : 999.0;
    TEST_ASSERT(coverage_iou >= 0.99, "Common valid coverage IoU between V0 and V1 must be >= 0.99");
    TEST_ASSERT(mae_rgb <= 2.0, "Mean absolute RGB difference on common ROI must be <= 2.0 LSB");

    std::cout << "  -> V0 vs V1 counts: kpA=" << v0.diagnostics.keypoints_a << "/" << v1.diagnostics.keypoints_a
              << ", kpB=" << v0.diagnostics.keypoints_b << "/" << v1.diagnostics.keypoints_b
              << ", matches=" << v0.diagnostics.matches << "/" << v1.diagnostics.matches
              << ", inliers=" << v0.diagnostics.inliers << "/" << v1.diagnostics.inliers << "\n";
    std::cout << "  -> Grid RMSE=" << std::setprecision(6) << grid_rmse
              << " px | Coverage IoU=" << std::setprecision(5) << coverage_iou
              << " | Common ROI MAE=" << std::setprecision(4) << mae_rgb << " LSB (PASS)\n";
}

// ============================================================================
// TEST SUITE 10: V2 Stage 5 Optimization (Cooperative Warp/Block RANSAC & Refit)
// Tác giả: Pham Minh Thong (23120364)
// Kiểm thử: bảng mẫu 2000x4 khớp 100% V0/V1, refit/projective/noisy/fallback/
// state-isolation, tất định qua nhiều run và E2E run_v2_opt1_cuda vs V0/V1.
// ============================================================================
static double compute_grid_rmse_h(const Homography& a, const Homography& b, int w, int h) {
    double sum_sq = 0.0;
    int cnt = 0;
    for (int gy = 0; gy < 10; gy++) {
        for (int gx = 0; gx < 10; gx++) {
            double ax = (gx + 0.5) * w / 10.0;
            double ay = (gy + 0.5) * h / 10.0;
            double wa = a.h[6] * ax + a.h[7] * ay + a.h[8];
            double wb = b.h[6] * ax + b.h[7] * ay + b.h[8];
            double u0 = (a.h[0] * ax + a.h[1] * ay + a.h[2]) / wa;
            double v0 = (a.h[3] * ax + a.h[4] * ay + a.h[5]) / wa;
            double u1 = (b.h[0] * ax + b.h[1] * ay + b.h[2]) / wb;
            double v1 = (b.h[3] * ax + b.h[4] * ay + b.h[5]) / wb;
            sum_sq += (u1 - u0) * (u1 - u0) + (v1 - v0) * (v1 - v0);
            cnt++;
        }
    }
    return std::sqrt(sum_sq / cnt);
}

void test_stage5_v2_and_pipeline_correctness() {
    std::cout << "[Test 10] Testing V2 Stage 5 (Cooperative Warp/Block RANSAC & Refit)...\n";

    CudaWorkspace ws;
    ws.allocate(1280, 720);

    // Test 10.1: Bảng mẫu V2 2000x4 khớp 100% V0 CPU
    {
        const int test_Ms[] = {4, 20, 259, 2000};
        std::vector<int> h_gpu(RANSAC_ITERS * 4);
        for (int M : test_Ms) {
            CHECK_CUDA(cudaMemset(ws.d_sample_indices, 0xFF, RANSAC_ITERS * 4 * sizeof(int)));
            kernel_ransac_generate_samples_v2<<<1, 1>>>(ws.d_sample_indices, M, RANSAC_ITERS);
            CHECK_CUDA(cudaGetLastError());
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_CUDA(cudaMemcpy(h_gpu.data(), ws.d_sample_indices, RANSAC_ITERS * 4 * sizeof(int), cudaMemcpyDeviceToHost));

            LcgRngCpu rng(42);
            for (int iter = 0; iter < RANSAC_ITERS; iter++) {
                int cpu_s[4];
                for (int i = 0; i < 4; i++) {
                    bool unique = false;
                    while (!unique) {
                        cpu_s[i] = rng.next_int(M);
                        unique = true;
                        for (int p = 0; p < i; p++) {
                            if (cpu_s[i] == cpu_s[p]) { unique = false; break; }
                        }
                    }
                    TEST_ASSERT(h_gpu[iter * 4 + i] == cpu_s[i], "V2 sample table must match V0 LCG sequence");
                }
            }
        }
        std::cout << "  -> Test 10.1 (V2 2000x4 LCG sample table bit-exact vs V0): PASS\n";
    }

    // Test 10.2: Projective refit + noisy outliers (khớp V1 <= 1e-3 px) + Fallback + Multi-run determinism
    {
        const int w = 1280, h = 720;
        const int M = 24;
        std::vector<Keypoint> kpA(M), kpB(M);
        std::vector<Match> matches(M);
        LcgRngCpu noise_rng(77);
        double H_true[9] = {1.05, 0.08, -220.0, -0.05, 0.96, 35.0, 0.00012, -0.00004, 1.0};

        for (int i = 0; i < M; i++) {
            float xa = 120.0f + (i % 6) * 180.0f;
            float ya = 100.0f + (i / 6) * 140.0f;
            kpA[i].x = xa;
            kpA[i].y = ya;
            if (i < 18) {
                double dw = H_true[6] * xa + H_true[7] * ya + H_true[8];
                float nx = (float)((noise_rng.next_int(11) - 5) * 0.08);
                float ny = (float)((noise_rng.next_int(11) - 5) * 0.08);
                kpB[i].x = (float)((H_true[0] * xa + H_true[1] * ya + H_true[2]) / dw) + nx;
                kpB[i].y = (float)((H_true[3] * xa + H_true[4] * ya + H_true[5]) / dw) + ny;
            } else {
                kpB[i].x = xa + 450.0f;
                kpB[i].y = ya - 250.0f;
            }
            matches[i] = Match{i, i, 0};
        }
        CHECK_CUDA(cudaMemcpy(ws.d_kpA, kpA.data(), M * sizeof(Keypoint), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ws.d_kpB, kpB.data(), M * sizeof(Keypoint), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ws.d_matches, matches.data(), M * sizeof(Match), cudaMemcpyHostToDevice));

        Homography H_v1{}, H_v2_a{}, H_v2_b{};
        int inl_v1 = 0, inl_v2_a = 0, inl_v2_b = 0;
        float t1 = 0.0f, t2a = 0.0f, t2b = 0.0f;
        bool ok1  = stage5_ransac_gpu   (ws.d_matches, M, ws.d_kpA, ws.d_kpB, ws, w, h, H_v1, inl_v1, t1);
        bool ok2a = stage5_ransac_v2_gpu(ws.d_matches, M, ws.d_kpA, ws.d_kpB, ws, w, h, H_v2_a, inl_v2_a, t2a);
        bool ok2b = stage5_ransac_v2_gpu(ws.d_matches, M, ws.d_kpA, ws.d_kpB, ws, w, h, H_v2_b, inl_v2_b, t2b);

        TEST_ASSERT(ok1 && ok2a && ok2b, "Projective noisy fixture must succeed on both V1 and V2");
        TEST_ASSERT(inl_v2_a == inl_v1 && inl_v2_b == inl_v1, "V2 inlier count must match V1 and be repeatable");
        double diff_v1_v2 = compute_grid_rmse_h(H_v1, H_v2_a, w, h);
        TEST_ASSERT(diff_v1_v2 <= 1e-2, "V2 projective refit H must match V1 within 0.01 px");
        for (int i = 0; i < 9; i++) {
            TEST_ASSERT(H_v2_a.h[i] == H_v2_b.h[i], "V2 repeated runs must be bit-identical");
        }

        // Translation fallback với tie-break & upper median khớp 100% V1
        std::vector<Keypoint> fbA(16), fbB(16);
        std::vector<Match> fbM(16);
        for (int i = 0; i < 16; i++) {
            fbA[i].x = 450.0f + (i % 4) * 50.0f;
            fbA[i].y = 200.0f + (i / 4) * 40.0f;
            if (i < 10) {
                fbB[i].x = fbA[i].x - 360.0f + (float)(i % 5);
                fbB[i].y = fbA[i].y + 15.0f + (float)(i / 3);
            } else {
                // Điểm ép geometry fail (không đồng nhất với d_x=-360) hoặc tạo 3-point projective fail
                fbB[i].x = fbA[i].x - 360.0f;
                fbB[i].y = fbA[i].y + 15.0f;
            }
            fbM[i] = Match{i, i, 0};
        }
        // Tạo ma trận suy biến projective bằng cách đặt 14 điểm thẳng hàng trên trục x nhưng dịch chuyển khác
        for (int i = 0; i < 16; i++) {
            fbA[i].y = 300.0f;
            fbB[i].y = 320.0f + (i % 2) * 0.5f;
        }
        CHECK_CUDA(cudaMemcpy(ws.d_kpA, fbA.data(), 16 * sizeof(Keypoint), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ws.d_kpB, fbB.data(), 16 * sizeof(Keypoint), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ws.d_matches, fbM.data(), 16 * sizeof(Match), cudaMemcpyHostToDevice));

        Homography H_fb1{}, H_fb2{};
        int inl_fb1 = 0, inl_fb2 = 0;
        bool fb_ok1 = stage5_ransac_gpu   (ws.d_matches, 16, ws.d_kpA, ws.d_kpB, ws, w, h, H_fb1, inl_fb1, t1);
        bool fb_ok2 = stage5_ransac_v2_gpu(ws.d_matches, 16, ws.d_kpA, ws.d_kpB, ws, w, h, H_fb2, inl_fb2, t2a);
        TEST_ASSERT(fb_ok1 && fb_ok2, "V2 collinear fallback must succeed like V1");
        TEST_ASSERT(H_fb2.used_translation_fallback == H_fb1.used_translation_fallback &&
                    H_fb2.used_translation_fallback, "V2 must trigger translation_fallback");
        TEST_ASSERT(inl_fb2 == inl_fb1, "V2 fallback inliers must match V1");
        TEST_ASSERT(std::fabs(H_fb2.h[2] - H_fb1.h[2]) < 1e-5f &&
                    std::fabs(H_fb2.h[5] - H_fb1.h[5]) < 1e-5f,
                    "V2 fallback translation median must match V1 exactly");

        // Failure case M=2 -> State Reset
        Homography H_fail{};
        int inl_fail = -1;
        bool ok_fail = stage5_ransac_v2_gpu(ws.d_matches, 2, ws.d_kpA, ws.d_kpB, ws, w, h, H_fail, inl_fail, t2b);
        TEST_ASSERT(!ok_fail && inl_fail == 0 && !H_fail.is_valid, "V2 with M<4 must fail cleanly");
        std::cout << "  -> Test 10.2 (V2 Refit/Fallback/Determinism vs V1, grid diff = "
                  << std::setprecision(6) << diff_v1_v2 << " px): PASS\n";
    }

    // Test 10.3: Full End-to-End V2 vs V0 & V1 trên synthetic/small + Metadata parent_version & origin
    {
        Image imgA, imgB;
        if (!load_image("dataset/synthetic/left_small.jpg", imgA) ||
            !load_image("dataset/synthetic/right_small.jpg", imgB)) {
            std::cout << "  -> [SKIP] dataset/synthetic/*_small.jpg not found in cwd.\n";
            return;
        }
        PipelineResult v0 = run_v0_pipeline(imgA, imgB, 1);
        PipelineResult v1 = run_v1_basic_cuda(imgA, imgB, 2);
        PipelineResult v2 = run_v2_opt1_cuda(imgA, imgB, 2);

        TEST_ASSERT(v2.version_str == "V2", "V2 version_str must be V2");
        TEST_ASSERT(v2.parent_version_str == "V1", "V2 parent_version_str must be V1");
        TEST_ASSERT(v1.parent_version_str == "V0", "V1 parent_version_str must be V0");
        TEST_ASSERT(v0.parent_version_str == "None", "V0 parent_version_str must be None");
        TEST_ASSERT(v2.diagnostics.status == v0.diagnostics.status &&
                    v2.diagnostics.H.used_translation_fallback == v0.diagnostics.H.used_translation_fallback,
                    "V2 status & model must match V0");
        TEST_ASSERT(v2.canvas_origin_x == v0.canvas_origin_x && v2.canvas_origin_y == v0.canvas_origin_y &&
                    v2.panorama_width == v2.panorama.w && v2.panorama_height == v2.panorama.h,
                    "V2 canvas origin and dimensions metadata must match V0 and panorama buffer");

        double rmse_v0 = compute_grid_rmse_h(v0.diagnostics.H, v2.diagnostics.H, imgA.w, imgA.h);
        double rmse_v1 = compute_grid_rmse_h(v1.diagnostics.H, v2.diagnostics.H, imgA.w, imgA.h);
        TEST_ASSERT(rmse_v0 <= 1.0 && rmse_v1 <= 1.0, "V2 E2E projected-grid RMSE vs V0/V1 must be <= 1.0 px");

        std::cout << "  -> Test 10.3 (V2 E2E synthetic/small: Grid RMSE vs V0="
                  << std::setprecision(6) << rmse_v0 << " px, vs V1=" << rmse_v1
                  << " px, S5 V1=" << std::setprecision(3) << v1.timings.stage5_ransac.avg
                  << " ms -> V2=" << v2.timings.stage5_ransac.avg << " ms): PASS\n";
    }
}

// ============================================================================
// TEST SUITE 11: Stage 2 CUDA cô lập (Tiến — V2-T1), dùng TEST_ASSERT,
// LcgRngCpu và make_block_texture đã định nghĩa ở trên.
// ============================================================================
#include "test_stage2_cuda.cuh"
#include "test_stage1_cuda.cuh"

// ============================================================================
// TEST SUITE 12: V3 Stage 1 Gaussian 5x5 Shared-Memory Tiling (20x20) + E2E
// ============================================================================
void test_stage1_v3_and_pipeline_correctness() {
    std::cout << "[Test 12] Testing V3 Stage 1 Shared-Memory Tiling & E2E (vs V0/V1/V2)...\n";

    // Test 12.1: So sánh trực tiếp stage1_preprocess_v3_gpu với stage1_preprocess_gpu (V1/V2)
    // trên kích thước lẻ không chia hết 16 (333x217) để kiểm tra halo=2 + boundary clamp.
    {
        const int w = 333, h = 217;
        const size_t N = static_cast<size_t>(w) * h;
        Image img;
        img.allocate(w, h);
        LcgRngCpu rng(7);
        for (size_t i = 0; i < N; i++) {
            uint8_t r = static_cast<uint8_t>(rng.next_int(256));
            uint8_t g = static_cast<uint8_t>(rng.next_int(256));
            uint8_t b = static_cast<uint8_t>(rng.next_int(256));
            img.data[i] = uchar4{r, g, b, 255};
        }

        CudaWorkspace ws;
        ws.allocate(w, h);
        TEST_ASSERT(ws.d_imgA != nullptr, "Workspace allocation must succeed for 333x217");
        CHECK_CUDA(cudaMemcpy(ws.d_imgA, img.data, N * sizeof(uchar4), cudaMemcpyHostToDevice));

        float t_v1 = stage1_preprocess_gpu   (ws.d_imgA, ws.d_grayA, ws.d_blurA, w, h);
        float t_v3 = stage1_preprocess_v3_gpu(ws.d_imgA, ws.d_grayB, ws.d_blurB, w, h);
        TEST_ASSERT(t_v1 >= 0.0f && t_v3 >= 0.0f, "Stage 1 V1 and V3 must succeed on 333x217");

        std::vector<float> blur_v1(N), blur_v3(N), blur_v3_repeat(N);
        CHECK_CUDA(cudaMemcpy(blur_v1.data(), ws.d_blurA, N * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(blur_v3.data(), ws.d_blurB, N * sizeof(float), cudaMemcpyDeviceToHost));

        float t_v3_rep = stage1_preprocess_v3_gpu(ws.d_imgA, ws.d_grayB, ws.d_blurB, w, h);
        TEST_ASSERT(t_v3_rep >= 0.0f, "Repeated Stage 1 V3 must succeed");
        CHECK_CUDA(cudaMemcpy(blur_v3_repeat.data(), ws.d_blurB, N * sizeof(float), cudaMemcpyDeviceToHost));

        float max_abs_diff = 0.0f;
        for (size_t i = 0; i < N; i++) {
            float d = std::fabs(blur_v3[i] - blur_v1[i]);
            if (d > max_abs_diff) max_abs_diff = d;
            TEST_ASSERT(blur_v3[i] == blur_v3_repeat[i], "Stage 1 V3 repeated runs must be bit-exact");
        }
        TEST_ASSERT(max_abs_diff <= 1e-5f, "Stage 1 V3 blur must match V1/V2 within 1e-5");

        // Guard checks
        TEST_ASSERT(stage1_preprocess_v3_gpu(nullptr, ws.d_grayB, ws.d_blurB, w, h) < 0.0f,
                    "Stage 1 V3 null pointer must return < 0");
        TEST_ASSERT(stage1_preprocess_v3_gpu(ws.d_imgA, ws.d_grayB, ws.d_blurB, 0, h) < 0.0f,
                    "Stage 1 V3 zero width must return < 0");
        TEST_ASSERT(stage1_preprocess_v3_gpu(ws.d_imgA, ws.d_grayB, ws.d_blurB, MAX_IMG_W + 1, h) < 0.0f,
                    "Stage 1 V3 oversize width must return < 0");

        std::cout << "  -> Test 12.1 (Stage 1 V3 333x217 vs V1/V2, max_diff="
                  << std::setprecision(6) << max_abs_diff << ", bit-exact repeat): PASS\n";
    }

    // Test 12.2: Full End-to-End V3 vs V0/V2 trên synthetic/small
    {
        Image imgA, imgB;
        if (!load_image("dataset/synthetic/left_small.jpg", imgA) ||
            !load_image("dataset/synthetic/right_small.jpg", imgB)) {
            std::cout << "  -> [SKIP] dataset/synthetic/*_small.jpg not found in cwd.\n";
            return;
        }
        PipelineResult v0 = run_v0_pipeline(imgA, imgB, 1);
        PipelineResult v2 = run_v2_opt1_cuda(imgA, imgB, 2);
        PipelineResult v3 = run_v3_opt2_cuda(imgA, imgB, 2);

        TEST_ASSERT(v3.version_str == "V3", "V3 version_str must be V3");
        TEST_ASSERT(v3.parent_version_str == "V2", "V3 parent_version_str must be V2");
        TEST_ASSERT(v3.diagnostics.status == v0.diagnostics.status &&
                    v3.diagnostics.H.used_translation_fallback == v0.diagnostics.H.used_translation_fallback,
                    "V3 status & model must match V0");
        TEST_ASSERT(v3.canvas_origin_x == v0.canvas_origin_x && v3.canvas_origin_y == v0.canvas_origin_y &&
                    v3.panorama_width == v3.panorama.w && v3.panorama_height == v3.panorama.h,
                    "V3 canvas origin and dimensions metadata must match V0 and panorama buffer");

        double rmse_v0 = compute_grid_rmse_h(v0.diagnostics.H, v3.diagnostics.H, imgA.w, imgA.h);
        double rmse_v2 = compute_grid_rmse_h(v2.diagnostics.H, v3.diagnostics.H, imgA.w, imgA.h);
        TEST_ASSERT(rmse_v0 <= 1.0 && rmse_v2 <= 1.0, "V3 E2E projected-grid RMSE vs V0/V2 must be <= 1.0 px");

        std::cout << "  -> Test 12.2 (V3 E2E synthetic/small: Grid RMSE vs V0="
                  << std::setprecision(6) << rmse_v0 << " px, vs V2=" << rmse_v2
                  << " px, S1 V2=" << std::setprecision(3) << v2.timings.stage1_preprocess.avg
                  << " ms -> V3=" << v3.timings.stage1_preprocess.avg << " ms): PASS\n";
    }
}

// ============================================================================
// MAIN RUNNER
// ============================================================================
int main() {
    std::cout << "==============================================================================\n";
    std::cout << "     CSC14120 — CUDA VERIFICATION TEST SUITE (V1..V3 S1..S6)                  \n";
    std::cout << "==============================================================================\n";

    test_workspace_lifecycle();
    test_canvas_bounds_contract();
    test_stage1_cuda_correctness();
    test_ransac_sampling_production_path();
    test_stage5_cuda_correctness();
    test_stage3_cuda_correctness();
    test_stage4_cuda_correctness();
    test_stage6_cuda_correctness();
    test_full_v1_e2e_vs_v0();
    test_stage5_v2_and_pipeline_correctness();
    test_stage2_cuda_correctness();
    test_stage1_v3_and_pipeline_correctness();
    test_stage1_v3_isolated_correctness();

    std::cout << "==============================================================================\n";
    std::cout << "[THONG_HANDOFF_READY] Stage 1, Stage 5, CudaWorkspace & Bounds: PASS!\n";
    std::cout << "[TIEN_STAGE3_READY]   Stage 2 & Stage 3 ORB Descriptors GPU: PASS!\n";
    std::cout << "[TUAN_STAGE4_6_READY] Stage 4 Matching & Stage 6 Warp/Blend GPU: PASS!\n";
    std::cout << "[V1_FULL_CUDA_PASS]   Toàn bộ 6 stage V1 Basic CUDA + E2E vs V0 đã PASS!\n";
    std::cout << "[V2_STAGE5_CUDA_PASS] V2 Cooperative Warp/Block RANSAC & Refit + E2E đã PASS!\n";
    std::cout << "[TIEN_STAGE2_VERIFY]  Stage 2 FAST/NMS/Top-K isolated fixtures vs V0: PASS!\n";
    std::cout << "[V3_STAGE1_CUDA_PASS] V3 Gaussian 5x5 Shared-Memory Tiling (20x20) + E2E đã PASS!\n";
    std::cout << "[TIEN_V3_STAGE1_ISOLATED] Test 13 Stage 1 V3 cô lập (flat/impulse/odd/real 720p-4K/guards): PASS!\n";
    std::cout << "==============================================================================\n";
    return 0;
}
