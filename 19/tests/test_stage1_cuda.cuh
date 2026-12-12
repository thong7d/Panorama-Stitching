// ============================================================================
// CSC14120 - Lập trình song song
// Đồ án: Ghép ảnh Panorama
// Module: Test Suite 13 — Kiểm thử cô lập Stage 1 V3 GPU (Gaussian 5x5 shared-memory tiling 20x20)
// Nhóm tác giả: Pham Minh Thong (23120364), Nguyen Le Tan Tien (23120369), Dao Quoc Tuan (23120392)
// Phụ trách file: Nguyen Le Tan Tien (23120369) — Task V3-T1 (project_plan.md Mục 26.3)
// External sources: Logic kiểm thử gốc của nhóm; tham chiếu V0 stage1_preprocess_cpu
//   và V1 stage1_preprocess_gpu trong repo. Không sao chép mã từ nguồn ngoài.
//
// Cách dùng: file này được #include từ tests/test_cuda.cu SAU khi đã định nghĩa
//   TEST_ASSERT, LcgRngCpu. Không biên dịch độc lập.
//
// Phạm vi: chỉ kiểm thử stage1_preprocess_v3_gpu (không sửa kernel). So sánh với
//   V1 (stage1_preprocess_gpu, kernel global-memory) và V0 (stage1_preprocess_cpu).
// Hợp đồng (project_plan.md Mục 26.2): halo = 2, boundary clamp, blur V3 khớp V1/V2
//   trong 1e-5; lặp lại phải bit-exact; blur V3 khớp V0 trong 1e-3 (float, khác thứ tự cộng).
// ============================================================================

#pragma once

#include <vector>
#include <cmath>
#include <cstdint>

// Gaussian 5x5 đúng hằng số của GPU (giống Test 3) — dùng cho đáp án giải tích.
static const float S1V3_GAUSS[25] = {
    0.003765f, 0.015019f, 0.023792f, 0.015019f, 0.003765f,
    0.015019f, 0.059912f, 0.094907f, 0.059912f, 0.015019f,
    0.023792f, 0.094907f, 0.150342f, 0.094907f, 0.023792f,
    0.015019f, 0.059912f, 0.094907f, 0.059912f, 0.015019f,
    0.003765f, 0.015019f, 0.023792f, 0.015019f, 0.003765f
};

// Chạy V1, V3 GPU và V0 CPU trên cùng một ảnh RGB.
// Kết quả: blur float của từng bản (đã copy về host). Lỗi → TEST_ASSERT thoát chương trình.
static void s1v3_run_all(CudaWorkspace& ws, const std::vector<uchar4>& rgb, int w, int h,
                         std::vector<float>& blur_v1, std::vector<float>& blur_v3,
                         std::vector<float>& blur_v0) {
    const size_t N = static_cast<size_t>(w) * h;
    TEST_ASSERT(N <= static_cast<size_t>(ws.img_w) * ws.img_h, "Ảnh test phải vừa workspace đã cấp phát");

    CHECK_CUDA(cudaMemcpy(ws.d_imgA, rgb.data(), N * sizeof(uchar4), cudaMemcpyHostToDevice));

    float t1 = stage1_preprocess_gpu   (ws.d_imgA, ws.d_grayA, ws.d_blurA, w, h);
    float t3 = stage1_preprocess_v3_gpu(ws.d_imgA, ws.d_grayB, ws.d_blurB, w, h);
    TEST_ASSERT(t1 >= 0.0f && t3 >= 0.0f, "Stage 1 V1 và V3 phải chạy thành công");

    blur_v1.assign(N, 0.0f);
    blur_v3.assign(N, 0.0f);
    CHECK_CUDA(cudaMemcpy(blur_v1.data(), ws.d_blurA, N * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(blur_v3.data(), ws.d_blurB, N * sizeof(float), cudaMemcpyDeviceToHost));

    Image img;
    img.allocate(w, h);
    for (size_t i = 0; i < N; i++) img.data[i] = rgb[i];
    float t0 = 0.0f;
    GrayImage g0 = stage1_preprocess_cpu(img, t0);
    TEST_ASSERT(g0.data != nullptr, "V0 stage1 CPU phải trả buffer hợp lệ");
    blur_v0.assign(g0.data, g0.data + N);
}

static float s1v3_max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    TEST_ASSERT(a.size() == b.size(), "Hai buffer so sánh phải cùng kích thước");
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); i++) {
        float d = std::fabs(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

// ============================================================================
// Test 13.1: Ảnh phẳng 0 / 128 / 255 — blur phải bằng tổng tích chập giải tích.
// ============================================================================
static void s1v3_test_flat(CudaWorkspace& ws) {
    const int levels[3] = {0, 128, 255};
    for (int v : levels) {
        const int w = 64, h = 48;
        const size_t N = static_cast<size_t>(w) * h;
        std::vector<uchar4> rgb(N, make_uchar4(v, v, v, 255));

        std::vector<float> b1, b3, b0;
        s1v3_run_all(ws, rgb, w, h, b1, b3, b0);

        float expected = 0.0f;
        for (int k = 0; k < 25; k++) expected += static_cast<float>(v) * S1V3_GAUSS[k];
        for (size_t i = 0; i < N; i++) {
            TEST_ASSERT(std::fabs(b3[i] - expected) < 1e-3f,
                        "Stage 1 V3 flat blur phải khớp tổng tích chập giải tích");
        }
        TEST_ASSERT(s1v3_max_abs_diff(b3, b1) <= 1e-5f, "Flat: V3 phải khớp V1 trong 1e-5");
    }
    std::cout << "  -> Test 13.1 (Flat 0/128/255 vs analytical sum, V3 vs V1): PASS\n";
}

// ============================================================================
// Test 13.2: Xung đơn 255 tại tâm, 4 góc, cạnh trái/phải/trên/dưới — kiểm halo 2 & clamp.
// Mỗi vị trí kiểm V3 vs V1 (bit-exact tới 1e-5) và V3 vs V0 CPU (1e-3).
// ============================================================================
static void s1v3_test_impulse_positions(CudaWorkspace& ws) {
    const int w = 25, h = 25;
    const size_t N = static_cast<size_t>(w) * h;
    const int positions[][2] = {
        {12, 12},                 // tâm
        {0, 0}, {w - 1, 0}, {0, h - 1}, {w - 1, h - 1},   // 4 góc
        {0, 12}, {w - 1, 12}, {12, 0}, {12, h - 1},       // 4 cạnh giữa
        {1, 1}, {w - 2, h - 2}                            // trong vùng halo 2 của góc
    };
    for (const auto& p : positions) {
        std::vector<uchar4> rgb(N, make_uchar4(0, 0, 0, 255));
        rgb[static_cast<size_t>(p[1]) * w + p[0]] = make_uchar4(255, 255, 255, 255);

        std::vector<float> b1, b3, b0;
        s1v3_run_all(ws, rgb, w, h, b1, b3, b0);

        TEST_ASSERT(s1v3_max_abs_diff(b3, b1) <= 1e-5f, "Impulse: V3 phải khớp V1 trong 1e-5");
        TEST_ASSERT(s1v3_max_abs_diff(b3, b0) <= 1e-3f, "Impulse: V3 phải khớp V0 CPU trong 1e-3");
    }
    std::cout << "  -> Test 13.2 (Impulse tại tâm/góc/cạnh/halo, halo 2 + clamp): PASS\n";
}

// ============================================================================
// Test 13.3: Kích thước lẻ không chia hết 16 — 15x15, 17x17, 333x217.
// LCG RGB ngẫu nhiên; V3 vs V1 (1e-5), V3 vs V0 (1e-3), lặp lại bit-exact.
// ============================================================================
static void s1v3_test_odd_sizes(CudaWorkspace& ws) {
    const int sizes[][2] = {{15, 15}, {17, 17}, {333, 217}};
    for (const auto& s : sizes) {
        const int w = s[0], h = s[1];
        const size_t N = static_cast<size_t>(w) * h;
        LcgRngCpu rng(static_cast<uint32_t>(w * 1000 + h));
        std::vector<uchar4> rgb(N);
        for (size_t i = 0; i < N; i++) {
            rgb[i] = make_uchar4(static_cast<uint8_t>(rng.next_int(256)),
                                 static_cast<uint8_t>(rng.next_int(256)),
                                 static_cast<uint8_t>(rng.next_int(256)), 255);
        }

        std::vector<float> b1, b3, b0;
        s1v3_run_all(ws, rgb, w, h, b1, b3, b0);
        TEST_ASSERT(s1v3_max_abs_diff(b3, b1) <= 1e-5f, "Odd size: V3 phải khớp V1 trong 1e-5");
        TEST_ASSERT(s1v3_max_abs_diff(b3, b0) <= 1e-3f, "Odd size: V3 phải khớp V0 CPU trong 1e-3");

        // Lặp lại: kết quả phải bit-exact.
        std::vector<float> b3_repeat(N, 0.0f);
        TEST_ASSERT(stage1_preprocess_v3_gpu(ws.d_imgA, ws.d_grayB, ws.d_blurB, w, h) >= 0.0f,
                    "Repeated Stage 1 V3 phải thành công");
        CHECK_CUDA(cudaMemcpy(b3_repeat.data(), ws.d_blurB, N * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < N; i++) {
            TEST_ASSERT(b3[i] == b3_repeat[i], "Stage 1 V3 lặp lại phải bit-exact");
        }
    }
    std::cout << "  -> Test 13.3 (Odd sizes 15x15, 17x17, 333x217; V3 vs V1/V0; repeat bit-exact): PASS\n";
}

// ============================================================================
// Test 13.4: Ảnh thật 720p và 4K (dataset/site2_outdoor/left_{small,large}.jpg,
// đã track trong git). Chạy ./test_cuda từ thư mục gốc repo.
// ============================================================================
static void s1v3_test_large_sizes(CudaWorkspace& ws) {
    const char* paths[2] = {"dataset/site2_outdoor/left_small.jpg",
                            "dataset/site2_outdoor/left_large.jpg"};
    for (const char* path : paths) {
        Image img;
        if (!load_image(path, img)) {
            std::cout << "  -> [SKIP] " << path << " not found in cwd.\n";
            continue;
        }
        const int w = img.w, h = img.h;
        const size_t N = static_cast<size_t>(w) * h;
        std::vector<uchar4> rgb(img.data, img.data + N);

        std::vector<float> b1, b3, b0;
        s1v3_run_all(ws, rgb, w, h, b1, b3, b0);
        const float d_v1 = s1v3_max_abs_diff(b3, b1);
        const float d_v0 = s1v3_max_abs_diff(b3, b0);
        TEST_ASSERT(d_v1 <= 1e-5f, "Large size: V3 phải khớp V1 trong 1e-5");
        TEST_ASSERT(d_v0 <= 1e-3f, "Large size: V3 phải khớp V0 CPU trong 1e-3");

        std::cout << "  -> Test 13.4 (" << w << "x" << h << ": max_diff V3-V1=" << d_v1
                  << ", V3-V0=" << d_v0 << "): PASS\n";
    }
}

// ============================================================================
// Test 13.5: Guard tham số không hợp lệ phải trả < 0.
// ============================================================================
static void s1v3_test_guards(CudaWorkspace& ws) {
    const int w = 16, h = 16;
    TEST_ASSERT(stage1_preprocess_v3_gpu(nullptr, ws.d_grayB, ws.d_blurB, w, h) < 0.0f,
                "Stage 1 V3 null input phải trả < 0");
    TEST_ASSERT(stage1_preprocess_v3_gpu(ws.d_imgA, ws.d_grayB, ws.d_blurB, 0, h) < 0.0f,
                "Stage 1 V3 width = 0 phải trả < 0");
    TEST_ASSERT(stage1_preprocess_v3_gpu(ws.d_imgA, ws.d_grayB, ws.d_blurB, w, -1) < 0.0f,
                "Stage 1 V3 height < 0 phải trả < 0");
    TEST_ASSERT(stage1_preprocess_v3_gpu(ws.d_imgA, ws.d_grayB, ws.d_blurB, MAX_IMG_W + 1, h) < 0.0f,
                "Stage 1 V3 width vượt MAX phải trả < 0");
    std::cout << "  -> Test 13.5 (Guard: null, width/height <= 0, vượt MAX): PASS\n";
}

// ============================================================================
// Entry point của Suite 13 — được gọi từ main() trong tests/test_cuda.cu.
// ============================================================================
void test_stage1_v3_isolated_correctness() {
    std::cout << "[Test 13] Testing V3 Stage 1 isolated (flat, impulse, odd sizes, 720p/4K, guards)...\n";

    CudaWorkspace ws;
    ws.allocate(MAX_IMG_W, MAX_IMG_H);
    TEST_ASSERT(ws.d_imgA != nullptr && ws.d_blurB != nullptr, "Workspace phải cấp phát được cho kích thước tối đa");

    s1v3_test_flat(ws);
    s1v3_test_impulse_positions(ws);
    s1v3_test_odd_sizes(ws);
    s1v3_test_large_sizes(ws);
    s1v3_test_guards(ws);
}
