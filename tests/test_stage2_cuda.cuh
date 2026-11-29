// ============================================================================
// CSC14120 - Lập trình song song
// Đồ án: Ghép ảnh Panorama
// Module: Test Suite 11 — Kiểm thử cô lập Stage 2 GPU (FAST-9 + 3×3 NMS + Top-K)
// Nhóm tác giả: Pham Minh Thong (23120364), Nguyen Le Tan Tien (23120369), Dao Quoc Tuan (23120392)
// Phụ trách file: Nguyen Le Tan Tien (23120369) — Task V2-T1 (project_plan.md Mục 25.4, 25.8)
// External sources: Logic kiểm thử gốc của nhóm; fixture dựa trên định nghĩa
//   FAST-9 (Rosten & Drummond, 2006) và tham chiếu V0 stage2_fast_nms_topk_cpu.
//   Không sao chép mã từ nguồn ngoài.
//
// Cách dùng: file này được #include từ tests/test_cuda.cu SAU khi đã định nghĩa
//   TEST_ASSERT, LcgRngCpu và make_block_texture. Không biên dịch độc lập.
//
// Phạm vi: chỉ kiểm thử stage2_fast_nms_topk_gpu (không sửa kernel). Ảnh đầu vào
//   được nạp trực tiếp vào d_blurA để cô lập Stage 2 khỏi Stage 1 (trừ 11.6).
// Hợp đồng đối chiếu (project_plan.md Mục 3): FAST_THRESH = 20, BORDER_MARGIN = 20,
//   NMS 3×3 strict, thứ tự Top-K (response DESC, linear_index ASC).
// ============================================================================

#pragma once

#include <climits>

// Response FAST của một chấm đơn cường độ v trên nền phẳng cường độ bg:
// cả 16 điểm vòng tròn lệch |v - bg| > ngưỡng → score = 16 · (|v - bg| - thresh).
static float s2_dot_response(float v, float bg) {
    return 16.0f * (std::fabs(v - bg) - FAST_THRESH);
}

// Chạy Stage 2 GPU trên ảnh blur cho trước (nạp thẳng vào ws.d_blurA).
// Trả về keypoints Top-K, số candidates sau NMS và (tùy chọn) response map.
static void s2_run_gpu(CudaWorkspace& ws, const std::vector<float>& img, int w, int h, int K,
                       std::vector<Keypoint>& out_kps, int& out_ncand,
                       std::vector<float>* out_resp = nullptr) {
    const size_t N = (size_t)w * h;
    TEST_ASSERT(N <= (size_t)ws.img_w * ws.img_h, "Ảnh test phải vừa workspace đã cấp phát");

    ws.reset_counters();
    CHECK_CUDA(cudaMemcpy(ws.d_blurA, img.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    float ms = stage2_fast_nms_topk_gpu(ws.d_blurA, ws.d_respA, ws.d_candA, ws.d_ncandA,
                                        ws.d_kpA, ws.d_nkpA, ws.d_sort_keysA, ws.d_sort_valsA,
                                        ws.d_sort_tmp, ws.sort_tmp_bytes, w, h, K);
    TEST_ASSERT(ms >= 0.0f, "Stage 2 GPU phải trả elapsed >= 0");

    int nkp = -1;
    out_ncand = -1;
    CHECK_CUDA(cudaMemcpy(&nkp, ws.d_nkpA, sizeof(int), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&out_ncand, ws.d_ncandA, sizeof(int), cudaMemcpyDeviceToHost));
    TEST_ASSERT(nkp >= 0 && nkp <= K, "Số keypoint GPU phải nằm trong [0, K]");

    out_kps.assign(nkp, Keypoint{});
    if (nkp > 0) {
        CHECK_CUDA(cudaMemcpy(out_kps.data(), ws.d_kpA, nkp * sizeof(Keypoint),
                              cudaMemcpyDeviceToHost));
    }
    if (out_resp) {
        out_resp->assign(N, -1.0f);
        CHECK_CUDA(cudaMemcpy(out_resp->data(), ws.d_respA, N * sizeof(float),
                              cudaMemcpyDeviceToHost));
    }
}

// Chạy V0 CPU trên cùng ảnh. K = INT_MAX → trả toàn bộ candidates sau NMS (đã sort).
static std::vector<Keypoint> s2_run_cpu(const std::vector<float>& img, int w, int h, int K) {
    GrayImage g(w, h);
    std::copy(img.begin(), img.end(), g.data);
    float t_cpu = 0.0f;
    return stage2_fast_nms_topk_cpu(g, K, t_cpu);
}

// So khớp 1:1 tuyệt đối (x, y, angle, response bit-exact). Trả số phần tử lệch.
static int s2_count_mismatch(const std::vector<Keypoint>& gpu, const std::vector<Keypoint>& ref,
                             const char* label) {
    if (gpu.size() != ref.size()) {
        std::cerr << "  [MISMATCH " << label << "] số keypoint GPU=" << gpu.size()
                  << " khác tham chiếu=" << ref.size() << "\n";
        return static_cast<int>(std::max(gpu.size(), ref.size()));
    }
    int bad = 0;
    for (size_t i = 0; i < gpu.size(); i++) {
        const Keypoint& a = gpu[i];
        const Keypoint& b = ref[i];
        if (a.x != b.x || a.y != b.y || a.angle != b.angle || a.response != b.response) {
            if (bad < 5) {
                std::cerr << "  [MISMATCH " << label << "] kp " << i << ": GPU (" << a.x << ", "
                          << a.y << ", r=" << a.response << ") vs ref (" << b.x << ", " << b.y
                          << ", r=" << b.response << ")\n";
            }
            bad++;
        }
    }
    return bad;
}

// Kiểm tra bất biến nội tại của output GPU: nằm trong vùng biên hợp lệ,
// response > 0, thứ tự (response DESC, linear_index ASC) nghiêm ngặt, không trùng.
static void s2_check_invariants(const std::vector<Keypoint>& kps, int w, int h, const char* label) {
    for (size_t i = 0; i < kps.size(); i++) {
        const Keypoint& k = kps[i];
        const int x = static_cast<int>(k.x), y = static_cast<int>(k.y);
        TEST_ASSERT(k.x == static_cast<float>(x) && k.y == static_cast<float>(y),
                    std::string("Tọa độ keypoint phải nguyên: ") + label);
        TEST_ASSERT(x >= BORDER_MARGIN && x < w - BORDER_MARGIN &&
                    y >= BORDER_MARGIN && y < h - BORDER_MARGIN,
                    std::string("Keypoint phải nằm ngoài biên 20 px: ") + label);
        TEST_ASSERT(k.response > 0.0f, std::string("Response phải > 0: ") + label);
        TEST_ASSERT(k.angle == 0.0f, std::string("Stage 2 phải để angle = 0: ") + label);
        if (i > 0) {
            const Keypoint& p = kps[i - 1];
            const int li_p = static_cast<int>(p.y) * w + static_cast<int>(p.x);
            const int li_k = y * w + x;
            const bool ordered = (p.response > k.response) ||
                                 (p.response == k.response && li_p < li_k);
            TEST_ASSERT(ordered, std::string("Sai thứ tự (response DESC, linear_index ASC): ") + label);
        }
    }
}

// ============================================================================
// TEST SUITE 11: Stage 2 CUDA Correctness (Tiến phụ trách — V2-T1, Mục 25.8)
// ============================================================================
void test_stage2_cuda_correctness() {
    std::cout << "[Test 11] Testing Stage 2 CUDA FAST-9 + NMS + Top-K (isolated vs V0)...\n";

    // Một workspace 1280×720 dùng chung cho mọi fixture (ảnh nhỏ hơn vẫn vừa buffer).
    CudaWorkspace ws;
    ws.allocate(1280, 720);

    // ------------------------------------------------------------------------
    // 11.1 Ảnh phẳng → 0 candidate, 0 keypoint, response map toàn 0
    // ------------------------------------------------------------------------
    {
        const int w = 128, h = 96;
        const float levels[] = { 0.0f, 128.0f, 255.0f };
        for (float v : levels) {
            std::vector<float> img((size_t)w * h, v);
            std::vector<Keypoint> kps;
            std::vector<float> resp;
            int ncand = -1;
            s2_run_gpu(ws, img, w, h, DEFAULT_TOP_K, kps, ncand, &resp);
            TEST_ASSERT(ncand == 0, "Ảnh phẳng phải có 0 candidate");
            TEST_ASSERT(kps.empty(), "Ảnh phẳng phải có 0 keypoint");
            TEST_ASSERT(std::all_of(resp.begin(), resp.end(), [](float r) { return r == 0.0f; }),
                        "Ảnh phẳng phải có response map toàn 0");
            TEST_ASSERT(s2_run_cpu(img, w, h, INT_MAX).empty(), "V0 trên ảnh phẳng phải trả 0 kp");
        }
        std::cout << "  -> 11.1 (Flat images 0/128/255: 0 cand, 0 kp, resp = 0): PASS\n";
    }

    // ------------------------------------------------------------------------
    // 11.2 Góc đơn biết trước: một chấm sáng (nền 0) và một chấm tối (nền 255)
    //   Chỉ tâm chấm là FAST corner (16/16 điểm vòng tròn lệch 255 > ngưỡng),
    //   response = 16·(255 − 20) = 3760. Pixel lân cận có tối đa 1 điểm lệch
    //   trên vòng tròn nên không phải corner.
    // ------------------------------------------------------------------------
    {
        const int w = 128, h = 96, x0 = 61, y0 = 47;
        struct Case { float bg, dot; const char* name; };
        const Case cases[] = { { 0.0f, 255.0f, "bright dot" }, { 255.0f, 0.0f, "dark dot" } };
        for (const Case& c : cases) {
            std::vector<float> img((size_t)w * h, c.bg);
            img[(size_t)y0 * w + x0] = c.dot;
            std::vector<Keypoint> kps;
            std::vector<float> resp;
            int ncand = -1;
            s2_run_gpu(ws, img, w, h, DEFAULT_TOP_K, kps, ncand, &resp);

            const float expect_r = s2_dot_response(c.dot, c.bg);
            TEST_ASSERT(expect_r == 3760.0f, "Response kỳ vọng phải là 3760");
            TEST_ASSERT(ncand == 1, std::string("Góc đơn phải có đúng 1 candidate: ") + c.name);
            TEST_ASSERT(kps.size() == 1, std::string("Góc đơn phải có đúng 1 keypoint: ") + c.name);
            TEST_ASSERT(kps[0].x == (float)x0 && kps[0].y == (float)y0,
                        std::string("Keypoint phải nằm đúng tâm chấm: ") + c.name);
            TEST_ASSERT(kps[0].response == expect_r,
                        std::string("Response phải đúng 3760: ") + c.name);

            int nonzero = 0;
            for (float r : resp) nonzero += (r != 0.0f);
            TEST_ASSERT(nonzero == 1 && resp[(size_t)y0 * w + x0] == expect_r,
                        std::string("Response map chỉ được khác 0 tại tâm chấm: ") + c.name);
            TEST_ASSERT(s2_count_mismatch(kps, s2_run_cpu(img, w, h, INT_MAX), c.name) == 0,
                        std::string("Góc đơn phải khớp V0: ") + c.name);
        }
        std::cout << "  -> 11.2 (Single bright/dark corner at (61,47), r = 3760, vs V0): PASS\n";
    }

    // ------------------------------------------------------------------------
    // 11.3 Biên 20 px: chấm tại 20 và w−21 / h−21 được giữ; tại 19 và w−20 / h−20 bị loại
    //   Các chấm cách nhau > 6 px nên vòng tròn bán kính 3 không chạm chấm khác.
    // ------------------------------------------------------------------------
    {
        const int w = 128, h = 96;
        const int inside[][2]  = { { 20, 40 }, { w - 21, 50 }, { 60, 20 }, { 70, h - 21 } };
        const int outside[][2] = { { 19, 60 }, { w - 20, 30 }, { 50, 19 }, { 80, h - 20 } };
        std::vector<float> img((size_t)w * h, 0.0f);
        for (auto& p : inside)  img[(size_t)p[1] * w + p[0]] = 255.0f;
        for (auto& p : outside) img[(size_t)p[1] * w + p[0]] = 255.0f;

        std::vector<Keypoint> kps;
        int ncand = -1;
        s2_run_gpu(ws, img, w, h, DEFAULT_TOP_K, kps, ncand);

        // Cùng response 3760 → thứ tự theo linear_index tăng dần:
        // (60,20)=2620 < (20,40)=5140 < (107,50)=6507 < (70,75)=9670
        const int expect[][2] = { { 60, 20 }, { 20, 40 }, { w - 21, 50 }, { 70, h - 21 } };
        TEST_ASSERT(ncand == 4, "Biên 20 px: phải có đúng 4 candidate hợp lệ");
        TEST_ASSERT(kps.size() == 4, "Biên 20 px: phải có đúng 4 keypoint");
        for (int i = 0; i < 4; i++) {
            TEST_ASSERT(kps[i].x == (float)expect[i][0] && kps[i].y == (float)expect[i][1],
                        "Biên 20 px: sai vị trí hoặc thứ tự keypoint");
            TEST_ASSERT(kps[i].response == 3760.0f, "Biên 20 px: response phải là 3760");
        }
        s2_check_invariants(kps, w, h, "11.3 border");
        TEST_ASSERT(s2_count_mismatch(kps, s2_run_cpu(img, w, h, INT_MAX), "11.3 border") == 0,
                    "Biên 20 px phải khớp V0");
        std::cout << "  -> 11.3 (Border margin 20 px: keep 20 & w-21, drop 19 & w-20, vs V0): PASS\n";
    }

    // ------------------------------------------------------------------------
    // 11.4 Tie-break (response DESC, linear_index ASC) với K < số candidate
    //   Lưới 14×10 chấm cách 8 px, cường độ {100, 150, 200} → 3 mức response
    //   {1280, 2080, 2880}, mỗi mức có nhiều phần tử bằng nhau tuyệt đối.
    //   Danh sách kỳ vọng dựng giải tích, độc lập với V0; sau đó đối chiếu V0.
    // ------------------------------------------------------------------------
    {
        const int w = 160, h = 120;
        std::vector<float> img((size_t)w * h, 0.0f);
        std::vector<Keypoint> all;
        for (int j = 0; j < 10; j++) {
            for (int i = 0; i < 14; i++) {
                const int x = 24 + 8 * i, y = 24 + 8 * j;
                const float v = 100.0f + 50.0f * static_cast<float>((i + j) % 3);
                img[(size_t)y * w + x] = v;
                Keypoint kp{};
                kp.x = (float)x; kp.y = (float)y; kp.angle = 0.0f;
                kp.response = s2_dot_response(v, 0.0f);
                all.push_back(kp);
            }
        }
        std::stable_sort(all.begin(), all.end(), [w](const Keypoint& a, const Keypoint& b) {
            if (a.response != b.response) return a.response > b.response;
            return (int)a.y * w + (int)a.x < (int)b.y * w + (int)b.x;
        });

        const int Ks[] = { 1, 37, 47, 140, DEFAULT_TOP_K };
        for (int K : Ks) {
            std::vector<Keypoint> kps;
            int ncand = -1;
            s2_run_gpu(ws, img, w, h, K, kps, ncand);
            TEST_ASSERT(ncand == 140, "Lưới tie-break phải có đúng 140 candidate");
            std::vector<Keypoint> expect(all.begin(), all.begin() + std::min(K, (int)all.size()));
            s2_check_invariants(kps, w, h, "11.4 tie-break");
            TEST_ASSERT(s2_count_mismatch(kps, expect, "11.4 analytic") == 0,
                        "Top-K phải khớp danh sách kỳ vọng giải tích");
            TEST_ASSERT(s2_count_mismatch(kps, s2_run_cpu(img, w, h, K), "11.4 vs V0") == 0,
                        "Top-K tie-break phải khớp V0");
        }
        std::cout << "  -> 11.4 (Tie-break grid 140 cand, K = 1/37/47/140/2000, analytic + V0): PASS\n";
    }

    // ------------------------------------------------------------------------
    // 11.5 Ảnh texture kích thước lẻ 333×217 (không chia hết block 256):
    //   số candidate GPU = V0, Top-K khớp 1:1 với K = 2000 và K = 50 (bị cắt).
    // ------------------------------------------------------------------------
    {
        const int w = 333, h = 217;
        std::vector<float> img = make_block_texture(w, h, 4242u);
        const std::vector<Keypoint> cpu_all = s2_run_cpu(img, w, h, INT_MAX);
        TEST_ASSERT(cpu_all.size() > 50, "Fixture texture phải có > 50 candidate để thử cắt K");

        const int Ks[] = { DEFAULT_TOP_K, 50 };
        for (int K : Ks) {
            std::vector<Keypoint> kps;
            int ncand = -1;
            s2_run_gpu(ws, img, w, h, K, kps, ncand);
            TEST_ASSERT(ncand == (int)cpu_all.size(), "Số candidate sau NMS phải bằng V0");
            s2_check_invariants(kps, w, h, "11.5 odd-size");
            TEST_ASSERT(s2_count_mismatch(kps, s2_run_cpu(img, w, h, K), "11.5 odd-size") == 0,
                        "Top-K ảnh kích thước lẻ phải khớp V0 1:1");
        }
        std::cout << "  -> 11.5 (Odd size 333x217: n_cand = " << cpu_all.size()
                  << " = V0, Top-K 2000 & 50 match 1:1): PASS\n";
    }

    // ------------------------------------------------------------------------
    // 11.6 Chuỗi thật S1 → S2 trên 1280×720, lặp 3 lần:
    //   khớp V0 1:1 trên cùng ảnh blur, n_cand = V0, và tất định bit-exact giữa các lần.
    // ------------------------------------------------------------------------
    {
        const int w = 1280, h = 720;
        const size_t N = (size_t)w * h;
        std::vector<float> tex = make_block_texture(w, h, 777u);
        std::vector<uchar4> rgb(N);
        for (size_t i = 0; i < N; i++) {
            const uint8_t v = static_cast<uint8_t>(tex[i]);
            rgb[i] = make_uchar4(v, static_cast<uint8_t>(255 - v), static_cast<uint8_t>(v / 3), 255);
        }

        std::vector<Keypoint> first;
        int first_ncand = -1;
        for (int run = 0; run < 3; run++) {
            ws.reset_counters();
            CHECK_CUDA(cudaMemcpy(ws.d_imgA, rgb.data(), N * sizeof(uchar4), cudaMemcpyHostToDevice));
            TEST_ASSERT(stage1_preprocess_gpu(ws.d_imgA, ws.d_grayA, ws.d_blurA, w, h) >= 0.0f,
                        "S1 phải thành công");
            std::vector<float> blur(N);
            CHECK_CUDA(cudaMemcpy(blur.data(), ws.d_blurA, N * sizeof(float), cudaMemcpyDeviceToHost));

            std::vector<Keypoint> kps;
            int ncand = -1;
            s2_run_gpu(ws, blur, w, h, DEFAULT_TOP_K, kps, ncand);
            s2_check_invariants(kps, w, h, "11.6 S1->S2");

            if (run == 0) {
                const std::vector<Keypoint> cpu_all = s2_run_cpu(blur, w, h, INT_MAX);
                TEST_ASSERT(ncand == (int)cpu_all.size(), "S1->S2: số candidate phải bằng V0");
                TEST_ASSERT(ncand > DEFAULT_TOP_K, "S1->S2: fixture phải có > K candidate");
                TEST_ASSERT((int)kps.size() == DEFAULT_TOP_K, "S1->S2: phải trả đủ K keypoint");
                TEST_ASSERT(s2_count_mismatch(kps, s2_run_cpu(blur, w, h, DEFAULT_TOP_K),
                                              "11.6 S1->S2") == 0,
                            "S1->S2: Top-K phải khớp V0 1:1");
                first = kps;
                first_ncand = ncand;
                std::cout << "  -> 11.6 S1->S2 1280x720: n_cand = " << ncand << " = V0, "
                          << kps.size() << "/" << DEFAULT_TOP_K << " kp match V0 1:1\n";
            } else {
                TEST_ASSERT(ncand == first_ncand, "S2 phải tất định số candidate qua các lần chạy");
                TEST_ASSERT(s2_count_mismatch(kps, first, "11.6 determinism") == 0,
                            "S2 phải tất định bit-exact qua các lần chạy");
            }
        }
        std::cout << "  -> 11.6 (S1->S2 real chain, 3 repeated runs bit-exact): PASS\n";
    }
}
