// ============================================================================
// CSC14120 - Parallel Programming | Project: Panorama Image Stitching
// File: Công cụ kiểm định V2-T2 — xuất keypoints/matches/H của V0 ra text
// Author: Nguyen Le Tan Tien (23120369)
// External sources: none. Chỉ gọi API công khai của src/v0_sequential.h;
//   không sửa thuật toán. V1/V2 khớp V0 (cùng counts/status/model) trên 15/15
//   cấu hình theo evidence/optimizations/v2p2-20261130-b/correctness/*.json.
//
// Build (từ gốc repo):
//   g++ -O3 -std=c++17 -Isrc -x c++ evidence/reviews/g1_g2_visual_audit/tools/dump_v0_features.cpp src/stb_impl.cpp src/v0_sequential.cpp -o dump_v0_features
// Dùng:
//   ./dump_v0_features <left.jpg> <right.jpg> <out.txt>
// Định dạng out.txt:
//   W H
//   KPA n  / n dòng "x y angle response"
//   KPB n  / n dòng "x y angle response"
//   MATCHES n / n dòng "idx_a idx_b dist"
//   H fallback inliers h0..h8
// ============================================================================

#include "common.h"
#include "stb_impl.h"
#include "v0_sequential.h"

#include <cstdio>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "usage: " << argv[0] << " <left> <right> <out.txt>\n";
        return 2;
    }
    Image A, B;
    if (!load_image(argv[1], A) || !load_image(argv[2], B)) {
        std::cerr << "cannot load input images\n";
        return 2;
    }
    float t = 0.0f;
    GrayImage gA = stage1_preprocess_cpu(A, t);
    GrayImage gB = stage1_preprocess_cpu(B, t);
    std::vector<Keypoint> kA = stage2_fast_nms_topk_cpu(gA, DEFAULT_TOP_K, t);
    std::vector<Keypoint> kB = stage2_fast_nms_topk_cpu(gB, DEFAULT_TOP_K, t);
    std::vector<Descriptor> dA = stage3_orb_descriptors_cpu(gA, kA, t);
    std::vector<Descriptor> dB = stage3_orb_descriptors_cpu(gB, kB, t);
    std::vector<Match> m = stage4_matching_cpu(dA, dB, t);
    Homography H;
    int inliers = 0;
    bool ok = stage5_ransac_homography_cpu(m, kA, kB, H, inliers, t, A.w, A.h);

    FILE* f = std::fopen(argv[3], "w");
    if (!f) return 2;
    std::fprintf(f, "%d %d\n", A.w, A.h);
    std::fprintf(f, "KPA %zu\n", kA.size());
    for (const Keypoint& k : kA) std::fprintf(f, "%.1f %.1f %.6f %.4f\n", k.x, k.y, k.angle, k.response);
    std::fprintf(f, "KPB %zu\n", kB.size());
    for (const Keypoint& k : kB) std::fprintf(f, "%.1f %.1f %.6f %.4f\n", k.x, k.y, k.angle, k.response);
    std::fprintf(f, "MATCHES %zu\n", m.size());
    for (const Match& x : m) std::fprintf(f, "%d %d %d\n", x.idx_a, x.idx_b, x.dist);
    std::fprintf(f, "H %d %d %d", ok ? 1 : 0, H.used_translation_fallback ? 1 : 0, inliers);
    for (int i = 0; i < 9; i++) std::fprintf(f, " %.9g", H.h[i]);
    std::fprintf(f, "\n");
    std::fclose(f);
    return 0;
}
