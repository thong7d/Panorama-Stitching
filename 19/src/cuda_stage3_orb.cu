// ============================================================================
// CSC14120 - Lập trình song song
// Đồ án: Ghép ảnh Panorama
// Module: Stage 3 CUDA Kernel — ORB Descriptor 256-bit (Oriented BRIEF), V1
// Phụ trách & Tác giả chính: Nguyen Le Tan Tien (23120369)
// Nhóm tác giả: Pham Minh Thong (23120364), Nguyen Le Tan Tien (23120369), Dao Quoc Tuan (23120392)
// External sources: Bảng 256 cặp kiểm tra là OpenCV bit_pattern_31_
//   (modules/features2d/src/orb.cpp, BSD-3-Clause), dùng lại qua mảng host
//   ORB_PATTERN_PAIRS của V0 (xem THIRD_PARTY_NOTICES.md). Thuật toán theo
//   Rublee et al., "ORB: an efficient alternative to SIFT or SURF", ICCV 2011
//   (intensity centroid của Rosin 1999). Intrinsics __fmul_rn/__fadd_rn theo
//   CUDA C++ Programming Guide. Kernel là mã gốc, port 1:1 từ V0
//   (v0_sequential.cpp, compute_orientation_cpu + stage3_orb_descriptors_cpu).
// Hỗ trợ AI: Claude (Anthropic) hỗ trợ soạn kernel và test; nhóm review.
// ============================================================================
//
// Ánh xạ thread (Plan v4 Mục 18.3 K3): 1 thread / keypoint, block 128 thread.
// Mỗi thread:
//   1. Tính góc θ bằng intensity centroid trên patch tròn bán kính 15.
//   2. Với 256 cặp (p, q) trong constant memory: xoay theo θ, cộng tọa độ
//      keypoint, LÀM TRÒN TỔNG rồi clamp vào ảnh, so sánh I(p) < I(q).
//   3. Ghi descriptor vào d_desc[i] — cùng index với keypoint i (không reorder).
//
// Quy tắc số học để khớp bit V0 (V0 build bằng g++ -O3 x86-64, không FMA):
//   - Mọi phép nhân/cộng float dùng __fmul_rn/__fadd_rn/__fsub_rn để NVCC
//     không gộp thành FMA (FMA làm tròn một lần, khác kết quả V0).
//   - Tổng m10/m01 tích lũy cùng thứ tự vòng lặp với V0 (dy ngoài, dx trong).
//   - atan2/cos/sin: V0 gọi bản float của glibc (sai số < 1 ulp). atan2f/cosf
//     của CUDA sai số tới 2 ulp, nên ở đây tính bằng double rồi làm tròn về
//     float — cho kết quả làm tròn đúng, gần với glibc nhất. Chỉ 3 lời gọi
//     double/keypoint nên chi phí không đáng kể trên T4.
//   - roundf() của CUDA làm tròn half-way ra xa số 0, giống std::round
//     (không phải round-to-nearest-even như rintf/__float2int_rn).
// ============================================================================

#include "cuda_pipeline.cuh"
#include <iostream>

namespace {

constexpr int ORB_PATCH_RADIUS = 15;   // Bán kính patch intensity centroid (V0)
constexpr int ORB_NUM_BITS     = 256;
constexpr int S3_BLOCK         = 128;

// 256 cặp × 2 điểm = 512 int2, upload một lần từ ORB_PATTERN_PAIRS của V0.
// Mọi thread trong warp cùng đọc một phần tử → constant cache broadcast.
__constant__ int2 c_orb_pattern[ORB_NUM_BITS * 2];

bool g_pattern_uploaded = false;

// Upload pattern lên constant memory (gọi một lần, NGOÀI vùng đo cudaEvent).
bool ensure_pattern_uploaded() {
    if (g_pattern_uploaded) return true;
    static_assert(sizeof(ORB_PATTERN_PAIRS) == sizeof(int2) * ORB_NUM_BITS * 2,
                  "ORB_PATTERN_PAIRS phải có đúng 256 cặp int2");
    cudaError_t err = cudaMemcpyToSymbol(c_orb_pattern, ORB_PATTERN_PAIRS,
                                         sizeof(ORB_PATTERN_PAIRS));
    if (err != cudaSuccess) {
        std::cerr << "[Lỗi Stage 3] Upload ORB pattern thất bại: "
                  << cudaGetErrorString(err) << "\n";
        return false;
    }
    g_pattern_uploaded = true;
    return true;
}

__device__ __forceinline__ int clamp_int(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

// Góc định hướng intensity centroid — khớp compute_orientation_cpu (V0).
__device__ float orientation_centroid(const float* __restrict__ img,
                                      float kx, float ky, int w, int h) {
    const int cx = static_cast<int>(roundf(kx));
    const int cy = static_cast<int>(roundf(ky));
    const int R  = ORB_PATCH_RADIUS;
    const int R2 = R * R;

    float m10 = 0.0f, m01 = 0.0f;
    for (int dy = -R; dy <= R; dy++) {
        const int py = cy + dy;
        if (py < 0 || py >= h) continue;
        const int dy2 = dy * dy;
        for (int dx = -R; dx <= R; dx++) {
            if (dx * dx + dy2 > R2) continue;
            const int px = cx + dx;
            if (px < 0 || px >= w) continue;
            const float I = img[py * w + px];
            m10 = __fadd_rn(m10, __fmul_rn(static_cast<float>(dx), I));
            m01 = __fadd_rn(m01, __fmul_rn(static_cast<float>(dy), I));
        }
    }
    return static_cast<float>(atan2(static_cast<double>(m01), static_cast<double>(m10)));
}

// Một điểm mẫu: round(kp + offset_xoay) rồi clamp — KHÔNG round(offset) trước.
__device__ __forceinline__ float sample_rotated(const float* __restrict__ img,
                                                int2 p, float kx, float ky,
                                                float cos_t, float sin_t,
                                                int w, int h) {
    const float fx = static_cast<float>(p.x);
    const float fy = static_cast<float>(p.y);
    const float rx = __fsub_rn(__fmul_rn(fx, cos_t), __fmul_rn(fy, sin_t));
    const float ry = __fadd_rn(__fmul_rn(fx, sin_t), __fmul_rn(fy, cos_t));
    const int sx = clamp_int(static_cast<int>(roundf(__fadd_rn(kx, rx))), 0, w - 1);
    const int sy = clamp_int(static_cast<int>(roundf(__fadd_rn(ky, ry))), 0, h - 1);
    return img[sy * w + sx];
}

__global__ void kernel_orb_descriptors(const float*    __restrict__ d_blur,
                                       const Keypoint* __restrict__ d_kp,
                                       int n_kp,
                                       Descriptor*     __restrict__ d_desc,
                                       int w, int h) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_kp) return;

    const float kx = d_kp[i].x;
    const float ky = d_kp[i].y;
    const float theta = orientation_centroid(d_blur, kx, ky, w, h);
    const float cos_t = static_cast<float>(cos(static_cast<double>(theta)));
    const float sin_t = static_cast<float>(sin(static_cast<double>(theta)));

    uint32_t words[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) words[k] = 0u;

    for (int bit = 0; bit < ORB_NUM_BITS; bit++) {
        const float vp = sample_rotated(d_blur, c_orb_pattern[2 * bit],     kx, ky, cos_t, sin_t, w, h);
        const float vq = sample_rotated(d_blur, c_orb_pattern[2 * bit + 1], kx, ky, cos_t, sin_t, w, h);
        if (vp < vq) words[bit >> 5] |= (1u << (bit & 31));
    }

    #pragma unroll
    for (int k = 0; k < 8; k++) d_desc[i].words[k] = words[k];
}

} // namespace

// ============================================================================
// Wrapper Stage 3 (contract trong cuda_pipeline.cuh, tien/README.md Mục 2).
// - n_kp == 0: hợp lệ, không launch kernel, trả 0 ms.
// - Tham số sai (null, n_kp ngoài [0, MAX_DESCRIPTORS], kích thước ảnh ≤ 0)
//   hoặc lỗi kernel: trả -1.0f để orchestrator đánh dấu FAILURE.
// - Ownership: d_desc do CudaWorkspace cấp phát; chỉ ghi phần tử [0, n_kp).
// - Đồng bộ: hàm chờ event stop trên `stream`, output sẵn sàng khi trả về.
// ============================================================================
float stage3_orb_descriptors_gpu(const float*    d_blur,
                                 const Keypoint* d_kp,
                                 int             n_kp,
                                 Descriptor*     d_desc,
                                 int w, int h,
                                 cudaStream_t stream) {
    if (n_kp < 0 || n_kp > MAX_DESCRIPTORS || w <= 0 || h <= 0) {
        std::cerr << "[Lỗi Stage 3] Tham số không hợp lệ: n_kp=" << n_kp
                  << " w=" << w << " h=" << h << "\n";
        return -1.0f;
    }
    if (n_kp == 0) return 0.0f;
    if (d_blur == nullptr || d_kp == nullptr || d_desc == nullptr) {
        std::cerr << "[Lỗi Stage 3] Con trỏ device null\n";
        return -1.0f;
    }
    if (!ensure_pattern_uploaded()) return -1.0f;

    GpuTimer timer;
    timer.Start(stream);
    const int grid = (n_kp + S3_BLOCK - 1) / S3_BLOCK;
    kernel_orb_descriptors<<<grid, S3_BLOCK, 0, stream>>>(d_blur, d_kp, n_kp, d_desc, w, h);
    cudaError_t launch_err = cudaGetLastError();
    float ms = timer.Stop(stream);
    if (launch_err != cudaSuccess) {
        std::cerr << "[Lỗi Stage 3] Kernel launch thất bại: "
                  << cudaGetErrorString(launch_err) << "\n";
        return -1.0f;
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));
    return ms;
}
