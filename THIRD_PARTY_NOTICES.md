# Third-Party Notices and Algorithm References

Project implementation written by Group 19 (CSC14120 — Parallel Programming):

- Pham Minh Thong — 23120364
- Nguyen Le Tan Tien — 23120369
- Dao Quoc Tuan — 23120392

## Incorporated Third-Party Code and Data

1. **OpenCV ORB sampling pattern (`bit_pattern_31_`)**
   - The 256-entry `bit_pattern_31_` coordinate table in `src/v0_sequential.cpp` (uploaded to `__constant__` memory in `src/cuda_stage3_orb.cu`) and `scripts/orb_pattern_data.py` is adapted from OpenCV's `modules/features2d/src/orb.cpp`.
   - Source: https://github.com/opencv/opencv/blob/4.x/modules/features2d/src/orb.cpp
   - License: BSD-3-Clause (https://github.com/opencv/opencv/blob/4.x/LICENSE)

2. **stb single-header image I/O**
   - `src/stb_image.h` and `src/stb_image_write.h` are unmodified vendored libraries by Sean Barrett and contributors.
   - Source: https://github.com/nothings/stb
   - License: Public Domain or MIT, at the user's choice, as stated upstream.

No other third-party source code was copied into the repository. NVIDIA CUDA Runtime, CUB (`cub::DeviceRadixSort`), NumPy, Pillow, OpenCV-Python (for reference validation only), Matplotlib, and `nbformat` are build/runtime dependencies invoked through their documented APIs.

## Algorithm and Textbook References

- S. K. Nayar, "Image Stitching," *First Principles of Computer Vision* Monograph FPCV-2-4, Columbia University, 2025. https://fpcv.cs.columbia.edu/
- R. Szeliski, *Computer Vision: Algorithms and Applications*, 2nd ed., Springer, 2022. https://szeliski.org/Book/
- E. Rosten and T. Drummond, "Machine Learning for High-Speed Corner Detection," in *Proc. ECCV*, 2006. https://doi.org/10.1007/11744023_34
- E. Rublee, V. Rabaud, K. Konolige, and G. Bradski, "ORB: An Efficient Alternative to SIFT or SURF," in *Proc. ICCV*, 2011. https://doi.org/10.1109/ICCV.2011.6126544
- D. G. Lowe, "Distinctive Image Features from Scale-Invariant Keypoints," *International Journal of Computer Vision*, vol. 60, no. 2, pp. 91–110, 2004. https://doi.org/10.1023/B:VISI.0000029664.99615.94
- M. A. Fischler and R. C. Bolles, "Random Sample Consensus: A Paradigm for Model Fitting with Applications to Image Analysis and Automated Cartography," *Communications of the ACM*, vol. 24, no. 6, pp. 381–395, 1981. https://doi.org/10.1145/358669.358692
- R. Hartley and A. Zisserman, *Multiple View Geometry in Computer Vision*, 2nd ed., Cambridge University Press, 2004.
- Z. Wang, A. C. Bovik, H. R. Sheikh, and E. P. Simoncelli, "Image Quality Assessment: From Error Visibility to Structural Similarity," *IEEE Transactions on Image Processing*, vol. 13, no. 4, pp. 600–612, 2004.
- NVIDIA Corporation, *CUDA C++ Programming Guide*, *CUDA Best Practices Guide*, *Nsight Systems User Guide*, and *Nsight Compute CLI User Guide*. https://docs.nvidia.com/cuda/

These publications inform the algorithm design and performance analysis; they are not sources of copied implementation code.
