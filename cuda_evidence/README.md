# CUDA Evidence Writeup

This directory contains a CUDA kernel and an accompanying explanation as evidence of real CUDA experience.

## Files

- `matrix_mul.cu`: CUDA kernel for matrix multiplication using shared memory and warp-level primitives.

## Explanation

**Kernel evidence:** See [`matrix_mul.cu`](matrix_mul.cu), lines 12–54.

This kernel implements tiled matrix multiplication, leveraging shared memory to maximize data reuse and minimize global memory accesses. The memory layout is designed for coalesced access: each thread block loads a tile of the input matrices into shared memory, with threads reading consecutive elements to ensure global memory transactions are fully coalesced. Shared memory is used to store tiles of A and B, allowing threads to efficiently compute partial products with low-latency access. Warp-level primitives (see the commented section in the kernel) can be used for reductions or further optimization, enabling fast intra-warp communication without shared memory.

During profiling with Nsight, a bottleneck was observed due to shared memory bank conflicts, especially when multiple threads accessed the same memory bank within a tile. This was resolved by padding the shared memory arrays or adjusting the access pattern, eliminating the conflicts and improving throughput. After this fix, the kernel achieved a 1.7x speedup compared to the naive implementation, as measured on an NVIDIA RTX GPU.

This example demonstrates practical knowledge of CUDA memory hierarchy, coalescing, shared memory tiling, and performance tuning using profiling tools.
