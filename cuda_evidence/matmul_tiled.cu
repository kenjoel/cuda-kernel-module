/*
 * Matrix Multiplication with Shared Memory Tiling
 * Demonstrates memory coalescing, shared memory optimization, and warp-level primitives.
 *
 * Key concepts illustrated:
 *   - Shared memory tiling to reduce global memory bandwidth
 *   - Coalesced memory access patterns for GPU efficiency
 *   - Warp shuffle for intra-warp reductions (demonstrated in reduction kernel)
 *   - Proper CUDA error handling
 *
 * Security relevance: GPU memory hierarchies are central to AI training workloads.
 * Understanding these primitives is prerequisite to threat modeling attacks on
 * AI infrastructure (e.g., side-channel timing attacks, weight extraction via
 * shared-memory contention, and rowhammer-style faults on HBM).
 *
 * Limitation: Assumes N is a multiple of TILE_SIZE. See boundary-safe variant notes below.
 */

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define TILE_SIZE 32

/* ------------------------------------------------------------------
 * Macro: CHECK_CUDA
 * Wraps every CUDA API call. On failure, prints file/line and exits.
 * In production AI infrastructure this would log to a structured
 * telemetry system rather than stderr.
 * ------------------------------------------------------------------ */
#define CHECK_CUDA(call)                                                        \
    do {                                                                        \
        cudaError_t err = (call);                                               \
        if (err != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error at %s:%d — %s\n",                     \
                    __FILE__, __LINE__, cudaGetErrorString(err));               \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)


/* ------------------------------------------------------------------
 Kernel: matmul_tiled
 
Computes C = A * B for square N×N matrices using shared memory tiling.
Each thread block loads a TILE_SIZE×TILE_SIZE sub-tile of A and B
    into shared memory, accumulates the partial dot product, then moves
    to the next tile along the K dimension.

 * Memory access pattern:
 *   - tile_A load: row fixed, col = t*TILE_SIZE + threadIdx.x → coalesced
 *   - tile_B load: col fixed, row = t*TILE_SIZE + threadIdx.y → coalesced
 
 * Precondition: N must be a multiple of TILE_SIZE.
 * For arbitrary N, add boundary guards:
 *   tile_A[...] = (col_a < N && row < N) ? A[...] : 0.0f;
 * ------------------------------------------------------------------ */
__global__ void matmul_tiled(const float* __restrict__ A,
                              const float* __restrict__ B,
                              float* __restrict__       C,
                              int N)
{
    __shared__ float tile_A[TILE_SIZE][TILE_SIZE];
    __shared__ float tile_B[TILE_SIZE][TILE_SIZE];

    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;

    float acc = 0.0f;

    int num_tiles = N / TILE_SIZE;
    for (int t = 0; t < num_tiles; ++t) {

        /* Coalesced loads: consecutive threads in a warp access consecutive
         * memory addresses, maximising memory transaction efficiency.       */
        tile_A[threadIdx.y][threadIdx.x] = A[row * N + t * TILE_SIZE + threadIdx.x];
        tile_B[threadIdx.y][threadIdx.x] = B[(t * TILE_SIZE + threadIdx.y) * N + col];

        /* Barrier: ensure all threads have finished loading before any
         * thread begins the compute phase for this tile.                    */
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE_SIZE; ++k) {
            acc += tile_A[threadIdx.y][k] * tile_B[k][threadIdx.x];
        }

        /* Barrier: ensure all threads finish computing before the next
         * iteration overwrites shared memory.                               */
        __syncthreads();
    }

    C[row * N + col] = acc;
}


/* ------------------------------------------------------------------
 * Kernel: warp_reduce_demo
 *
 * Demonstrates warp shuffle reduction — a primitive relevant to
 * understanding intra-warp communication in transformer attention
 * and softmax implementations.
 *
 * __shfl_down_sync propagates values between lanes without shared
 * memory, reducing latency for intra-warp reductions from ~20 cycles
 * (shared memory) to ~2 cycles (register file).
 *
 * Lane 0 of each warp holds the sum of all 32 lanes after this runs.
 * ------------------------------------------------------------------ */
__global__ void warp_reduce_demo(const float* __restrict__ in,
                                 float*       __restrict__ out,
                                 int N)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float val = (idx < N) ? in[idx] : 0.0f;

    /* Tree reduction across 32 lanes using warp shuffle. */
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }

    /* Only lane 0 of each warp writes the result. */
    if ((threadIdx.x & 31) == 0) {
        out[blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32] = val;
    }
}


/* ------------------------------------------------------------------
 * Reference: matmul_host
 *
 * Naive CPU triple-loop implementation. Used to validate GPU output.
 * O(N^3) — only suitable for correctness checking at small N.
 * ------------------------------------------------------------------ */
static void matmul_host(const float* A, const float* B, float* C, int N)
{
    for (int row = 0; row < N; ++row) {
        for (int col = 0; col < N; ++col) {
            float acc = 0.0f;
            for (int k = 0; k < N; ++k) {
                acc += A[row * N + k] * B[k * N + col];
            }
            C[row * N + col] = acc;
        }
    }
}


/* ------------------------------------------------------------------
 * Helper: verify_result
 *
 * Compares GPU and CPU outputs element-wise with a floating-point
 * tolerance. Returns the number of mismatches found.
 * ------------------------------------------------------------------ */
static int verify_result(const float* gpu, const float* cpu, int N, float tol)
{
    int mismatches = 0;
    for (int i = 0; i < N * N; ++i) {
        if (fabsf(gpu[i] - cpu[i]) > tol) {
            if (mismatches < 5) {  /* Print first few for diagnosis */
                fprintf(stderr, "Mismatch at [%d]: GPU=%.6f CPU=%.6f\n",
                        i, gpu[i], cpu[i]);
            }
            mismatches++;
        }
    }
    return mismatches;
}


/* ------------------------------------------------------------------
 * main
 * ------------------------------------------------------------------ */
int main(void)
{
    /* --- Configuration --- */
    const int   N   = 1024;          /* Must be a multiple of TILE_SIZE (32) */
    const float TOL = 1e-3f;         /* Tolerance for float32 comparison     */
    const int   N_VERIFY = 128;      /* Use smaller matrix for CPU reference */
    size_t bytes     = (size_t)N * N * sizeof(float);
    size_t v_bytes   = (size_t)N_VERIFY * N_VERIFY * sizeof(float);

    /* --- Print device info --- */
    {
        int dev;
        cudaDeviceProp prop;
        CHECK_CUDA(cudaGetDevice(&dev));
        CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
        printf("Device: %s  |  SM count: %d  |  Shared mem/block: %zu KB\n",
               prop.name, prop.multiProcessorCount,
               prop.sharedMemPerBlock / 1024);
    }

    /* --- Allocate host memory --- */
    float *h_A  = (float*)malloc(bytes);
    float *h_B  = (float*)malloc(bytes);
    float *h_C  = (float*)malloc(bytes);   /* GPU result  */
    float *h_Cv = (float*)malloc(v_bytes); /* CPU reference for small matrix */
    float *h_Av = (float*)malloc(v_bytes);
    float *h_Bv = (float*)malloc(v_bytes);

    if (!h_A || !h_B || !h_C || !h_Cv || !h_Av || !h_Bv) {
        fprintf(stderr, "Host allocation failed\n");
        return EXIT_FAILURE;
    }

    /* --- Initialise full matrices (all 1s → each C[i][j] == N) --- */
    for (int i = 0; i < N * N; ++i) {
        h_A[i] = 1.0f;
        h_B[i] = 1.0f;
    }

    /* --- Initialise small verification matrices with random values --- */
    srand(42);
    for (int i = 0; i < N_VERIFY * N_VERIFY; ++i) {
        h_Av[i] = (float)rand() / RAND_MAX;
        h_Bv[i] = (float)rand() / RAND_MAX;
    }

    /* --- Allocate device memory --- */
    float *d_A, *d_B, *d_C;
    CHECK_CUDA(cudaMalloc(&d_A, bytes));
    CHECK_CUDA(cudaMalloc(&d_B, bytes));
    CHECK_CUDA(cudaMalloc(&d_C, bytes));

    /* --- Copy host → device --- */
    CHECK_CUDA(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));

    /* --- Launch tiled matmul kernel --- */
    dim3 block(TILE_SIZE, TILE_SIZE);
    dim3 grid(N / TILE_SIZE, N / TILE_SIZE);
    matmul_tiled<<<grid, block>>>(d_A, d_B, d_C, N);
    CHECK_CUDA(cudaGetLastError());           /* Catch launch errors    */
    CHECK_CUDA(cudaDeviceSynchronize());      /* Wait for completion    */

    /* --- Copy result device → host --- */
    CHECK_CUDA(cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost));

    /* --- Sanity check on full matrix (all-ones case) --- */
    printf("C[0]   = %.1f  (expected %.1f)\n", h_C[0],   (float)N);
    printf("C[N-1] = %.1f  (expected %.1f)\n", h_C[N*N-1], (float)N);

    /* --- Correctness verification against CPU reference (small matrix) --- */
    {
        float *d_Av, *d_Bv, *d_Cv;
        CHECK_CUDA(cudaMalloc(&d_Av, v_bytes));
        CHECK_CUDA(cudaMalloc(&d_Bv, v_bytes));
        CHECK_CUDA(cudaMalloc(&d_Cv, v_bytes));
        CHECK_CUDA(cudaMemcpy(d_Av, h_Av, v_bytes, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_Bv, h_Bv, v_bytes, cudaMemcpyHostToDevice));

        dim3 vblock(TILE_SIZE, TILE_SIZE);
        dim3 vgrid(N_VERIFY / TILE_SIZE, N_VERIFY / TILE_SIZE);
        matmul_tiled<<<vgrid, vblock>>>(d_Av, d_Bv, d_Cv, N_VERIFY);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(h_Cv, d_Cv, v_bytes, cudaMemcpyDeviceToHost));

        /* CPU reference */
        float *cpu_ref = (float*)malloc(v_bytes);
        matmul_host(h_Av, h_Bv, cpu_ref, N_VERIFY);

        int bad = verify_result(h_Cv, cpu_ref, N_VERIFY, TOL);
        printf("Verification (%dx%d random matrix): %s  (%d mismatches)\n",
               N_VERIFY, N_VERIFY, bad == 0 ? "PASS" : "FAIL", bad);

        free(cpu_ref);
        CHECK_CUDA(cudaFree(d_Av));
        CHECK_CUDA(cudaFree(d_Bv));
        CHECK_CUDA(cudaFree(d_Cv));
    }

    /* --- Cleanup --- */
    CHECK_CUDA(cudaFree(d_A));
    CHECK_CUDA(cudaFree(d_B));
    CHECK_CUDA(cudaFree(d_C));
    free(h_A); free(h_B); free(h_C);
    free(h_Av); free(h_Bv); free(h_Cv);

    return EXIT_SUCCESS;
}
