
/*
===============================================================================
NCU PROFILING GUIDE: MATRIX MULTIPLICATION (SIMPLE vs TILED)
===============================================================================

OBJECTIVE:
Compare:
1. matrixMulSimple()
2. matrixMulTiled()

SIMPLE MATRIX MULTIPLICATION:
- Each thread calculates one output matrix element.
- Reads matrix A and matrix B directly from global memory.
- Multiple threads may access overlapping input data.
- Relies on L1/TEX and L2 cache for data reuse.

TILED MATRIX MULTIPLICATION:
- Divides matrices into smaller tiles.
- Loads matrix tiles into shared memory.
- Reuses loaded data across multiple threads.
- Reduces repeated global memory accesses.
- Uses synchronization through __syncthreads().

TILE_WIDTH = 16

IMPORTANT NCU SECTIONS AND METRICS:

1. GPU Speed Of Light Throughput
   - Duration
   - Compute (SM) Throughput
   - Memory Throughput
   - DRAM Throughput
   - L1/TEX Cache Throughput
   - L2 Cache Throughput
   - SM Active Cycles

   PURPOSE:
   Compare execution time and GPU utilization between simple
   and tiled matrix multiplication.

   EXPECTED:
   Tiled multiplication may achieve better performance through
   improved data reuse and reduced global memory traffic.

2. Memory Workload Analysis
   - Memory Throughput
   - Mem Busy
   - Max Bandwidth
   - L1/TEX Hit Rate
   - L2 Hit Rate
   - Mem Pipes Busy
   - Local Memory Spilling Requests
   - Shared Memory Spilling Requests

   PURPOSE:
   Observe how shared memory tiling changes global memory
   traffic and cache behavior.

   EXPECTED:
   - Tiled kernel may reduce DRAM traffic.
   - Shared memory is used to reuse matrix elements.
   - L1/TEX and L2 cache behavior may differ between kernels.

3. Occupancy
   - Block Limit SM
   - Block Limit Registers
   - Block Limit Shared Mem
   - Block Limit Warps
   - Theoretical Active Warps per SM
   - Theoretical Occupancy
   - Achieved Occupancy
   - Achieved Active Warps Per SM

   PURPOSE:
   Determine whether shared memory allocation affects occupancy.

   IMPORTANT:
   The tiled kernel allocates two shared memory arrays:
   As[TILE_WIDTH][TILE_WIDTH]
   Bs[TILE_WIDTH][TILE_WIDTH]

   For TILE_WIDTH = 16:
   Shared memory allocation = 2 KB per block.

4. Launch Statistics
   - Block Size
   - Grid Size
   - Threads
   - Registers Per Thread
   - Shared Memory Configuration Size
   - Static Shared Memory Per Block
   - Dynamic Shared Memory Per Block
   - Waves Per SM

   PURPOSE:
   Compare launch configurations and resource requirements.

   EXPECTED:
   - Simple kernel does not explicitly allocate shared memory.
   - Tiled kernel requires 2 KB of shared memory per block.
   - Both kernels should use equivalent output coverage.

5. Scheduler Statistics
   - One or More Eligible
   - Issued Warp Per Scheduler
   - No Eligible
   - Active Warps Per Scheduler
   - Eligible Warps Per Scheduler

   PURPOSE:
   Examine whether synchronization and resource usage affect
   warp scheduling and the availability of eligible warps.

6. Compute Workload Analysis
   - Executed Ipc Active
   - Executed Ipc Elapsed
   - Issued Ipc Active
   - Issue Slots Busy
   - SM Busy

   PURPOSE:
   Compare compute pipeline utilization and instruction execution.

   EXPECTED:
   Tiled multiplication may improve overall execution efficiency
   by reducing redundant global memory operations.

7. Warp State Statistics
   - Warp Cycles Per Issued Instruction
   - Warp Cycles Per Executed Instruction
   - Avg. Active Threads Per Warp
   - Avg. Not Predicated Off Threads Per Warp

   PURPOSE:
   Observe warp execution efficiency and the effects of
   synchronization.

8. Instruction Statistics
   - Executed Instructions
   - Issued Instructions
   - Avg. Executed Instructions Per Scheduler
   - Avg. Issued Instructions Per Scheduler

   PURPOSE:
   Compare instruction execution overhead between both kernels.

9. Source Counters
   - Branch Instructions
   - Branch Instructions Ratio
   - Branch Efficiency
   - Avg. Divergent Branches

   PURPOSE:
   Check conditional execution and boundary-related divergence.

EXPECTED OBSERVATIONS:

SIMPLE MATRIX MULTIPLICATION:
- Direct global memory accesses.
- Repeated loading of matrix elements.
- Relies on cache hierarchy for data reuse.
- No explicit shared memory allocation.
- May generate more global memory traffic.

TILED MATRIX MULTIPLICATION:
- Loads matrix tiles into shared memory.
- Reuses loaded matrix elements across threads.
- Reduces repeated global memory accesses.
- Requires shared memory allocation.
- Introduces __syncthreads() synchronization overhead.
- May improve memory efficiency and execution time.
- Shared memory usage can affect occupancy.

PRIMARY METRICS:
1. Duration
2. DRAM Throughput
3. Memory Throughput
4. Compute (SM) Throughput
5. L1/TEX Cache Throughput
6. L2 Hit Rate
7. Static Shared Memory Per Block
8. Block Limit Shared Mem
9. Theoretical Occupancy
10. Achieved Occupancy
11. Registers Per Thread

IMPORTANT EXPERIMENT NOTES:

- Keep matrix dimensions identical.
- Keep input matrices identical.
- Use the same GPU and profiling conditions.
- Compare both kernels individually in NCU.
- Keep TILE_WIDTH fixed at 16.
- Use equivalent launch configurations.
- Check Duration to determine actual performance improvement.

IMPORTANT CODE OBSERVATIONS:

1. The tiled kernel uses width/TILE_WIDTH.
   This assumes width is divisible by TILE_WIDTH.

2. The tiled kernel does not perform boundary checks while
   loading tiles into shared memory.

3. For non-multiple matrix dimensions, add appropriate boundary
   checks and zero-padding when loading shared memory.

4. The simple kernel supports boundary checks for output elements.

5. Both kernels must produce equivalent output matrices before
   comparing performance.

===============================================================================
*/

#include<stdio.h>
#include<cuda.h>

__global__ void matrixMulSimple(float* A, float* B, float* C, int width) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if(col < width && row < width) {
        float value = 0;
        for (int k = 0; k < width; ++k) {
            value += A[row * width + k] * B[k * width + col];
        }
        C[row * width + col] = value;
    }
}

#define TILE_WIDTH 16

__global__ void matrixMulTiled(float* A, float* B, float* C, int width) {
    __shared__ float As[TILE_WIDTH][TILE_WIDTH];
    __shared__ float Bs[TILE_WIDTH][TILE_WIDTH];

    int bx = blockIdx.x, by = blockIdx.y;
    int tx = threadIdx.x, ty = threadIdx.y;
    int Row = by * blockDim.y + ty;
    int Col = bx * blockDim.x + tx;

    float value = 0;
    for (int m = 0; m < width/TILE_WIDTH; ++m) {
        As[ty][tx] = A[Row*width + (m*TILE_WIDTH + tx)];
        Bs[ty][tx] = B[(m*TILE_WIDTH + ty)*width + Col];
        __syncthreads();

        for (int k = 0; k < TILE_WIDTH; ++k) {
            value += As[ty][k] * Bs[k][tx];
        }
        __syncthreads();
    }

    if(Row < width && Col < width) {
        C[Row*width + Col] = value;
    }
}