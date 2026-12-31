#include "matrix.h"
#include "errors.h"
#include <cublas_v2.h>
#include <cuda_runtime.h>

static cublasHandle_t g_cublas_handle = nullptr;


static cudaEvent_t g_ev_start = nullptr;
static cudaEvent_t g_ev_stop  = nullptr;
static double g_prof_alloc_ms = 0.0;
static double g_prof_h2d_ms   = 0.0;
static double g_prof_sgemm_ms = 0.0;
static double g_prof_free_ms  = 0.0;
static int    g_prof_calls    = 0;

static void prof_ensure_events(void) {
    if (!g_ev_start) cudaEventCreate(&g_ev_start);
    if (!g_ev_stop)  cudaEventCreate(&g_ev_stop);
}

static float prof_elapsed_ms(void) {
    float ms = 0.0f;
    cudaEventSynchronize(g_ev_stop);
    cudaEventElapsedTime(&ms, g_ev_start, g_ev_stop);
    return ms;
}

extern "C" {

void *cuda_get_cublas_handle(void) {
    if (g_cublas_handle == nullptr) {
        cublasHandle_t h = nullptr;
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
            return nullptr;
        }
        g_cublas_handle = h;
    }
    return (void *)g_cublas_handle;
}

int cuda_sgemm_row_major(
    int M, int N, int K,
    float alpha,
    const float *d_A,
    const float *d_B,
    float beta,
    float *d_C)
{
    cublasHandle_t handle = (cublasHandle_t)cuda_get_cublas_handle();
    if (!handle) return -1;
    
    cublasStatus_t st = cublasSgemm(
        handle,
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        N, M, K,
        &alpha,
        d_B, N,
        d_A, K,
        &beta,
        d_C, N);
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : -1;
}

int cuda_sgemm_row_major_nt(
    int M, int N, int K,
    float alpha,
    const float *d_A,
    const float *d_B,
    float beta,
    float *d_C)
{
    cublasHandle_t handle = (cublasHandle_t)cuda_get_cublas_handle();
    if (!handle) return -1;
    
    // Row-major C (M x N) = A (M x K) * B^T (K x N)
    // Col-major: C^T (N x M) = B (K x N)^T * A^T (K x M)^N
    cublasStatus_t st = cublasSgemm(
        handle,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        N, M, K,
        &alpha,
        d_B, K,
        d_A, K,
        &beta,
        d_C, N);
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : -1;
}

int cuda_sgemm_row_major_tn(
    int M, int N, int K,
    float alpha,
    const float *d_A,
    const float *d_B,
    float beta,
    float *d_C)
{
    cublasHandle_t handle = (cublasHandle_t)cuda_get_cublas_handle();
    if (!handle) return -1;
    
    // Row-major C (M x N) = A^T (M x K) * B (K x N)
    // Col-major: C^T (N x M) = B^T (N x K)^N * A (M x K)^T
    cublasStatus_t st = cublasSgemm(
        handle,
        CUBLAS_OP_N,
        CUBLAS_OP_T,
        N, M, K,
        &alpha,
        d_B, N,
        d_A, K,
        &beta,
        d_C, N);
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : -1;
}

void cuda_mat_alloc_device(Matrix *m)
{
    if (!m) return;
    size_t bytes = (size_t)m->row_size * (size_t)m->col_size * sizeof(m_float);
    if (bytes == 0) return;
    if (m->gpu_data == nullptr) {
        cudaError_t err = cudaMalloc(&m->gpu_data, bytes);
        if (err != cudaSuccess) {
            panic("cudaMalloc failed for Matrix", NEURC_CUDA_ERROR);
        }
        m->on_gpu = false;
    }
}

void cuda_mat_free(Matrix *m)
{
    if (!m) return;
    if (m->gpu_data) cudaFree(m->gpu_data);
    m->gpu_data = nullptr;
    m->on_gpu = false;
}

void cuda_mat_h2d(Matrix *m)
{
    if (!m || m->data == nullptr) panic("Matrix is not allocated for CUDA device", NEURC_ALLOC_ERROR);
    if (m->col_size == 0 || m->row_size == 0) return;
    if (m->on_gpu && m->gpu_data != nullptr) return;
    if (!m->gpu_data) cuda_mat_alloc_device(m);
    size_t bytes = (size_t)m->row_size * (size_t)m->col_size * sizeof(m_float);
    cudaError_t err = cudaMemcpy(m->gpu_data, m->data, bytes, cudaMemcpyHostToDevice);
    if (err) panic("Memory could not be copied to CUDA", NEURC_CUDA_ERROR);
    m->on_gpu = true;
}

void cuda_mat_d2h(Matrix *m)
{
    if (!m) return;
    if (m->data == nullptr || m->gpu_data == nullptr) return;
    if (m->col_size == 0 || m->row_size == 0) return;
    size_t bytes = (size_t)m->row_size * (size_t)m->col_size * sizeof(m_float);
    cudaError_t err = cudaMemcpy(m->data, m->gpu_data, bytes, cudaMemcpyDeviceToHost);
    if (err) panic("CUDA memory could not be copied to Matrix", NEURC_CUDA_ERROR);
   
}

void cuda_mat_invalidate_gpu(Matrix *m)
{
    if (!m) return;
    m->on_gpu = false;
}

void cuda_mat_sync_host(Matrix *m)
{
    if (!m) return;
    if (m->gpu_data != nullptr && m->on_gpu) {
        cuda_mat_d2h(m);
    }
}

} 