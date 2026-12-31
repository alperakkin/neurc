#ifndef NEURC_MATRIX_H

#define NEURC_MATRIX_H


#include <stdint.h>
#include <stdbool.h>


typedef float m_float;

typedef struct {
    m_float *data; //  col_size * i + j
    uint32_t row_size;
    uint32_t col_size;
    #ifdef NEURC_CUDA_IMPLEMENTATION
    m_float *gpu_data;
    bool on_gpu;
    #endif
} Matrix;


#ifdef NEURC_CUDA_IMPLEMENTATION
#ifdef __cplusplus
extern "C" {
#endif
void *cuda_get_cublas_handle(void);
void cuda_mat_alloc_device(Matrix *m);
void cuda_mat_free(Matrix *m);
void cuda_mat_h2d(Matrix *m);
void cuda_mat_d2h(Matrix *m);
int cuda_sgemm_row_major(
    int M, int N, int K,
    float alpha,
    const float *d_A,
    const float *d_B,
    float beta,
    float *d_C);
int cuda_sgemm_row_major_nt(
    int M, int N, int K,
    float alpha,
    const float *d_A,
    const float *d_B,
    float beta,
    float *d_C);
int cuda_sgemm_row_major_tn(
    int M, int N, int K,
    float alpha,
    const float *d_A,
    const float *d_B,
    float beta,
    float *d_C);
void cuda_mat_invalidate_gpu(Matrix *m);
void cuda_mat_sync_host(Matrix *m);

#ifdef __cplusplus
}
#endif
#endif


Matrix *mat_create(uint32_t rows, uint32_t cols, const m_float* data);

void mat_destroy(Matrix *matrix);
void mat_copy(const Matrix *src, Matrix *dest);

void print_size(char *name, const Matrix *m);
void fill(Matrix *m, m_float val);
void random_fill(Matrix *m, m_float min, m_float max);

m_float get_element(const Matrix *m, uint32_t row, uint32_t col);
void set_element(m_float value, Matrix *m, uint32_t row, uint32_t col);
uint32_t get_size(const Matrix *m);
void assert_matrix_size(const Matrix *m , uint32_t row, uint32_t col);
void assert_matrix_is_allocated(const Matrix *m);
void assert_matrixes_have_identical_shape(const Matrix *a, const Matrix *b);
void assert_matmul_shapes(const Matrix * a, const Matrix *b);
void assert_shape(uint32_t src_size, uint32_t dest_size);

void mat_add(Matrix *a, const Matrix *b);
void mat_sub(Matrix *a, const Matrix *b);
void mat_add_scalar(Matrix *a,  m_float s);
void mat_sub_scalar(Matrix *a,  m_float s);
void mat_multiply_scalar(Matrix *a,  m_float s);
void hadamard(Matrix *a, const Matrix *b);
void matmul_at_b(const Matrix *a, const Matrix *b, Matrix *result);
void matmul_a_bt(const Matrix *a, const Matrix *b, Matrix *result);
void matmul(const Matrix *a, const Matrix *b, Matrix *result);
void transpose(const Matrix *a, Matrix *result);
void map(Matrix *m, m_float (*func)(m_float));
void add_bias(Matrix *m, Matrix *b);
void mat_slice_rows(const Matrix *src, Matrix *dest, uint32_t start_row, uint32_t row_count);
void mat_slice_cols(const Matrix *src, Matrix *dest, uint32_t start_col, uint32_t col_count);
void mat_gather_rows(const Matrix *src, Matrix *dest, const uint32_t *indices, uint32_t count);
void mat_one_hot(const Matrix *labels, Matrix *dest, uint32_t num_classes);
void mat_gather_embed(const Matrix *table, Matrix *dest, const uint32_t *indices, uint32_t count);
void mat_scatter_add_embed(const Matrix *dOut, Matrix *dTable, const uint32_t *indices, uint32_t count);
void mat_mask_causal(Matrix *S);
#endif