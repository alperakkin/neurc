#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <cblas.h>
#include "errors.h"
#include "matrix.h"


void print_size(char* name, const Matrix *m)
{
    if(m == NULL) return;
    printf("%s Shape: (%u, %u)\n", name, m->row_size, m->col_size);
}
Matrix *mat_create(uint32_t rows, uint32_t cols,const m_float *data)
{

    if(rows==0 || cols==0) panic("Create Matrix", NEURC_INCORRECT_SHAPE); 
    if ((uint64_t)rows * cols > UINT32_MAX) panic("Create Matrix", NEURC_INCORRECT_SIZE);
       
    Matrix *matrix = calloc(1, sizeof(Matrix));
    if (matrix == NULL) panic("Create Matrix:", NEURC_ALLOC_ERROR);
      
    
    matrix->col_size = cols;
    matrix->row_size = rows;
    matrix->data = calloc((size_t)cols * rows, sizeof(m_float));
    if(!matrix->data) panic("Matrix data could not be assigned", NEURC_ALLOC_ERROR);
    if (data != NULL) memcpy(matrix->data, data, sizeof(m_float)*get_size(matrix));
    
    
    return matrix;

}

void mat_copy(const Matrix *src, Matrix *dest)
{
    assert_matrix_is_allocated(src);
    if(dest == NULL) panic("Copy Matrix", NEURC_ALLOC_ERROR);
    assert_matrixes_have_identical_shape(src, dest);
    #ifdef NEURC_CUDA_IMPLEMENTATION
        cuda_mat_sync_host((Matrix *)src);
    #endif
    memcpy(dest->data, src->data, sizeof(m_float)*src->col_size*src->row_size);
    #ifdef NEURC_CUDA_IMPLEMENTATION
        cuda_mat_invalidate_gpu(dest);
    #endif
  

}

void fill(Matrix *m, m_float val)
{
    assert_matrix_is_allocated(m);
    for(uint32_t index=0; index < get_size(m); index++)
        m->data[index] = val;
    #ifdef NEURC_CUDA_IMPLEMENTATION
        cuda_mat_invalidate_gpu(m);
    #endif
    
}
void random_fill(Matrix *m, m_float min, m_float max)
{
    assert_matrix_is_allocated(m);
    for(uint32_t index=0; index < get_size(m); index++){

    

        m_float rand_val = (m_float)rand() / (double)RAND_MAX;
        rand_val = min + (max - min) * rand_val;
       
        m->data[index] = rand_val;
    }
    #ifdef NEURC_CUDA_IMPLEMENTATION
        cuda_mat_invalidate_gpu(m);
    #endif
    

}

void mat_destroy(Matrix *m)
{
    if(m == NULL)  return;

    #ifdef NEURC_CUDA_IMPLEMENTATION
    cuda_mat_free(m);
    #endif

    free(m->data);
    free(m);



}

void mat_print(const Matrix *m)
{
      if(m == NULL)  return;
      #ifdef NEURC_CUDA_IMPLEMENTATION
        cuda_mat_sync_host((Matrix *)m);
      #endif

      printf("Shape: (%ux%u)\n", m->row_size, m->col_size);
      printf("--------------------------------------------\n");
      printf("[\n");
      for(uint32_t row=0; row<m->row_size; row++){
        for(uint32_t col=0; col<m->col_size; col++){
            printf("\t%f", m->data[m->col_size * row + col]);
        }
        printf("\n");
      }
      printf("]\n");

}

void assert_matrix_is_allocated(const Matrix *m)
{
    if(m == NULL) panic("Assert Matrix Allocated", NEURC_ALLOC_ERROR);
}

void assert_matrixes_have_identical_shape(const Matrix *a, const Matrix *b)
{
    if (a->col_size != b->col_size || a->row_size != b->row_size) panic("Assert Matrix Has Identical Shape", NEURC_INCORRECT_SHAPE);
}

void assert_matmul_shapes(const Matrix * a, const Matrix *b)
{
    if (a->col_size != b->row_size) panic("Assert Matrix Matmul Shape", NEURC_MATMUL_NOT_MATCHED);
}

void assert_matrix_size(const Matrix *m , uint32_t row, uint32_t col)
{
    if (m->col_size != col || m->row_size != row) panic("Assert Matrix Size", NEURC_INCORRECT_SIZE);
}
uint32_t get_size(const Matrix *m)
{
    assert_matrix_is_allocated(m);

    return m->col_size * m->row_size;
}

m_float get_element(const Matrix *m, uint32_t row, uint32_t col)
{
    assert_matrix_is_allocated(m);
    if(row >= m->row_size || col >= m->col_size)panic("Get Matrix Element", NEURC_INCORRECT_SHAPE);

    #ifdef NEURC_CUDA_IMPLEMENTATION
        cuda_mat_sync_host((Matrix *)m);
    #endif
    return m->data[m->col_size * row + col];

}
void set_element(m_float value, Matrix *m, uint32_t row, uint32_t col)
{
    assert_matrix_is_allocated(m);
    if(row >= m->row_size || col >= m->col_size) panic("Set Matrix Element", NEURC_INCORRECT_SHAPE);
    
    #ifdef NEURC_CUDA_IMPLEMENTATION
        cuda_mat_sync_host((Matrix *)m);
    #endif
    
    m->data[row * m->col_size + col] = value;

    #ifdef NEURC_CUDA_IMPLEMENTATION
        cuda_mat_invalidate_gpu(m);
    #endif

}
void mat_add(Matrix *a, const Matrix *b)
{
    assert_matrix_is_allocated(a);
    assert_matrix_is_allocated(b);
    assert_matrixes_have_identical_shape(a, b);
    #ifdef NEURC_CUDA_IMPLEMENTATION
        cuda_mat_sync_host((Matrix *)a);
        cuda_mat_sync_host((Matrix *)b);
    #endif
    for(uint32_t index=0; index < get_size(a); index++)
    {
        a->data[index] += b->data[index];
    }
    #ifdef NEURC_CUDA_IMPLEMENTATION
        cuda_mat_invalidate_gpu(a);
    #endif

}


void mat_sub(Matrix *a, const Matrix *b)
{
    assert_matrix_is_allocated(a);
    assert_matrix_is_allocated(b);
    assert_matrixes_have_identical_shape(a, b);
    #ifdef NEURC_CUDA_IMPLEMENTATION
        cuda_mat_sync_host((Matrix *)a);
        cuda_mat_sync_host((Matrix *)b);
    #endif
    for(uint32_t index=0; index < get_size(a); index++)
    {
        a->data[index] -= b->data[index];
    }
    #ifdef NEURC_CUDA_IMPLEMENTATION
        cuda_mat_invalidate_gpu(a);
    #endif

}

void mat_add_scalar(Matrix *a,  m_float s)
{
    assert_matrix_is_allocated(a);
    #ifdef NEURC_CUDA_IMPLEMENTATION
        cuda_mat_sync_host((Matrix *)a);
    #endif
    for(uint32_t index=0; index < get_size(a); index++)
    {
        a->data[index] += s;
    }
    #ifdef NEURC_CUDA_IMPLEMENTATION
        cuda_mat_invalidate_gpu(a);
    #endif
}

void mat_sub_scalar(Matrix *a,  m_float s)
{
    assert_matrix_is_allocated(a);
    #ifdef NEURC_CUDA_IMPLEMENTATION
        cuda_mat_sync_host((Matrix *)a);
    #endif
    for(uint32_t index=0; index < get_size(a); index++)
    {
        a->data[index] -= s;
    }
    #ifdef NEURC_CUDA_IMPLEMENTATION
        cuda_mat_invalidate_gpu(a);
    #endif
}

void mat_multiply_scalar(Matrix *a,  m_float s)
{
    assert_matrix_is_allocated(a);
    #ifdef NEURC_CUDA_IMPLEMENTATION
        cuda_mat_sync_host((Matrix *)a);
    #endif
    for(uint32_t index=0; index < get_size(a); index++)
    {
        a->data[index] *= s;
    }
    #ifdef NEURC_CUDA_IMPLEMENTATION
        cuda_mat_invalidate_gpu(a);
    #endif
}

void hadamard(Matrix *a, const Matrix *b)
{
    assert_matrix_is_allocated(a);
    assert_matrix_is_allocated(b);
    assert_matrixes_have_identical_shape(a, b);
    #ifdef NEURC_CUDA_IMPLEMENTATION
        cuda_mat_sync_host((Matrix *)a);
        cuda_mat_sync_host((Matrix *)b);
    #endif
    for(uint32_t index=0; index < get_size(a); index++)
    {
        a->data[index] *= b->data[index];
    }
    #ifdef NEURC_CUDA_IMPLEMENTATION
        cuda_mat_invalidate_gpu(a);
    #endif
}


void matmul_at_b(const Matrix *a, const Matrix *b, Matrix *result)
{
    assert_matrix_is_allocated(a);
    assert_matrix_is_allocated(b);
    assert_matrix_is_allocated(result);

    const int K = (int)a->row_size;
    const int M = (int)a->col_size;
    const int N = (int)b->col_size;

    assert_shape(b->row_size, (uint32_t)K);
    assert_matrix_size(result, (uint32_t)M, (uint32_t)N);
    #ifdef NEURC_CUDA_IMPLEMENTATION
    void *handle = cuda_get_cublas_handle();
    if (handle != NULL) {
        cuda_mat_h2d((Matrix *)a);
        cuda_mat_h2d((Matrix *)b);
        cuda_mat_alloc_device(result);
        int success = cuda_sgemm_row_major_tn(
            M, N, K,
            1.0f,
            a->gpu_data, b->gpu_data,
            0.0f,
            result->gpu_data
        );
        if (success != 0) panic("CUDA matmul_at_b failed", NEURC_CUDA_ERROR);
        result->on_gpu = true;
        return;
    }
    #endif

    cblas_sgemm(
        CblasRowMajor, CblasTrans, CblasNoTrans,
        M, N, K,
        1.0f,
        a->data, K,
        b->data, N,
        0.0f,
        result->data, N
    );
    #ifdef NEURC_CUDA_IMPLEMENTATION
        cuda_mat_invalidate_gpu(result);
    #endif
}

void matmul_a_bt(const Matrix *a, const Matrix *b, Matrix *result)
{
    assert_matrix_is_allocated(a);
    assert_matrix_is_allocated(b);
    assert_matrix_is_allocated(result);

    const int M = (int)a->row_size;
    const int K = (int)a->col_size;
    const int N = (int)b->row_size;

    assert_shape(b->col_size , (uint32_t)K);
    assert_matrix_size(result, (uint32_t)M, (uint32_t)N);

    #ifdef NEURC_CUDA_IMPLEMENTATION
    void *handle = cuda_get_cublas_handle();
    if (handle != NULL) {
        cuda_mat_h2d((Matrix *)a);
        cuda_mat_h2d((Matrix *)b);
        cuda_mat_alloc_device(result);
        int success = cuda_sgemm_row_major_nt(
            M, N, K,
            1.0f,
            a->gpu_data, b->gpu_data,
            0.0f,
            result->gpu_data
        );
        if (success != 0) panic("CUDA matmul_a_bt failed", NEURC_CUDA_ERROR);
        result->on_gpu = true;
        return;
    }
    #endif

    cblas_sgemm(
        CblasRowMajor, CblasNoTrans, CblasTrans,
        M, N, K,
        1.0f,
        a->data, K,  
        b->data, K,  
        0.0f,
        result->data, N
    );
    #ifdef NEURC_CUDA_IMPLEMENTATION
        cuda_mat_invalidate_gpu(result);
    #endif
}

void matmul(const Matrix *a,const Matrix *b, Matrix *result)
{
    assert_matrix_is_allocated(a);
    assert_matrix_is_allocated(b);
    assert_matrix_is_allocated(result);
    assert_matmul_shapes(a, b);
    assert_matrix_size(result, a->row_size, b->col_size);

    const int M = (int)a->row_size;
    const int K = (int)a->col_size;
    const int N = (int)b->col_size;

    #ifdef NEURC_CUDA_IMPLEMENTATION
    void *handle = cuda_get_cublas_handle();
    if (handle != NULL) {
        cuda_mat_h2d((Matrix *)a);
        cuda_mat_h2d((Matrix *)b);
        cuda_mat_alloc_device(result);
        int success = cuda_sgemm_row_major(
            M, N, K,
            1.0f,
            a->gpu_data, b->gpu_data,
            0.0f,
            result->gpu_data
        );
        if (success != 0) panic("CUDA matmul failed", NEURC_CUDA_ERROR);
        result->on_gpu = true;
        return;
    }
    #endif


    
    cblas_sgemm(
        CblasRowMajor, CblasNoTrans, CblasNoTrans,
        M, N, K,
        1.0f,
        a->data, K,
        b->data, N,
        0.0f,
        result->data, N
    );
    #ifdef NEURC_CUDA_IMPLEMENTATION
        cuda_mat_invalidate_gpu(result);
    #endif


}

void transpose(const Matrix *a, Matrix *result)
{
    assert_matrix_is_allocated(a);
    assert_matrix_is_allocated(result);
    assert_matrix_size(a, result->col_size, result->row_size);

    
    for(uint32_t row=0; row<a->row_size; row++)
    {
        for(uint32_t col=0; col<a->col_size; col++)
        {
            
            set_element(get_element(a, row, col), result, col, row);
        }

    }

}

void map(Matrix *m, m_float (*func)(m_float))
{
    assert_matrix_is_allocated(m);
    #ifdef NEURC_CUDA_IMPLEMENTATION
        cuda_mat_sync_host((Matrix *)m);
    #endif
    for(uint32_t index=0; index<get_size(m); index++)
        m->data[index] = func(m->data[index]);
    #ifdef NEURC_CUDA_IMPLEMENTATION
        cuda_mat_invalidate_gpu(m);
    #endif
    
}

void add_bias(Matrix *m, Matrix *b)
{
    assert_matrix_is_allocated(m);
    assert_matrix_is_allocated(b);
    assert_matrix_size(b, 1, m->col_size);
    #ifdef NEURC_CUDA_IMPLEMENTATION
        cuda_mat_sync_host((Matrix *)m);
        cuda_mat_sync_host((Matrix *)b);
    #endif
    for(uint32_t row=0; row<m->row_size; row++)
    {
        for(uint32_t col=0; col<m->col_size; col++)
        {
            m_float biased = get_element(m, row, col) + get_element(b, 0, col);
           
            set_element(biased, m, row, col);
        }

    }
    #ifdef NEURC_CUDA_IMPLEMENTATION
        cuda_mat_invalidate_gpu(m);
    #endif
    


}

void mat_slice_rows(const Matrix *src, Matrix *dest, uint32_t start_row, uint32_t row_count)
{
    assert_matrix_is_allocated(src);
    assert_matrix_is_allocated(dest);
    if (src->col_size != dest->col_size) panic("Slice Matrix Cols", NEURC_INCORRECT_SHAPE);
    if ((uint64_t)start_row + row_count > src->row_size || row_count > dest->row_size) 
        panic("Slice Matrix Bounds", NEURC_INCORRECT_SIZE);
    #ifdef NEURC_CUDA_IMPLEMENTATION
        cuda_mat_sync_host((Matrix *)src);
    #endif
    memcpy(
        dest->data,
        src->data + (start_row * src->col_size),
        sizeof(m_float) * row_count * src->col_size
    );
    #ifdef NEURC_CUDA_IMPLEMENTATION
        cuda_mat_invalidate_gpu(dest);
    #endif
}

void mat_slice_cols(const Matrix *src, Matrix *dest, uint32_t start_col, uint32_t col_count)
{
    assert_matrix_is_allocated(src);
    assert_matrix_is_allocated(dest);

    if (src->row_size != dest->row_size || dest->col_size != col_count)
        panic("Slice Matrix Cols Shape", NEURC_INCORRECT_SHAPE);

    if ((uint64_t)start_col + col_count > src->col_size)
        panic("Slice Matrix Cols Bounds", NEURC_INCORRECT_SIZE);
    #ifdef NEURC_CUDA_IMPLEMENTATION
        cuda_mat_sync_host((Matrix *)src);
    #endif
    for (uint32_t row = 0; row < src->row_size; row++)
    {
        memcpy(
            dest->data + (uint32_t)row * dest->col_size,
            src->data + (uint32_t)row * src->col_size + start_col,
            sizeof(m_float) * col_count
        );
    }
    #ifdef NEURC_CUDA_IMPLEMENTATION
        cuda_mat_invalidate_gpu(dest);
    #endif
}
void mat_gather_rows(const Matrix *src, Matrix *dest, const uint32_t *indices, uint32_t count)
{
    assert_matrixes_have_identical_shape(src, dest);
    #ifdef NEURC_CUDA_IMPLEMENTATION
        cuda_mat_sync_host((Matrix *)src);
    #endif
    for(uint32_t i=0; i<count; i++) {
        if (indices[i] >= src->row_size) panic("Could not gather indices", NEURC_INDEX_ERROR);
    
       memcpy(dest->data + (uint32_t)i * dest->col_size,
       src->data + (uint32_t)indices[i] * src->col_size,
       sizeof(m_float) * src->col_size);
    }
    #ifdef NEURC_CUDA_IMPLEMENTATION
        cuda_mat_invalidate_gpu(dest);
    #endif
}

void assert_shape(uint32_t src_size, uint32_t dest_size)
{
    if (src_size != dest_size) panic("source and destination sizes are not identical", NEURC_INCORRECT_SHAPE);
}

void mat_gather_embed(const Matrix *table, Matrix *dest, const uint32_t *indices, uint32_t count)
{
    assert_matrix_is_allocated(table);
    assert_matrix_is_allocated(dest);
    uint32_t D = table->col_size;
    assert_shape(get_size(dest), count * D);
    #ifdef NEURC_CUDA_IMPLEMENTATION
        cuda_mat_sync_host((Matrix *)table);
    #endif
    for(uint32_t i=0; i< count; i++)
    {
        if(indices[i] >= table->row_size) panic("Indice error in mat embed", NEURC_INCORRECT_SHAPE);
        memcpy(dest->data + i*D, table->data + indices[i] * D, sizeof(m_float)*D);
    }
    #ifdef NEURC_CUDA_IMPLEMENTATION
        cuda_mat_invalidate_gpu(dest);
    #endif
    
}


void mat_scatter_add_embed(const Matrix *dOut, Matrix *dTable, const uint32_t *indices, uint32_t count)
{
    #ifdef NEURC_CUDA_IMPLEMENTATION
        cuda_mat_sync_host((Matrix *)dOut);
        cuda_mat_sync_host((Matrix *)dTable);
    #endif
    uint32_t D = dTable->col_size;
    memset(dTable->data, 0, sizeof(m_float) * get_size(dTable));
    for(uint32_t i=0; i< count; i++)
    {
      if(indices[i] >= dTable->row_size) panic("Indice error in mat scatter", NEURC_INCORRECT_SHAPE);   
      for(uint32_t j=0; j<D; j++)  dTable->data[indices[i] * D + j] += dOut->data[i * D + j];
    }
    #ifdef NEURC_CUDA_IMPLEMENTATION
        cuda_mat_invalidate_gpu(dTable);
    #endif

}

void mat_one_hot(const Matrix *labels, Matrix *dest, uint32_t num_classes)
{
    assert_matrix_is_allocated(labels);
    assert_matrix_is_allocated(dest);
    if(labels->col_size != 1) panic("Label columns size must be 1", NEURC_INCORRECT_SIZE);
    if(dest->row_size != labels->row_size || dest->col_size != num_classes) panic("Both matrices must have same size", NEURC_INCORRECT_SIZE);
    #ifdef NEURC_CUDA_IMPLEMENTATION
        cuda_mat_sync_host((Matrix *)labels);
    #endif
    for(uint32_t i=0; i<labels->row_size; i++)
    {
        uint32_t c = (uint32_t)get_element(labels, i, 0);
        if (c >= num_classes) panic("Cell value must be higher than number classes", NEURC_INCORRECT_ARGS);
        set_element(1.0, dest, i, c);
    }
    #ifdef NEURC_CUDA_IMPLEMENTATION
        cuda_mat_invalidate_gpu(dest);
    #endif
}

void mat_mask_causal(Matrix *S)
{
    assert_matrix_is_allocated(S);
    if (S->row_size != S->col_size) panic("Mask matrix must be square shaped", NEURC_INCORRECT_SHAPE);
    #ifdef NEURC_CUDA_IMPLEMENTATION
        cuda_mat_sync_host((Matrix *)S);
    #endif
    
    for(uint32_t row=0; row< S->row_size; row++)
    {
        uint32_t base  = row * S->col_size;
        
        for (uint32_t col=row+1; col< S->col_size; col++)
        {
            S->data[base+col] = -1e9f;
        }
    }
    #ifdef NEURC_CUDA_IMPLEMENTATION
        cuda_mat_invalidate_gpu(S);
    #endif
}