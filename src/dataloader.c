#include "dataloader.h"
#include "stdlib.h"
#include "errors.h"
#include "matrix.h"
#include "dashboard.h"
#include "normalization.h"



void shuffle_indices(uint32_t *indices, uint32_t n)
{

        if (n==0) return;

        for (uint32_t i=0; i<n; i++) indices[i] = i;

          
        for (uint32_t i = n - 1; i > 0; i--)
        {
            uint32_t j = rand() % (i + 1);   
            uint32_t tmp = indices[i];
            indices[i] = indices[j];
            indices[j] = tmp;
        }

}

DataLoader *create_dataloader(const char *path,  u_int32_t label_col, bool one_hot, uint32_t num_classes, m_float x_scale)
{
    DataLoader *dl = calloc(1, sizeof(DataLoader));
    NormalizerFunc norm = {
        .normalization_type = M_FLOAT,
        .func_str = string_to_m_float
    };

    Dataset *ds = load_from_csv(path,true,',', norm);

    uint32_t train_row_count = (uint32_t)(ds->matrix->row_size * .8);
    uint32_t test_row_count =  ds->matrix->row_size - train_row_count;
    uint32_t x_col_size = ds->matrix->col_size-1;
    uint32_t y_col_size =  1;
    uint32_t x_start_col = (label_col == 0) ? 1 : 0;

    Matrix *full_x = mat_create(ds->matrix->row_size, x_col_size, NULL);
    Matrix *full_y = mat_create(ds->matrix->row_size, y_col_size, NULL);
    if (!full_x || !full_y) panic("Test train split error", NEURC_ALLOC_ERROR);

    mat_slice_cols(ds->matrix, full_x, x_start_col, x_col_size);
    mat_slice_cols(ds->matrix, full_y, label_col, y_col_size);
    
    if (x_scale != 1.0) mat_multiply_scalar(full_x, x_scale);
    
    

    u_int32_t *indices = malloc(sizeof(uint32_t) * ds->matrix->row_size);
    shuffle_indices(indices, ds->matrix->row_size);
    Matrix *shuffled_x = mat_create(ds->matrix->row_size, x_col_size, NULL);
    Matrix *shuffled_y = mat_create(ds->matrix->row_size, y_col_size, NULL);
    
    mat_gather_rows(full_x, shuffled_x, indices, ds->matrix->row_size);
    mat_gather_rows(full_y, shuffled_y, indices, ds->matrix->row_size);
    

    Matrix *final_y = shuffled_y;
    Matrix *onehot_y = NULL;
    if (one_hot) // selects only one of the outputs
    {
        if (num_classes < 2) panic("one_hot requires num_classes >= 2", NEURC_INCORRECT_ARGS);


    
        onehot_y = mat_create(ds->matrix->row_size, num_classes, NULL);
        mat_one_hot(shuffled_y, onehot_y, num_classes);
        final_y = onehot_y;
        

    }

    
    

    
    mat_destroy(full_x);
    mat_destroy(full_y);








    Matrix *train_x = mat_create(train_row_count,x_col_size, NULL);
    Matrix *train_y = mat_create(train_row_count,final_y->col_size, NULL);
    Matrix *test_x = mat_create(test_row_count,x_col_size, NULL);
    Matrix *test_y = mat_create(test_row_count,final_y->col_size, NULL);
    if (!train_x || !train_y || !test_x || !test_y) panic("Test train split error", NEURC_ALLOC_ERROR);

    mat_slice_rows(shuffled_x, train_x, 0, train_row_count);
    mat_slice_rows(final_y, train_y, 0, train_row_count);
    mat_slice_rows(shuffled_x, test_x, train_row_count, test_row_count);
    mat_slice_rows(final_y, test_y, train_row_count, test_row_count);

    dl->train_x = train_x;
    dl->train_y = train_y;
    dl->test_x = test_x;
    dl->test_y = test_y;

    free(indices);
    mat_destroy(shuffled_x);
    mat_destroy(shuffled_y);
    mat_destroy(onehot_y);
    destroy_dataset(ds);
    return dl;
}


void parse_row_to_buffer(
    m_float **buffer,
    uint32_t *rows,
    uint32_t *cols,
    uint32_t *row_cap,
    char *line_buf,
    char delimiter,
    NormalizerFunc normalizer
){
    if (!line_buf || line_buf[0] == '\0') return;

    if (*rows == 0) {
        uint32_t col_count = 1;
        for (char *p = line_buf; *p != '\0'; p++) {
            if (*p == delimiter) col_count++;
        }
        *cols = col_count;

        *buffer = malloc((uint32_t)(*row_cap) * (*cols) * sizeof(m_float));
        if (!*buffer) {
            panic("Parse CSV: Initial buffer allocation failed", NEURC_ALLOC_ERROR);
        }
    }


    if (*rows >= *row_cap) {
        *row_cap *= 2;
        m_float *tmp = realloc(*buffer, (uint32_t)(*row_cap) * (*cols) * sizeof(m_float));
        if (!tmp) {
            free(*buffer);
            *buffer = NULL;
            panic("Parse CSV: Buffer reallocation failed", NEURC_ALLOC_ERROR);
        }
        *buffer = tmp;
    }

   
    uint32_t current_col = 0;
    char *cell_start = line_buf;
    char *p = line_buf;

    while (1) {
        if (*p == delimiter || *p == '\0') {
            char saved_char = *p;
            *p = '\0'; // Hücre sonunu geçici olarak sonlandır

            if (current_col < *cols) {
                uint32_t idx = (uint32_t)(*rows) * (*cols) + current_col;
                (*buffer)[idx] = normalizer.func_str(cell_start);
            }
            current_col++;

            if (saved_char == '\0') break;
            cell_start = p + 1;
        }
        p++;
    }

    
    if (current_col != *cols) {
        free(*buffer);
        *buffer = NULL;
        panic("Parse CSV: Inconsistent column count across rows", NEURC_FILE_ERROR); 
    }

    (*rows)++;
}


Dataset *load_from_csv(const char *path, bool has_header, char delimiter, NormalizerFunc normalizer)
{
    FILE *fd = fopen(path, "r");
    if (!fd) panic("Load CSV: Cannot open file", NEURC_FILE_ERROR);

    Dataset *dataset = calloc(1, sizeof(Dataset));
    if (!dataset) {
        fclose(fd);
        panic("Load CSV:", NEURC_ALLOC_ERROR);
    }

    uint32_t rows = 0, cols = 0, row_cap = 64;
    m_float *buffer = NULL;

    char read_buf[4096];
    uint32_t line_cap = 1024, line_len = 0;
    char *line_buf = malloc(line_cap);
    if (!line_buf) {
        fclose(fd);
        free(dataset);
        panic("Load CSV:", NEURC_ALLOC_ERROR);
    }

    uint32_t bytes_read;
    uint32_t line_num = 0;

    while ((bytes_read = fread(read_buf, 1, sizeof(read_buf), fd)) > 0) {
        for (uint32_t i = 0; i < bytes_read; i++) {
            char c = read_buf[i];

            if (c == '\n') {
                if (line_len > 0 && line_buf[line_len - 1] == '\r') line_len--;
                line_buf[line_len] = '\0';
                line_num++;
                if (!(has_header && line_num == 1)) {
                    parse_row_to_buffer(&buffer, &rows, &cols, &row_cap, line_buf, delimiter, normalizer);
                }
                line_len = 0;
            } else {
                if (line_len + 1 >= line_cap) {
                    line_cap *= 2;
                    char *tmp = realloc(line_buf, line_cap);
                    if (!tmp) {
                        fclose(fd);
                        free(line_buf);
                        free(buffer);
                        free(dataset);
                        panic("Load CSV:", NEURC_ALLOC_ERROR);
                    }
                    line_buf = tmp;
                }
                line_buf[line_len++] = c;
            }
        }
    }

    if (line_len > 0) {
        if (line_buf[line_len - 1] == '\r') line_len--;
        line_buf[line_len] = '\0';
        line_num++;
        if (!(has_header && line_num == 1)) {
            parse_row_to_buffer(&buffer, &rows, &cols, &row_cap, line_buf, delimiter, normalizer);
        }
    }

    fclose(fd);
    free(line_buf);

    Matrix *mat = mat_create(rows, cols, buffer);
    free(buffer);
    dataset->matrix = mat;
   
    return dataset;
}


void destroy_dataloader(DataLoader *dl)
{
    if(!dl) panic("Data Loader not found", NEURC_ALLOC_ERROR);

    if(dl->train_x) mat_destroy(dl->train_x);
    if(dl->train_y) mat_destroy(dl->train_y);
    if(dl->test_x) mat_destroy(dl->test_x);
    if(dl->test_y) mat_destroy(dl->test_y);

    free(dl);
}


void destroy_dataset(Dataset *ds)
{
    if(!ds) panic("Data Set not found", NEURC_ALLOC_ERROR);
    if(ds->matrix) mat_destroy(ds->matrix);

}