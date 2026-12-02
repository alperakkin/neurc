#ifndef NEURC_DATALOADER_H
#define NEURC_DATALOADER_H

#include "matrix.h"
#include "filesystem.h"


typedef enum {
  M_DOUBLE,
  STRING,
  UINT32
} DataType;


typedef struct {
    Matrix *matrix;
} Dataset;

typedef struct {
    Matrix *train_x;
    Matrix *train_y;
    Matrix *test_x;
    Matrix *test_y;
} DataLoader;


typedef struct {
    m_double (*func_double)(m_double);
    m_double (*func_int)(uint32_t);
    m_double (*func_str)(char*);
    DataType normalization_type;
    
} NormalizerFunc;


void parse_row_to_buffer(m_double **buffer,uint32_t *rows,uint32_t *cols,uint32_t *row_cap,char *line_buf,char delimiter,  NormalizerFunc normalizer);
Dataset *load_from_csv(char *path, bool has_header, char delimiter, NormalizerFunc normalizer);
DataLoader *create_dataloader(char *path);
void destroy_dataloader(DataLoader *dl);
void destroy_dataset(Dataset *ds);

#endif