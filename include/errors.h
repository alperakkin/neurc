#ifndef NEURC_ERRORS_H
#define NEURC_ERRORS_H
#if defined(__cplusplus)
    #define NEURC_NORETURN [[noreturn]]
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 202311L
    #define NEURC_NORETURN [[noreturn]]
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
    #include <stdnoreturn.h>
    #define NEURC_NORETURN _Noreturn
#else
    #define NEURC_NORETURN
#endif

typedef enum {
    NEURC_OK,
    NEURC_ALLOC_ERROR,
    NEURC_INCORRECT_SHAPE,
    NEURC_MATMUL_NOT_MATCHED,
    NEURC_INCORRECT_SIZE,
    NEURC_INCORRECT_ARGS,
    NEURC_TYPE_ERROR,
    NEURC_FILE_ERROR,
    NEURC_INDEX_ERROR,
    NEURC_CUDA_ERROR
} ErrorTypes;

#ifdef __cplusplus
extern "C" {
#endif

NEURC_NORETURN void panic(const char* function_name, ErrorTypes err);

#ifdef __cplusplus
}
#endif

#endif