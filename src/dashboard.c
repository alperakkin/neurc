#include <stdio.h>
#include <math.h>
#include "dashboard.h"
#ifdef _OPENMP
#include <omp.h>
#endif


void training_ui_init(void) {
    printf(ANSI_CLEAR_SCREEN ANSI_CURSOR_HOME ANSI_HIDE_CURSOR);
    fflush(stdout);
}

void training_ui_finish(void) {
    printf(ANSI_SHOW_CURSOR "\n");
    fflush(stdout);
}

void print_activation_type(Activations type)
{
    printf(ANSI_BOLD "Activation : " ANSI_RESET);
    switch (type)
    {
    case SIGMOID:
        printf(ANSI_GREEN "SIGMOID" ANSI_RESET);
        break;
    case RELU:
        printf(ANSI_GREEN "RELU" ANSI_RESET);
        break;
    case TANH:
        printf(ANSI_GREEN "TANH" ANSI_RESET);
        break;
    case SOFTMAX:
        printf(ANSI_GREEN "SOFTMAX" ANSI_RESET);
        break;
    default:
        printf(ANSI_RED "Undefined" ANSI_RESET);
        break;
    }
    printf("\n");
}


static void print_matrix_summary(const char *label, const Matrix *m, const char *color)
{
    if (!m || !m->data) {
        printf("  %s%-16s" ANSI_RESET " │ " ANSI_DIM "NULL / Empty\n" ANSI_RESET, color, label);
        return;
    }

    uint32_t total = m->row_size * m->col_size;
    m_float min_v = m->data[0];
    m_float max_v = m->data[0];
    m_float sum   = 0.0;
    int has_nan  = 0;

    for (uint32_t i = 0; i < total; i++) {
        m_float val = m->data[i];
        if (isnan(val) || isinf(val)) has_nan = 1;
        if (val < min_v) min_v = val;
        if (val > max_v) max_v = val;
        sum += val;
    }

    m_float mean_v = (total > 0) ? (sum / total) : 0.0;

    printf("  %s%-16s" ANSI_RESET " │ " ANSI_DIM "(%4d x %-4d)" ANSI_RESET
           " │ min: %8.4f │ max: %8.4f │ mean: %8.4f",
           color, label, m->row_size, m->col_size, min_v, max_v, mean_v);

    
    if (has_nan) {
        printf("  " ANSI_RED ANSI_BOLD "[! NaN/Inf !]" ANSI_RESET);
    } else if (fabs(min_v) < 1e-9 && fabs(max_v) < 1e-9) {
        printf("  " ANSI_DIM "[All Zeros]" ANSI_RESET);
    }
    printf("\n");
}


static void print_progress_bar(uint32_t current_epoch, uint32_t total_epochs) {
    const int bar_width = 36;
    m_float progress = (total_epochs > 0) ? (m_float)current_epoch / (m_float)total_epochs : 0.0;
    if (progress > 1.0) progress = 1.0;

    int filled = (int)(progress * bar_width);

    printf("  " ANSI_BOLD "Progress   : " ANSI_RESET ANSI_CYAN "[");
    for (int i = 0; i < bar_width; i++) {
        if (i < filled) {
            printf(ANSI_GREEN "█");
        } else {
            printf(ANSI_DIM "░");
        }
    }
    printf(ANSI_RESET ANSI_CYAN "] " ANSI_BOLD ANSI_YELLOW "%5.1f%%" ANSI_RESET " (%u/%u)\n",
           progress * 100.0, current_epoch, total_epochs);
}

void print_layer(const Layer *layer, uint32_t epoch, uint32_t total_epochs, m_float loss, double elapsed_time, int show_matrices)
{
    if (!layer) {
        printf(ANSI_RED "[Error: NULL Layer]\n" ANSI_RESET);
        return;
    }
    static int is_initialized = 0;
    if (!is_initialized) {
        printf(ANSI_CLEAR_SCREEN ANSI_HIDE_CURSOR);
        is_initialized = 1;
    }


    int num_threads = 1;
#ifdef _OPENMP
    num_threads = omp_get_max_threads();
#endif

    printf(ANSI_CURSOR_HOME);

    uint32_t total_params = (layer->input_count * layer->output_count) + layer->output_count;

    printf(ANSI_CYAN ANSI_BOLD "╭──────────────────────────────────────────────────────────────────────────────╮\n");
    printf("│ EPOCH: %-6d │ LOSS: ", epoch);

    if (isnan(loss) || isinf(loss)) {
        printf(ANSI_RED "%-12.6f" ANSI_CYAN, (m_float)loss);
    } else {
        printf(ANSI_YELLOW "%-12.6f" ANSI_CYAN, (m_float)loss);
    }

    printf(" │ Shape: (%d ──▶ %d) │ Params: %-9d │\n",
           layer->input_count, layer->output_count, total_params);
    printf("╰──────────────────────────────────────────────────────────────────────────────╯\n" ANSI_RESET);

    print_progress_bar(epoch, total_epochs);
    printf(ANSI_DIM "  ────────────────────────────────────────────────────────────────────────────\n" ANSI_RESET);


    printf("  " ANSI_BOLD "Activation : " ANSI_RESET);
    switch (layer->activation_type) {
        case SIGMOID: printf(ANSI_GREEN "%-8s" ANSI_RESET, "SIGMOID"); break;
        case RELU:    printf(ANSI_GREEN "%-8s" ANSI_RESET, "RELU");    break;
        case TANH:    printf(ANSI_GREEN "%-8s" ANSI_RESET, "TANH");    break;
        case SOFTMAX: printf(ANSI_GREEN "%-8s" ANSI_RESET, "SOFTMAX"); break;
        default:      printf(ANSI_RED   "%-8s" ANSI_RESET, "Undefined"); break;
    }

    printf(" │ " ANSI_BOLD "Batch: " ANSI_RESET ANSI_YELLOW "%-5d" ANSI_RESET, layer->batch_size);
    printf(" │ " ANSI_BOLD "Threads: " ANSI_RESET ANSI_MAGENTA "%-3d" ANSI_RESET, num_threads);
    printf(" │ " ANSI_BOLD "Time: " ANSI_RESET ANSI_CYAN "%.2fs\n" ANSI_RESET, elapsed_time);
    printf(ANSI_DIM "  ────────────────────────────────────────────────────────────────────────────\n" ANSI_RESET);


    if (!show_matrices) {
        print_matrix_summary("Weights",         layer->weights,         ANSI_MAGENTA);
        print_matrix_summary("Bias",            layer->bias,            ANSI_MAGENTA);
        print_matrix_summary("Pre-Activation",  layer->pre_activation,  ANSI_CYAN);
        print_matrix_summary("Post-Activation", layer->post_activation, ANSI_CYAN);
        print_matrix_summary("Delta (Grad)",    layer->delta,           ANSI_YELLOW);
        
        print_matrix_summary("Grad dW",         layer->dW,              ANSI_DIM);
        print_matrix_summary("Grad dB",         layer->dB,              ANSI_DIM);
        print_matrix_summary("Grad dX",         layer->dX,              ANSI_DIM);
    } else {
        printf(ANSI_MAGENTA ANSI_BOLD "\n▸ Weights:\n" ANSI_RESET);
        mat_print_limit(layer->weights, MAT_PRINT_ALL);

        printf(ANSI_MAGENTA ANSI_BOLD "\n▸ Bias:\n" ANSI_RESET);
        mat_print_limit(layer->bias, MAT_PRINT_ALL);

        printf(ANSI_CYAN ANSI_BOLD "\n▸ Pre-Activation:\n" ANSI_RESET);
        mat_print_limit(layer->pre_activation, MAT_PRINT_ALL);

        printf(ANSI_CYAN ANSI_BOLD "\n▸ Post-Activation:\n" ANSI_RESET);
        mat_print_limit(layer->post_activation, MAT_PRINT_ALL);

        printf(ANSI_YELLOW ANSI_BOLD "\n▸ Delta:\n" ANSI_RESET);
        mat_print_limit(layer->delta, MAT_PRINT_ALL);

        printf(ANSI_DIM ANSI_BOLD "\n▸ dW:\n" ANSI_RESET);
        mat_print_limit(layer->dW, MAT_PRINT_ALL);

        printf(ANSI_DIM ANSI_BOLD "\n▸ dB:\n" ANSI_RESET);
        mat_print_limit(layer->dB, MAT_PRINT_ALL);

        printf(ANSI_DIM ANSI_BOLD "\n▸ dX:\n" ANSI_RESET);
        mat_print_limit(layer->dX, MAT_PRINT_ALL);
    }

    printf(ANSI_DIM "════════════════════════════════════════════════════════════════════════════════\n" ANSI_RESET);
    fflush(stdout);
}

void mat_print_limit(const Matrix *m, uint32_t max_rows)
{
    if (m == NULL) {
        printf(ANSI_RED "[Matrix: NULL]\n" ANSI_RESET);
        return;
    }

    if (m->data == NULL) {
        printf(ANSI_RED "[Matrix: Empty Data (%ux%u)]\n" ANSI_RESET, m->row_size, m->col_size);
        return;
    }

    
    uint32_t rows_to_show = (max_rows == 0 || max_rows >= m->row_size) ? m->row_size : max_rows;
    uint32_t omitted_rows = m->row_size - rows_to_show;

    
    printf(ANSI_CYAN ANSI_BOLD "Matrix " ANSI_RESET ANSI_DIM "(%u x %u)" ANSI_RESET,
           m->row_size, m->col_size);
    
    if (omitted_rows > 0) {
        printf(ANSI_YELLOW "  [Showing first %u of %u rows]" ANSI_RESET, rows_to_show, m->row_size);
    }
    printf("\n");

    printf(ANSI_DIM "┌\n" ANSI_RESET);

    for (uint32_t row = 0; row < rows_to_show; row++) {
        printf(ANSI_DIM "│ " ANSI_RESET);

        for (uint32_t col = 0; col < m->col_size; col++) {
            m_float val = (m_float)m->data[m->col_size * row + col];

            
            if (isnan(val) || isinf(val)) {
                printf(ANSI_RED ANSI_BOLD "%9.4f " ANSI_RESET, val);
            } else if (fabs(val) < 1e-6) {
                printf(ANSI_DIM "%9.4f " ANSI_RESET, val);        
            } else if (val > 0.85) {
                printf(ANSI_GREEN ANSI_BOLD "%9.4f " ANSI_RESET, val); 
            } else if (val < 0.0) {
                printf(ANSI_YELLOW "%9.4f " ANSI_RESET, val);     
            } else {
                printf("%9.4f ", val);
            }
        }
        printf("\n");
    }

    
    if (omitted_rows > 0) {
        printf(ANSI_DIM "│   ... (%u more rows omitted) ...\n" ANSI_RESET, omitted_rows);
    }

    printf(ANSI_DIM "└\n" ANSI_RESET);
}