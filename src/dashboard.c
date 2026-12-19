#include <stdio.h>
#include <string.h>
#include <math.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include "dashboard.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#define LOSS_HISTORY_MAX 512

static m_float loss_history[LOSS_HISTORY_MAX];
static uint32_t loss_count = 0;

static void record_loss(m_float loss) {
    if (isnan(loss) || isinf(loss)) return;
    if (loss_count < LOSS_HISTORY_MAX) {
        loss_history[loss_count++] = loss;
    } else {
        memmove(loss_history, loss_history + 1, (LOSS_HISTORY_MAX - 1) * sizeof(m_float));
        loss_history[LOSS_HISTORY_MAX - 1] = loss;
    }
}

static int get_terminal_width(void) {
    struct winsize w;
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &w) == 0 && w.ws_col >= 84) {
        return (int)w.ws_col;
    }
    return 100;
}

static void print_repeat(const char *str, int count) {
    for (int i = 0; i < count; i++) {
        printf("%s", str);
    }
}

static void print_padded_end(int inner_width, int visible_cols) {
    int pad = inner_width - visible_cols;
    if (pad > 0) print_repeat(" ", pad);
    printf(ANSI_CYAN "│\n" ANSI_RESET);
}

void training_ui_init(void) {
    loss_count = 0;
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
    case SIGMOID: printf(ANSI_GREEN "SIGMOID" ANSI_RESET); break;
    case RELU:    printf(ANSI_GREEN "RELU" ANSI_RESET);    break;
    case TANH:    printf(ANSI_GREEN "TANH" ANSI_RESET);    break;
    case SOFTMAX: printf(ANSI_GREEN "SOFTMAX" ANSI_RESET); break;
    default:      printf(ANSI_RED "Undefined" ANSI_RESET); break;
    }
    printf("\n");
}

static const char *get_optimizer_name(OptimizerType type) {
    switch (type) {
        case OPT_SGD:      return "SGD";
        case OPT_MOMENTUM: return "MOMENTUM";
        case OPT_ADAM:     return "ADAM";
        default:           return "UNKNOWN";
    }
}

static const char *get_layer_type_name(LayerType type) {
    switch (type) {
        case LAYER_DENSE:     return "DENSE";
        case LAYER_ATTENTION: return "ATTENTION";
        default:              return "UNKNOWN";
    }
}

static void print_matrix_summary(const char *label, const Matrix *m, const char *color, int inner_width)
{
    char measure_buf[256];

    if (!m || !m->data) {
        int cols = snprintf(measure_buf, sizeof(measure_buf), "  %-16s | NULL / Empty", label);
        printf(ANSI_CYAN "│" ANSI_RESET "  %s%-16s" ANSI_RESET " │ " ANSI_DIM "NULL / Empty" ANSI_RESET, color, label);
        print_padded_end(inner_width, cols);
        return;
    }

    uint32_t total = m->row_size * m->col_size;
    m_float min_v = m->data[0];
    m_float max_v = m->data[0];
    m_float sum   = 0.0;
    int has_nan   = 0;

    for (uint32_t i = 0; i < total; i++) {
        m_float val = m->data[i];
        if (isnan(val) || isinf(val)) has_nan = 1;
        if (val < min_v) min_v = val;
        if (val > max_v) max_v = val;
        sum += val;
    }

    m_float mean_v = (total > 0) ? (sum / total) : 0.0;

    const char *status_plain = "";
    if (has_nan) {
        status_plain = "  [! NaN/Inf !]";
    } else if (fabs(min_v) < 1e-9 && fabs(max_v) < 1e-9) {
        status_plain = "  [All Zeros]";
    }

    int cols = snprintf(measure_buf, sizeof(measure_buf),
                        "  %-16s | (%4u x %-4u) | min: %8.4f | max: %8.4f | mean: %8.4f%s",
                        label, m->row_size, m->col_size, (double)min_v, (double)max_v, (double)mean_v, status_plain);

    printf(ANSI_CYAN "│" ANSI_RESET "  %s%-16s" ANSI_RESET " │ " ANSI_DIM "(%4u x %-4u)" ANSI_RESET
           " │ min: %8.4f │ max: %8.4f │ mean: %8.4f",
           color, label, m->row_size, m->col_size, (double)min_v, (double)max_v, (double)mean_v);

    if (has_nan) {
        printf("  " ANSI_RED ANSI_BOLD "[! NaN/Inf !]" ANSI_RESET);
    } else if (fabs(min_v) < 1e-9 && fabs(max_v) < 1e-9) {
        printf("  " ANSI_DIM "[All Zeros]" ANSI_RESET);
    }

    print_padded_end(inner_width, cols);
}

static void print_progress_bar(uint32_t current_epoch, uint32_t total_epochs, int inner_width) {
    char suffix[64];
    m_float progress = (total_epochs > 0) ? (m_float)current_epoch / (m_float)total_epochs : 0.0;
    if (progress > 1.0) progress = 1.0;

    int suffix_cols = snprintf(suffix, sizeof(suffix), "] %5.1f%% (%u/%u)  ",
                               (double)(progress * 100.0), current_epoch, total_epochs);

    const int prefix_cols = 16; 
    int bar_width = inner_width - prefix_cols - suffix_cols;
    if (bar_width < 10) bar_width = 10;

    int filled = (int)(progress * bar_width);

    printf(ANSI_CYAN "│" ANSI_RESET "  " ANSI_BOLD "Progress   : " ANSI_RESET ANSI_CYAN "[");
    for (int i = 0; i < bar_width; i++) {
        if (i < filled) {
            printf(ANSI_GREEN "█");
        } else {
            printf(ANSI_DIM "░");
        }
    }
    printf(ANSI_RESET ANSI_CYAN "] " ANSI_BOLD ANSI_YELLOW "%5.1f%%" ANSI_RESET " (%u/%u)  ",
           (double)(progress * 100.0), current_epoch, total_epochs);

    print_padded_end(inner_width, prefix_cols + bar_width + suffix_cols);
}

static void print_loss_chart(int inner_width) {
    const int chart_height = 6;
    const char *blocks[] = {" ", " ", "▂", "▃", "▄", "▅", "▆", "▇", "█"};

    char title_buf[128];
    if (loss_count == 0) {
        int cols = snprintf(title_buf, sizeof(title_buf), "  Loss Curve : Waiting for data...");
        printf(ANSI_CYAN "│" ANSI_RESET "  " ANSI_BOLD "Loss Curve : " ANSI_RESET ANSI_DIM "Waiting for data..." ANSI_RESET);
        print_padded_end(inner_width, cols);
        return;
    }

    m_float min_l = loss_history[0];
    m_float max_l = loss_history[0];
    for (uint32_t i = 1; i < loss_count; i++) {
        if (loss_history[i] < min_l) min_l = loss_history[i];
        if (loss_history[i] > max_l) max_l = loss_history[i];
    }

    m_float range = max_l - min_l;
    if (range < 1e-9) range = 1.0;

    int title_cols = snprintf(title_buf, sizeof(title_buf),
                              "  Loss Curve | Max: %.6f | Min: %.6f | Current: %.6f",
                              (double)max_l, (double)min_l, (double)loss_history[loss_count - 1]);

    printf(ANSI_CYAN "│" ANSI_RESET "  " ANSI_BOLD "Loss Curve" ANSI_RESET
           " │ Max: " ANSI_RED "%.6f" ANSI_RESET
           " │ Min: " ANSI_GREEN "%.6f" ANSI_RESET
           " │ Current: " ANSI_YELLOW "%.6f" ANSI_RESET,
           (double)max_l, (double)min_l, (double)loss_history[loss_count - 1]);
    print_padded_end(inner_width, title_cols);

    const int y_axis_cols = 11;
    const int right_margin = 2;
    int plot_width = inner_width - y_axis_cols - right_margin;
    if (plot_width < 10) plot_width = 10;

    for (int row = chart_height - 1; row >= 0; row--) {
        m_float row_val = min_l + (range * (m_float)row / (m_float)(chart_height - 1));
        printf(ANSI_CYAN "│" ANSI_RESET ANSI_DIM "  %6.4f │ " ANSI_RESET, (double)row_val);

        for (int col = 0; col < plot_width; col++) {
            uint32_t idx;
            if (loss_count <= (uint32_t)plot_width) {
                if (col >= (int)loss_count) {
                    printf(" ");
                    continue;
                }
                idx = (uint32_t)col;
            } else {
                idx = (uint32_t)(((double)col / (double)plot_width) * (double)loss_count);
                if (idx >= loss_count) idx = loss_count - 1;
            }

            m_float norm = (loss_history[idx] - min_l) / range;
            m_float scaled = norm * (m_float)chart_height;
            m_float level = scaled - (m_float)row;

            if (level >= 1.0) {
                printf(ANSI_GREEN "█" ANSI_RESET);
            } else if (level <= 0.0) {
                printf(" ");
            } else {
                int sub = (int)(level * 8.0);
                if (sub < 1) sub = 1;
                if (sub > 8) sub = 8;
                printf(ANSI_YELLOW "%s" ANSI_RESET, blocks[sub]);
            }
        }

        print_padded_end(inner_width, y_axis_cols + plot_width);
    }
}

void print_layer(const LayerNode *node, const Optimizer *opt, uint32_t epoch, uint32_t total_epochs, m_float loss, double elapsed_time, uint32_t show_matrices)
{

    if (!node) {
        printf(ANSI_RED "[Error: NULL LayerNode]\n" ANSI_RESET);
        return;
    }

    if (epoch == 0) {
        loss_count = 0;
        printf(ANSI_CLEAR_SCREEN ANSI_HIDE_CURSOR);
        fflush(stdout);
    }

    record_loss(loss);

    int num_threads = 1;
#ifdef _OPENMP
    num_threads = omp_get_max_threads();
#endif

    int term_width = get_terminal_width();
    int inner_width = term_width - 2;

    printf(ANSI_CURSOR_HOME);

    const char *layer_type_name = get_layer_type_name(node->type);
    uint32_t total_params = 0;
    uint32_t shape_a = 0;
    uint32_t shape_b = 0;

    if (node->type == LAYER_DENSE && node->dense) {
        shape_a = node->dense->input_count;
        shape_b = node->dense->output_count;
        total_params = (shape_a * shape_b) + shape_b;
    } else if (node->type == LAYER_ATTENTION && node->attention) {
        shape_a = node->attention->embed_dim;
        shape_b = node->attention->seq_len;
        total_params = 3 * (shape_a * shape_a);
    }

    printf(ANSI_CYAN ANSI_BOLD "╭");
    print_repeat("─", inner_width);
    printf("╮\n" ANSI_RESET);

    char header_measure[256];
    int header_cols = snprintf(header_measure, sizeof(header_measure),
                               " TYPE: %-9s | EPOCH: %-6u | LOSS: %-12.6f | Shape: (%4u x %-4u) | Params: %-9u",
                               layer_type_name, epoch, (double)loss, shape_a, shape_b, total_params);

    printf(ANSI_CYAN ANSI_BOLD "│" ANSI_RESET " TYPE: " ANSI_MAGENTA ANSI_BOLD "%-9s" ANSI_RESET " │ EPOCH: %-6u │ LOSS: ",
           layer_type_name, epoch);
    if (isnan(loss) || isinf(loss)) {
        printf(ANSI_RED "%-12.6f" ANSI_RESET, (double)loss);
    } else {
        printf(ANSI_YELLOW "%-12.6f" ANSI_RESET, (double)loss);
    }
    printf(" │ Shape: (%4u x %-4u) │ Params: %-9u",
           shape_a, shape_b, total_params);
    print_padded_end(inner_width, header_cols);

    printf(ANSI_CYAN "├");
    print_repeat("─", inner_width);
    printf("┤\n" ANSI_RESET);

    print_progress_bar(epoch, total_epochs, inner_width);

    printf(ANSI_CYAN "├");
    print_repeat("─", inner_width);
    printf("┤\n" ANSI_RESET);

    if (node->type == LAYER_DENSE && node->dense) {
        const DenseLayer *layer = node->dense;
        const char *act_name = "Undefined";
        const char *act_color = ANSI_RED;
        switch (layer->activation_type) {
            case SIGMOID: act_name = "SIGMOID"; act_color = ANSI_GREEN; break;
            case RELU:    act_name = "RELU";    act_color = ANSI_GREEN; break;
            case TANH:    act_name = "TANH";    act_color = ANSI_GREEN; break;
            case SOFTMAX: act_name = "SOFTMAX"; act_color = ANSI_GREEN; break;
            default: break;
        }

        char info_measure[256];
        int info_cols = snprintf(info_measure, sizeof(info_measure),
                                 "  Activation : %-8s | Batch: %-5u | Threads: %-3d | Time: %.2fs",
                                 act_name, layer->batch_size, num_threads, elapsed_time);

        printf(ANSI_CYAN "│" ANSI_RESET "  " ANSI_BOLD "Activation : " ANSI_RESET "%s%-8s" ANSI_RESET
               " │ " ANSI_BOLD "Batch: " ANSI_RESET ANSI_YELLOW "%-5u" ANSI_RESET
               " │ " ANSI_BOLD "Threads: " ANSI_RESET ANSI_MAGENTA "%-3d" ANSI_RESET
               " │ " ANSI_BOLD "Time: " ANSI_RESET ANSI_CYAN "%.2fs" ANSI_RESET,
               act_color, act_name, layer->batch_size, num_threads, elapsed_time);
        print_padded_end(inner_width, info_cols);
    } else if (node->type == LAYER_ATTENTION && node->attention) {
        const AttentionLayer *layer = node->attention;
        char info_measure[256];
        int info_cols = snprintf(info_measure, sizeof(info_measure),
                                 "  LayerType  : %-9s | Embed: %-4u | SeqLen: %-4u | Threads: %-3d | Time: %.2fs",
                                 layer_type_name, layer->embed_dim, layer->seq_len, num_threads, elapsed_time);

        printf(ANSI_CYAN "│" ANSI_RESET "  " ANSI_BOLD "LayerType  : " ANSI_RESET ANSI_GREEN "%-9s" ANSI_RESET
               " │ " ANSI_BOLD "Embed: " ANSI_RESET ANSI_YELLOW "%-4u" ANSI_RESET
               " │ " ANSI_BOLD "SeqLen: " ANSI_RESET ANSI_YELLOW "%-4u" ANSI_RESET
               " │ " ANSI_BOLD "Threads: " ANSI_RESET ANSI_MAGENTA "%-3d" ANSI_RESET
               " │ " ANSI_BOLD "Time: " ANSI_RESET ANSI_CYAN "%.2fs" ANSI_RESET,
               layer_type_name, layer->embed_dim, layer->seq_len, num_threads, elapsed_time);
        print_padded_end(inner_width, info_cols);
    }

    char opt_measure[256];
    int opt_cols = 0;
    if (opt) {
        const char *opt_name = get_optimizer_name(opt->type);
        opt_cols = snprintf(opt_measure, sizeof(opt_measure),
                            "  Optimizer  : %-8s | LR: %-8.5f | Beta1: %-6.3f | Beta2: %-6.3f",
                            opt_name, (double)opt->learning_rate, (double)opt->beta, (double)opt->beta2);

        printf(ANSI_CYAN "│" ANSI_RESET "  " ANSI_BOLD "Optimizer  : " ANSI_RESET ANSI_GREEN "%-8s" ANSI_RESET
               " │ " ANSI_BOLD "LR: " ANSI_RESET ANSI_YELLOW "%-8.5f" ANSI_RESET
               " │ " ANSI_BOLD "Beta1: " ANSI_RESET ANSI_CYAN "%-6.3f" ANSI_RESET
               " │ " ANSI_BOLD "Beta2: " ANSI_RESET ANSI_CYAN "%-6.3f" ANSI_RESET,
               opt_name, (double)opt->learning_rate, (double)opt->beta, (double)opt->beta2);
    } else {
        opt_cols = snprintf(opt_measure, sizeof(opt_measure), "  Optimizer  : None");
        printf(ANSI_CYAN "│" ANSI_RESET "  " ANSI_BOLD "Optimizer  : " ANSI_RESET ANSI_DIM "None" ANSI_RESET);
    }
    print_padded_end(inner_width, opt_cols);

    printf(ANSI_CYAN "├");
    print_repeat("─", inner_width);
    printf("┤\n" ANSI_RESET);

    if (node->type == LAYER_DENSE && node->dense) {
        const DenseLayer *layer = node->dense;
        if (!show_matrices) {
            print_matrix_summary("Weights",         layer->weights,         ANSI_MAGENTA, inner_width);
            print_matrix_summary("Bias",            layer->bias,            ANSI_MAGENTA, inner_width);
            print_matrix_summary("Pre-Activation",  layer->pre_activation,  ANSI_CYAN,    inner_width);
            print_matrix_summary("Post-Activation", layer->post_activation, ANSI_CYAN,    inner_width);
            print_matrix_summary("Delta (Grad)",    layer->delta,           ANSI_YELLOW,  inner_width);
            print_matrix_summary("Grad dW",         layer->dW,              ANSI_DIM,     inner_width);
            print_matrix_summary("Grad dB",         layer->dB,              ANSI_DIM,     inner_width);
            print_matrix_summary("Grad dX",         layer->dX,              ANSI_DIM,     inner_width);

            printf(ANSI_CYAN "├");
            print_repeat("─", inner_width);
            printf("┤\n" ANSI_RESET);

            print_loss_chart(inner_width);

            printf(ANSI_CYAN ANSI_BOLD "╰");
            print_repeat("─", inner_width);
            printf("╯\n" ANSI_RESET);
        } else {
            printf(ANSI_CYAN ANSI_BOLD "╰");
            print_repeat("─", inner_width);
            printf("╯\n" ANSI_RESET);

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
    } else if (node->type == LAYER_ATTENTION && node->attention) {
        if (!show_matrices) {
            printf(ANSI_CYAN "│" ANSI_RESET "  " ANSI_DIM "Attention Layer metrics" ANSI_RESET);
            print_padded_end(inner_width, 25);

            printf(ANSI_CYAN "├");
            print_repeat("─", inner_width);
            printf("┤\n" ANSI_RESET);

            print_loss_chart(inner_width);

            printf(ANSI_CYAN ANSI_BOLD "╰");
            print_repeat("─", inner_width);
            printf("╯\n" ANSI_RESET);
        } else {
            printf(ANSI_CYAN ANSI_BOLD "╰");
            print_repeat("─", inner_width);
            printf("╯\n" ANSI_RESET);
        }
    }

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