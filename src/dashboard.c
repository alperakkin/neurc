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
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &w) == 0 && w.ws_col >= 114) {
        return (int)w.ws_col;
    }
    return 114;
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

static const char *get_activation_name(Activations type) {
    switch (type) {
        case SIGMOID: return "SIGMOID";
        case RELU:    return "RELU";
        case TANH:    return "TANH";
        case SOFTMAX: return "SOFTMAX";
        case LINEAR:  return "LINEAR";
        case GELU:    return "GELU";
        default:      return "UNDEF";
    }
}

void print_activation(Activations type) {
    const char *name = get_activation_name(type);
    if (strcmp(name, "UNDEF") == 0) {
        printf(ANSI_BOLD "Activation : " ANSI_RESET ANSI_RED "Undefined\n" ANSI_RESET);
    } else {
        printf(ANSI_BOLD "Activation : " ANSI_RESET ANSI_GREEN "%s\n" ANSI_RESET, name);
    }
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
        case LAYER_FFN:       return "FFN";
        default:              return "UNKNOWN";
    }
}

static uint32_t get_layer_params(const LayerNode *node) {
    if (!node) return 0;
    if (node->type == LAYER_DENSE && node->dense) {
        uint32_t a = node->dense->input_count;
        uint32_t b = node->dense->output_count;
        return (a * b) + b;
    } else if (node->type == LAYER_ATTENTION && node->attention) {
        uint32_t d = node->attention->embed_dim;
        return 4 * ((d * d) + d) + (2 * d);
    } else if (node->type == LAYER_FFN && node->ffn) {
        uint32_t d = node->ffn->embed_dim;
        uint32_t h = node->ffn->hidden_dim;
        return (d * h) + h + (h * d) + d + (2 * d);
    }
    return 0;
}

static uint32_t get_network_params(const Network *network) {
    if (!network || !network->layers) return 0;
    uint32_t total = 0;
    for (uint32_t i = 0; i < network->length; i++) {
        total += get_layer_params(network->layers[i]);
    }
    return total;
}

static void matrix_stats_update(const Matrix *m, double *sum, double *sq_sum, uint64_t *count, int *has_nan) {
    if (!m || !m->data) return;
    uint32_t total = m->row_size * m->col_size;
    for (uint32_t i = 0; i < total; i++) {
        double val = (double)m->data[i];
        if (isnan(val) || isinf(val)) {
            *has_nan = 1;
            continue;
        }
        *sum += val;
        *sq_sum += val * val;
        (*count)++;
    }
}

static void calc_std_norm(double sum, double sq_sum, uint64_t count, double *out_std, double *out_norm) {
    if (count == 0) {
        *out_std = 0.0;
        *out_norm = 0.0;
        return;
    }
    double mean = sum / (double)count;
    double var = (sq_sum / (double)count) - (mean * mean);
    if (var < 0.0) var = 0.0;
    *out_std = sqrt(var);
    *out_norm = sqrt(sq_sum);
}

static void print_layer_summary_row(uint32_t idx, const LayerNode *node, int inner_width) {
    char measure_buf[256];
    char shape_buf[32];
    const char *name = get_layer_type_name(node->type);
    const char *act_name = "-";
    uint32_t params = get_layer_params(node);

    double w_sum = 0.0, w_sq = 0.0;
    uint64_t w_cnt = 0;
    int w_nan = 0;

    double g_sum = 0.0, g_sq = 0.0;
    uint64_t g_cnt = 0;
    int g_nan = 0;

    if (node->type == LAYER_DENSE && node->dense) {
        snprintf(shape_buf, sizeof(shape_buf), "%ux%u", node->dense->input_count, node->dense->output_count);
        act_name = get_activation_name(node->dense->activation);
        const Matrix *W = node->dense->is_tied ? node->dense->tied_weights : node->dense->weights;
        const Matrix *dW = node->dense->is_tied ? node->dense->tied_dW : node->dense->dW;
        matrix_stats_update(W, &w_sum, &w_sq, &w_cnt, &w_nan);
        matrix_stats_update(dW, &g_sum, &g_sq, &g_cnt, &g_nan);
    } else if (node->type == LAYER_ATTENTION && node->attention) {
        snprintf(shape_buf, sizeof(shape_buf), "%ux%u", node->attention->embed_dim, node->attention->seq_len);
        act_name =get_activation_name(node->attention->activation);
        matrix_stats_update(node->attention->q_proj->weights, &w_sum, &w_sq, &w_cnt, &w_nan);
        matrix_stats_update(node->attention->k_proj->weights, &w_sum, &w_sq, &w_cnt, &w_nan);
        matrix_stats_update(node->attention->v_proj->weights, &w_sum, &w_sq, &w_cnt, &w_nan);
        matrix_stats_update(node->attention->o_proj->weights, &w_sum, &w_sq, &w_cnt, &w_nan);
        matrix_stats_update(node->attention->q_proj->dW, &g_sum, &g_sq, &g_cnt, &g_nan);
        matrix_stats_update(node->attention->k_proj->dW, &g_sum, &g_sq, &g_cnt, &g_nan);
        matrix_stats_update(node->attention->v_proj->dW, &g_sum, &g_sq, &g_cnt, &g_nan);
        matrix_stats_update(node->attention->o_proj->dW, &g_sum, &g_sq, &g_cnt, &g_nan);
    } else if (node->type == LAYER_FFN && node->ffn) {
        snprintf(shape_buf, sizeof(shape_buf), "%ux%u", node->ffn->embed_dim, node->ffn->hidden_dim);
        act_name =get_activation_name(node->ffn->activation);
        matrix_stats_update(node->ffn->fc1->weights, &w_sum, &w_sq, &w_cnt, &w_nan);
        matrix_stats_update(node->ffn->fc2->weights, &w_sum, &w_sq, &w_cnt, &w_nan);
        matrix_stats_update(node->ffn->fc1->dW, &g_sum, &g_sq, &g_cnt, &g_nan);
        matrix_stats_update(node->ffn->fc2->dW, &g_sum, &g_sq, &g_cnt, &g_nan);
    } else {
        snprintf(shape_buf, sizeof(shape_buf), "-");
    }

    double w_std = 0.0, w_norm = 0.0;
    double g_std = 0.0, g_norm = 0.0;
    calc_std_norm(w_sum, w_sq, w_cnt, &w_std, &w_norm);
    calc_std_norm(g_sum, g_sq, g_cnt, &g_std, &g_norm);

    const char *flag = (w_nan || g_nan) ? " [!NaN!]" : "";

    char w_buf[40];
    char g_buf[40];
    snprintf(w_buf, sizeof(w_buf), "%8.4f / %9.4f", w_std, w_norm);
    snprintf(g_buf, sizeof(g_buf), "%8.4f / %9.4f", g_std, g_norm);

    int cols = snprintf(measure_buf, sizeof(measure_buf),
                        "  #%02u %-9s | %-9s | %-7s | %7u | %-20s | %-20s%s",
                        idx, name, shape_buf, act_name, params, w_buf, g_buf, flag);

    printf(ANSI_CYAN "│" ANSI_RESET "  " ANSI_DIM "#%02u" ANSI_RESET " " ANSI_MAGENTA "%-9s" ANSI_RESET
           " │ " ANSI_CYAN "%-9s" ANSI_RESET
           " │ " ANSI_GREEN "%-7s" ANSI_RESET
           " │ " ANSI_YELLOW "%7u" ANSI_RESET
           " │ %-20s │ %-20s",
           idx, name, shape_buf, act_name, params, w_buf, g_buf);

    if (w_nan || g_nan) {
        printf(ANSI_RED ANSI_BOLD " [!NaN!]" ANSI_RESET);
    }

    print_padded_end(inner_width, cols);
}

static void format_duration(char *buf, size_t size, double seconds) {
    if (seconds < 0.0 || isnan(seconds) || isinf(seconds)) {
        snprintf(buf, size, "--:--");
        return;
    }
    uint32_t total = (uint32_t)seconds;
    uint32_t h = total / 3600;
    uint32_t m = (total % 3600) / 60;
    uint32_t s = total % 60;
    if (h > 0) {
        snprintf(buf, size, "%uh %02um %02us", h, m, s);
    } else {
        snprintf(buf, size, "%02um %02us", m, s);
    }
}

static void print_progress_bar(uint32_t current_epoch, uint32_t total_epochs, double elapsed_time, int inner_width) {
    char eta_buf[32];
    if (current_epoch > 0 && current_epoch < total_epochs) {
        double eta_sec = (elapsed_time / (double)current_epoch) * (double)(total_epochs - current_epoch);
        format_duration(eta_buf, sizeof(eta_buf), eta_sec);
    } else if (current_epoch >= total_epochs && total_epochs > 0) {
        snprintf(eta_buf, sizeof(eta_buf), "00m 00s");
    } else {
        snprintf(eta_buf, sizeof(eta_buf), "--:--");
    }

    char suffix[96];
    m_float progress = (total_epochs > 0) ? (m_float)current_epoch / (m_float)total_epochs : 0.0;
    if (progress > 1.0) progress = 1.0;

    int suffix_cols = snprintf(suffix, sizeof(suffix), "] %5.1f%% (%u/%u) ETA: %s  ",
                               (double)(progress * 100.0), current_epoch, total_epochs, eta_buf);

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
    printf(ANSI_RESET ANSI_CYAN "] " ANSI_BOLD ANSI_YELLOW "%5.1f%%" ANSI_RESET " (%u/%u) ETA: " ANSI_CYAN "%s" ANSI_RESET "  ",
           (double)(progress * 100.0), current_epoch, total_epochs, eta_buf);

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

void print_network(const Network *network, uint32_t epoch, uint32_t total_epochs, m_float loss, double elapsed_time) {
    if (!network || network->length == 0 || !network->layers) {
        printf(ANSI_RED "[Error: NULL or Empty Network]\n" ANSI_RESET);
        return;
    }

    const Optimizer *opt = network->optimizer;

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

    uint32_t total_params = get_network_params(network);

    printf(ANSI_CYAN ANSI_BOLD "╭");
    print_repeat("─", inner_width);
    printf("╮\n" ANSI_RESET);

    char header_measure[256];
    int header_cols = snprintf(header_measure, sizeof(header_measure),
                               " LAYERS: %-3u | EPOCH: %-6u | LOSS: %-12.6f | Params: %-9u | Threads: %-3d | Time: %.2fs",
                               network->length, epoch, (double)loss, total_params, num_threads, elapsed_time);

    printf(ANSI_CYAN ANSI_BOLD "│" ANSI_RESET " LAYERS: %-3u │ EPOCH: %-6u │ LOSS: ",
           network->length, epoch);
    if (isnan(loss) || isinf(loss)) {
        printf(ANSI_RED "%-12.6f" ANSI_RESET, (double)loss);
    } else {
        printf(ANSI_YELLOW "%-12.6f" ANSI_RESET, (double)loss);
    }
    printf(" │ Params: %-9u │ Threads: " ANSI_MAGENTA "%-3d" ANSI_RESET " │ Time: " ANSI_CYAN "%.2fs" ANSI_RESET,
           total_params, num_threads, elapsed_time);
    print_padded_end(inner_width, header_cols);

    printf(ANSI_CYAN "├");
    print_repeat("─", inner_width);
    printf("┤\n" ANSI_RESET);

    print_progress_bar(epoch, total_epochs, elapsed_time, inner_width);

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

    char tbl_hdr[256];
    int tbl_cols = snprintf(tbl_hdr, sizeof(tbl_hdr),
                            "  %-13s | %-9s | %-7s | %7s | %-20s | %-20s",
                            "Layer", "Shape", "Act", "Params", "W (std / norm)", "dW (std / norm)");
    printf(ANSI_CYAN "│" ANSI_RESET "  " ANSI_BOLD "%-13s" ANSI_RESET
           " │ " ANSI_BOLD "%-9s" ANSI_RESET
           " │ " ANSI_BOLD "%-7s" ANSI_RESET
           " │ " ANSI_BOLD "%7s" ANSI_RESET
           " │ " ANSI_BOLD "%-20s" ANSI_RESET
           " │ " ANSI_BOLD "%-20s" ANSI_RESET,
           "Layer", "Shape", "Act", "Params", "W (std / norm)", "dW (std / norm)");
    print_padded_end(inner_width, tbl_cols);

    for (uint32_t i = 0; i < network->length; i++) {
        print_layer_summary_row(i, network->layers[i], inner_width);
    }

    printf(ANSI_CYAN "├");
    print_repeat("─", inner_width);
    printf("┤\n" ANSI_RESET);

    print_loss_chart(inner_width);

    printf(ANSI_CYAN ANSI_BOLD "╰");
    print_repeat("─", inner_width);
    printf("╯\n" ANSI_RESET);

    fflush(stdout);
}

void mat_print_limit(const Matrix *m, uint32_t max_rows) {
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