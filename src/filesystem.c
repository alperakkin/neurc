#include "errors.h"
#include "filesystem.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "network.h"

void get_path(char *model_path, uint32_t path_size, const char *model_name)
{
    if (model_path == NULL || model_name == NULL || path_size == 0) {
        panic("Invalid path arguments", NEURC_INCORRECT_ARGS);
    }

    const char *suffix = ".neurc";
    int written = snprintf(model_path, path_size, "%s%s", model_name, suffix);

    if (written < 0 || (uint32_t)written >= path_size) {
        panic("Given model name is too big (max 256)", NEURC_FILE_ERROR);
    }
}

static void save_dense_params(FILE *fp, const DenseLayer *layer)
{
    uint32_t is_tied = layer->is_tied ? 1u : 0u;
    fwrite(&is_tied, sizeof(uint32_t), 1, fp);

    if (!layer->is_tied) {
        fwrite(&layer->weights->row_size, sizeof(uint32_t), 1, fp);
        fwrite(&layer->weights->col_size, sizeof(uint32_t), 1, fp);
        size_t w_size = get_size(layer->weights);
        fwrite(layer->weights->data, sizeof(m_float), w_size, fp);
    }

    fwrite(&layer->bias->row_size, sizeof(uint32_t), 1, fp);
    fwrite(&layer->bias->col_size, sizeof(uint32_t), 1, fp);
    size_t b_size = get_size(layer->bias);
    fwrite(layer->bias->data, sizeof(m_float), b_size, fp);
}

static void load_dense_params(FILE *fp, DenseLayer *layer)
{
    uint32_t is_tied = 0;
    if (fread(&is_tied, sizeof(is_tied), 1, fp) != 1) {
        fclose(fp);
        panic("Failed to read layer is_tied", NEURC_FILE_ERROR);
    }
    layer->is_tied = (is_tied != 0);

    uint32_t row_size;
    uint32_t col_size;

    if (!is_tied) {
        if (fread(&row_size, sizeof(row_size), 1, fp) != 1) {
            fclose(fp);
            panic("Failed to read weight row_size", NEURC_FILE_ERROR);
        }

        if (fread(&col_size, sizeof(col_size), 1, fp) != 1) {
            fclose(fp);
            panic("Failed to read weight col_size", NEURC_FILE_ERROR);
        }

        Matrix *weights = layer->weights;
        if (weights->row_size != row_size || weights->col_size != col_size) {
            fclose(fp);
            panic("Invalid file format [weight dimensions mismatch]", NEURC_FILE_ERROR);
        }

        size_t w_total = (size_t)row_size * col_size;
        if (fread(weights->data, sizeof(m_float), w_total, fp) != w_total) {
            fclose(fp);
            panic("Failed to read weight data", NEURC_FILE_ERROR);
        }
    }

    if (fread(&row_size, sizeof(row_size), 1, fp) != 1) {
        fclose(fp);
        panic("Failed to read bias row_size", NEURC_FILE_ERROR);
    }

    if (fread(&col_size, sizeof(col_size), 1, fp) != 1) {
        fclose(fp);
        panic("Failed to read bias col_size", NEURC_FILE_ERROR);
    }

    Matrix *bias = layer->bias;
    if (bias->row_size != row_size || bias->col_size != col_size) {
        fclose(fp);
        panic("Invalid file format [bias dimensions mismatch]", NEURC_FILE_ERROR);
    }

    size_t b_total = (size_t)row_size * col_size;
    if (fread(bias->data, sizeof(m_float), b_total, fp) != b_total) {
        fclose(fp);
        panic("Failed to read bias data", NEURC_FILE_ERROR);
    }
}
static void save_layernorm_params(FILE *fp, const LayerNorm *ln)
{
    fwrite(&ln->gamma->row_size, sizeof(uint32_t), 1, fp);
    fwrite(&ln->gamma->col_size, sizeof(uint32_t), 1, fp);
    fwrite(ln->gamma->data, sizeof(m_float), get_size(ln->gamma), fp);

    fwrite(&ln->beta->row_size, sizeof(uint32_t), 1, fp);
    fwrite(&ln->beta->col_size, sizeof(uint32_t), 1, fp);
    fwrite(ln->beta->data, sizeof(m_float), get_size(ln->beta), fp);
}

static void load_layernorm_params(FILE *fp, LayerNorm *ln)
{
    uint32_t row_size, col_size;

    // gamma
    if (fread(&row_size, sizeof(row_size), 1, fp) != 1 ||
        fread(&col_size, sizeof(col_size), 1, fp) != 1) {
        fclose(fp);
        panic("Failed to read layernorm gamma dimensions", NEURC_FILE_ERROR);
    }
    if (ln->gamma->row_size != row_size || ln->gamma->col_size != col_size) {
        fclose(fp);
        panic("Invalid file format [layernorm gamma mismatch]", NEURC_FILE_ERROR);
    }
    size_t g_total = (size_t)row_size * col_size;
    if (fread(ln->gamma->data, sizeof(m_float), g_total, fp) != g_total) {
        fclose(fp);
        panic("Failed to read layernorm gamma data", NEURC_FILE_ERROR);
    }

    // beta
    if (fread(&row_size, sizeof(row_size), 1, fp) != 1 ||
        fread(&col_size, sizeof(col_size), 1, fp) != 1) {
        fclose(fp);
        panic("Failed to read layernorm beta dimensions", NEURC_FILE_ERROR);
    }
    if (ln->beta->row_size != row_size || ln->beta->col_size != col_size) {
        fclose(fp);
        panic("Invalid file format [layernorm beta mismatch]", NEURC_FILE_ERROR);
    }
    size_t b_total = (size_t)row_size * col_size;
    if (fread(ln->beta->data, sizeof(m_float), b_total, fp) != b_total) {
        fclose(fp);
        panic("Failed to read layernorm beta data", NEURC_FILE_ERROR);
    }
}


static void save_embedding_params(FILE *fp, const Embedding *embed)
{
    uint32_t has_embed = (embed != NULL) ? 1u : 0u;
    fwrite(&has_embed, sizeof(uint32_t), 1, fp);

    if (!has_embed) {
        return;
    }

    fwrite(&embed->vocab_size, sizeof(uint32_t), 1, fp);
    fwrite(&embed->dim, sizeof(uint32_t), 1, fp);
    fwrite(&embed->context_len, sizeof(uint32_t), 1, fp);

    // Token embedding: table
    fwrite(&embed->table->row_size, sizeof(uint32_t), 1, fp);
    fwrite(&embed->table->col_size, sizeof(uint32_t), 1, fp);
    size_t t_size = get_size(embed->table);
    fwrite(embed->table->data, sizeof(m_float), t_size, fp);

    // Positional embedding: pos_table
    fwrite(&embed->pos_table->row_size, sizeof(uint32_t), 1, fp);
    fwrite(&embed->pos_table->col_size, sizeof(uint32_t), 1, fp);
    size_t p_size = get_size(embed->pos_table);
    fwrite(embed->pos_table->data, sizeof(m_float), p_size, fp);
}

static Embedding *load_embedding_params(FILE *fp)
{
    uint32_t has_embed = 0;
    if (fread(&has_embed, sizeof(uint32_t), 1, fp) != 1) {
        fclose(fp);
        panic("Failed to read has_embed flag", NEURC_FILE_ERROR);
    }

    if (!has_embed) {
        return NULL;
    }

    uint32_t vocab_size, dim, context_len;
    if (fread(&vocab_size, sizeof(uint32_t), 1, fp) != 1 ||
        fread(&dim, sizeof(uint32_t), 1, fp) != 1 ||
        fread(&context_len, sizeof(uint32_t), 1, fp) != 1) {
        fclose(fp);
        panic("Failed to read embedding metadata", NEURC_FILE_ERROR);
    }

    Embedding *embed = create_embedding(vocab_size, dim, context_len);
    if (embed == NULL) {
        fclose(fp);
        panic("Failed to allocate embedding", NEURC_ALLOC_ERROR);
    }

    uint32_t row_size, col_size;

    // Token embedding: table
    if (fread(&row_size, sizeof(uint32_t), 1, fp) != 1 ||
        fread(&col_size, sizeof(uint32_t), 1, fp) != 1) {
        fclose(fp);
        panic("Failed to read embedding table dimensions", NEURC_FILE_ERROR);
    }
    if (embed->table->row_size != row_size || embed->table->col_size != col_size) {
        fclose(fp);
        panic("Invalid file format [embedding table mismatch]", NEURC_FILE_ERROR);
    }
    size_t t_total = (size_t)row_size * col_size;
    if (fread(embed->table->data, sizeof(m_float), t_total, fp) != t_total) {
        fclose(fp);
        panic("Failed to read embedding table data", NEURC_FILE_ERROR);
    }

    // Positional embedding: pos_table
    if (fread(&row_size, sizeof(uint32_t), 1, fp) != 1 ||
        fread(&col_size, sizeof(uint32_t), 1, fp) != 1) {
        fclose(fp);
        panic("Failed to read pos_table dimensions", NEURC_FILE_ERROR);
    }
    if (embed->pos_table->row_size != row_size || embed->pos_table->col_size != col_size) {
        fclose(fp);
        panic("Invalid file format [pos_table mismatch]", NEURC_FILE_ERROR);
    }
    size_t p_total = (size_t)row_size * col_size;
    if (fread(embed->pos_table->data, sizeof(m_float), p_total, fp) != p_total) {
        fclose(fp);
        panic("Failed to read pos_table data", NEURC_FILE_ERROR);
    }

    return embed;
}

void save_model(const char *model_name, Network *network)
{
    if (network == NULL || network->optimizer == NULL) {
        panic("Invalid network or optimizer", NEURC_INCORRECT_ARGS);
    }

    char model_path[256];
    get_path(model_path, sizeof(model_path), model_name);

    ModelHeader header = {
        .byte_order_mark = BYTE_ORDER_MARK,
        .m_float_size = sizeof(m_float),
        .layer_length = network->length,
        .total_epochs = network->epoch_size,
    };

    memcpy(header.signature, FILE_SIGNATURE, SIG_LEN);
    header.version = VERSION;

    FILE *fp = fopen(model_path, "wb");
    if (fp == NULL) {
        panic("Model file could not be created", NEURC_ALLOC_ERROR);
    }

    uint32_t opt_type = (uint32_t)network->optimizer->type;

    fwrite(header.signature, sizeof(header.signature), 1, fp);
    fwrite(&header.version, sizeof(header.version), 1, fp);
    fwrite(&header.byte_order_mark, sizeof(header.byte_order_mark), 1, fp);
    fwrite(&header.m_float_size, sizeof(header.m_float_size), 1, fp);
    fwrite(&header.layer_length, sizeof(header.layer_length), 1, fp);
    fwrite(&header.total_epochs, sizeof(header.total_epochs), 1, fp);
    fwrite(&opt_type, sizeof(uint32_t), 1, fp);
    fwrite(&network->optimizer->beta, sizeof(m_float), 1, fp);
    fwrite(&network->optimizer->beta2, sizeof(m_float), 1, fp);
    fwrite(&network->optimizer->learning_rate, sizeof(m_float), 1, fp);

    for (uint32_t index = 0; index < network->length; index++) {
        LayerNode *node = network->layers[index];
        uint32_t layer_type = (uint32_t)node->type;
        fwrite(&layer_type, sizeof(uint32_t), 1, fp);

        if (node->type == LAYER_DENSE) {
            DenseLayer *layer = node->dense;
            uint32_t act_type = (uint32_t)layer->activation;
            fwrite(&layer->input_count, sizeof(uint32_t), 1, fp);
            fwrite(&layer->output_count, sizeof(uint32_t), 1, fp);
            fwrite(&act_type, sizeof(uint32_t), 1, fp);
            save_dense_params(fp, layer);
        } else if (node->type == LAYER_ATTENTION) {
            AttentionLayer *attn = node->attention;
            uint32_t act_type = (uint32_t)attn->activation;
            fwrite(&act_type, sizeof(uint32_t), 1, fp);
            fwrite(&attn->embed_dim, sizeof(uint32_t), 1, fp);
            fwrite(&attn->seq_len, sizeof(uint32_t), 1, fp);
            fwrite(&attn->num_heads, sizeof(uint32_t), 1, fp);
            save_layernorm_params(fp, attn->layer_norm);
            save_dense_params(fp, attn->q_proj);
            save_dense_params(fp, attn->k_proj);
            save_dense_params(fp, attn->v_proj);
            save_dense_params(fp, attn->o_proj);
        } else if (node->type == LAYER_FFN) {
            FFNLayer *ffn = node->ffn;
            uint32_t act_type = (uint32_t)ffn->activation;
            fwrite(&act_type, sizeof(uint32_t), 1, fp);
            fwrite(&ffn->embed_dim, sizeof(uint32_t), 1, fp);
            fwrite(&ffn->hidden_dim, sizeof(uint32_t), 1, fp);
            fwrite(&ffn->seq_len, sizeof(uint32_t), 1, fp);
            save_layernorm_params(fp, ffn->layer_norm);
            save_dense_params(fp, ffn->fc1);
            save_dense_params(fp, ffn->fc2);
        } else {
            fclose(fp);
            panic("Unknown layer type while saving model", NEURC_FILE_ERROR);
        }
    }

    char footer[SIG_LEN];
    memcpy(footer, FILE_FOOTER, SIG_LEN);
    fwrite(footer, sizeof(footer), 1, fp);

    if (ferror(fp)) {
        fclose(fp);
        panic("Failed to write model data to file", NEURC_FILE_ERROR);
    }

    save_embedding_params(fp, network->embedding);

    fclose(fp);
}

Network *load_model(const char *model_name, DeviceType device_type)
{
    Network *network = create_network(device_type);
    if (network == NULL) {
        panic("Failed to allocate network", NEURC_ALLOC_ERROR);
    }

    char model_path[256];
    get_path(model_path, sizeof(model_path), model_name);

    FILE *fp = fopen(model_path, "rb");
    if (fp == NULL) {
        panic("Model file could not be opened", NEURC_FILE_ERROR);
    }

    ModelHeader header = {0};

    if (fread(header.signature, sizeof(header.signature), 1, fp) != 1) {
        fclose(fp);
        panic("Failed to read file signature", NEURC_FILE_ERROR);
    }

    if (memcmp(header.signature, FILE_SIGNATURE, SIG_LEN) != 0) {
        fclose(fp);
        panic("Invalid file format [signature]", NEURC_FILE_ERROR);
    }

    if (fread(&header.version, sizeof(header.version), 1, fp) != 1) {
        fclose(fp);
        panic("Failed to read file version", NEURC_FILE_ERROR);
    }

    if (header.version != VERSION) {
        fclose(fp);
        panic("Invalid file format [version]", NEURC_FILE_ERROR);
    }

    if (fread(&header.byte_order_mark, sizeof(header.byte_order_mark), 1, fp) != 1) {
        fclose(fp);
        panic("Failed to read file byte order", NEURC_FILE_ERROR);
    }

    if (header.byte_order_mark != (uint32_t)BYTE_ORDER_MARK) {
        fclose(fp);
        panic("Invalid file format [byte order]", NEURC_FILE_ERROR);
    }

    if (fread(&header.m_float_size, sizeof(header.m_float_size), 1, fp) != 1) {
        fclose(fp);
        panic("Failed to read file data type", NEURC_FILE_ERROR);
    }

    if (header.m_float_size != sizeof(m_float)) {
        fclose(fp);
        panic("Invalid file format [m_float]", NEURC_FILE_ERROR);
    }

    if (fread(&header.layer_length, sizeof(header.layer_length), 1, fp) != 1) {
        fclose(fp);
        panic("Failed to read layer length", NEURC_FILE_ERROR);
    }

    if (fread(&header.total_epochs, sizeof(header.total_epochs), 1, fp) != 1) {
        fclose(fp);
        panic("Failed to read total epochs", NEURC_FILE_ERROR);
    }

    network->epoch_size = header.total_epochs;

    uint32_t opt_type_u32;
    if (fread(&opt_type_u32, sizeof(uint32_t), 1, fp) != 1) {
        fclose(fp);
        panic("Failed to read file optimizer type", NEURC_FILE_ERROR);
    }

    m_float beta;
    if (fread(&beta, sizeof(beta), 1, fp) != 1) {
        fclose(fp);
        panic("Failed to read file optimizer beta", NEURC_FILE_ERROR);
    }

    m_float beta2;
    if (fread(&beta2, sizeof(beta2), 1, fp) != 1) {
        fclose(fp);
        panic("Failed to read file optimizer beta2", NEURC_FILE_ERROR);
    }

    m_float learning_rate;
    if (fread(&learning_rate, sizeof(learning_rate), 1, fp) != 1) {
        fclose(fp);
        panic("Failed to read file optimizer learning rate", NEURC_FILE_ERROR);
    }

    Optimizer *opt = malloc(sizeof(Optimizer));
    if (opt == NULL) {
        fclose(fp);
        panic("Failed to allocate optimizer", NEURC_ALLOC_ERROR);
    }

    opt->type = (OptimizerType)opt_type_u32;
    opt->beta = beta;
    opt->beta2 = beta2;
    opt->learning_rate = learning_rate;
    set_optimizer(network, opt);
    free(opt);

    for (uint32_t index = 0; index < header.layer_length; index++) {
        uint32_t layer_type_u32;
        if (fread(&layer_type_u32, sizeof(layer_type_u32), 1, fp) != 1) {
            fclose(fp);
            panic("Failed to read layer type", NEURC_FILE_ERROR);
        }

        LayerType layer_type = (LayerType)layer_type_u32;

        if (layer_type == LAYER_DENSE) {
            uint32_t input_count;
            if (fread(&input_count, sizeof(input_count), 1, fp) != 1) {
                fclose(fp);
                panic("Failed to read layer input_count", NEURC_FILE_ERROR);
            }

            uint32_t output_count;
            if (fread(&output_count, sizeof(output_count), 1, fp) != 1) {
                fclose(fp);
                panic("Failed to read layer output_count", NEURC_FILE_ERROR);
            }

            uint32_t activation;
            if (fread(&activation, sizeof(activation), 1, fp) != 1) {
                fclose(fp);
                panic("Failed to read layer activation", NEURC_FILE_ERROR);
            }

            add_layer(network, (Shape){.input = input_count, .output = output_count}, (Activations)activation, LAYER_DENSE);
            load_dense_params(fp, network->layers[index]->dense);
        } else if (layer_type == LAYER_ATTENTION) {
            uint32_t activation;
            if (fread(&activation, sizeof(activation), 1, fp) != 1) {
                fclose(fp);
                panic("Failed to read layer activation", NEURC_FILE_ERROR);
            }
            uint32_t embed_dim;
            if (fread(&embed_dim, sizeof(embed_dim), 1, fp) != 1) {
                fclose(fp);
                panic("Failed to read attention embed_dim", NEURC_FILE_ERROR);
            }

            uint32_t seq_len;
            if (fread(&seq_len, sizeof(seq_len), 1, fp) != 1) {
                fclose(fp);
                panic("Failed to read attention seq_len", NEURC_FILE_ERROR);
            }
            uint32_t num_heads;
            if (fread(&num_heads, sizeof(num_heads), 1, fp) != 1) {
                fclose(fp);
                panic("Failed to read attention num_heads", NEURC_FILE_ERROR);
            }

            add_layer(network, (Shape){.embed_dim = embed_dim, .seq_len = seq_len, .num_heads = num_heads}, activation, LAYER_ATTENTION);
            AttentionLayer *attn = network->layers[index]->attention;
            load_layernorm_params(fp, attn->layer_norm);
            load_dense_params(fp, attn->q_proj);
            load_dense_params(fp, attn->k_proj);
            load_dense_params(fp, attn->v_proj);
            load_dense_params(fp, attn->o_proj);
        } else if (layer_type == LAYER_FFN) {
            uint32_t activation;
            if (fread(&activation, sizeof(activation), 1, fp) != 1) {
                fclose(fp);
                panic("Failed to read layer activation", NEURC_FILE_ERROR);
            }
            uint32_t embed_dim;
            if (fread(&embed_dim, sizeof(embed_dim), 1, fp) != 1) {
                fclose(fp);
                panic("Failed to read ffn embed_dim", NEURC_FILE_ERROR);
            }

            uint32_t hidden_dim;
            if (fread(&hidden_dim, sizeof(hidden_dim), 1, fp) != 1) {
                fclose(fp);
                panic("Failed to read ffn hidden_dim", NEURC_FILE_ERROR);
            }

            uint32_t seq_len;
            if (fread(&seq_len, sizeof(seq_len), 1, fp) != 1) {
                fclose(fp);
                panic("Failed to read ffn seq_len", NEURC_FILE_ERROR);
            }

            add_layer(network, (Shape){.embed_dim = embed_dim, .hidden_dim = hidden_dim, .seq_len = seq_len}, activation, LAYER_FFN);
            FFNLayer *ffn = network->layers[index]->ffn;
            load_layernorm_params(fp, ffn->layer_norm);
            load_dense_params(fp, ffn->fc1);
            load_dense_params(fp, ffn->fc2);
        } else {
            fclose(fp);
            panic("Invalid file format [unknown layer type]", NEURC_FILE_ERROR);
        }
    }

    char footer[SIG_LEN];
    if (fread(footer, sizeof(footer), 1, fp) != 1) {
        fclose(fp);
        panic("Failed to read file footer", NEURC_FILE_ERROR);
    }

    if (memcmp(footer, FILE_FOOTER, SIG_LEN) != 0) {
        fclose(fp);
        panic("Invalid footer", NEURC_FILE_ERROR);
    }

    Embedding *embedding = load_embedding_params(fp);
    network->embedding = embedding;
    if (network->embedding != NULL && network->length > 0) {
        LayerNode *last = network->layers[network->length - 1];
        if (last->type == LAYER_DENSE && last->dense->is_tied) {
            network_tie_weights(network, network->embedding);
        }
    }

    fclose(fp);

    return network;
}