from pathlib import Path
from ctypes import CDLL
from ctypes import c_float, c_uint32, c_char_p, c_void_p, c_bool, POINTER, Structure, CFUNCTYPE, Union, c_double


SHARED_LIB = Path(__file__).parent / "libneurc.so"

if not SHARED_LIB.exists():
    raise FileNotFoundError(f"Neurc library not found: {SHARED_LIB}")


lib = CDLL(SHARED_LIB)

M_FLOAT = c_float
UINT32 = c_uint32
VOID = c_void_p
M_FLOAT_P = POINTER(M_FLOAT)
UINT32_P = POINTER(c_uint32)
CHAR_P = c_char_p
ENUM = UINT32
BOOL = c_bool
DOUBLE = c_double


def _bind(name, restype, argtypes):
    module = getattr(lib, name)
    module.restype = restype
    module.argtypes = argtypes
    return module


HAS_CUDA = hasattr(lib, "cuda_get_cublas_handle")


class CMatrix(Structure):
    _fields_ = [
        ("data", M_FLOAT_P),
        ("row_size", UINT32),
        ("col_size", UINT32),
    ] + (
        [
            ("gpu_data", M_FLOAT_P),
            ("on_gpu", BOOL),
        ]
        if HAS_CUDA
        else []
    )


CMATRIX_P = POINTER(CMatrix)


class CDenseLayer(Structure):
    _fields_ = [
        ("input_count", UINT32),
        ("output_count", UINT32),
        ("batch_size", UINT32),
        ("weights", CMATRIX_P),
        ("bias", CMATRIX_P),
        ("stored_input", CMATRIX_P),
        ("pre_activation", CMATRIX_P),
        ("post_activation", CMATRIX_P),
        ("delta", CMATRIX_P),
        ("dW", CMATRIX_P),
        ("dB", CMATRIX_P),
        ("dX", CMATRIX_P),
        ("vW", CMATRIX_P),
        ("vB", CMATRIX_P),
        ("mW", CMATRIX_P),
        ("mB", CMATRIX_P),
        ("activation", ENUM),
        ("activation_function", CFUNCTYPE(M_FLOAT, M_FLOAT)),
        ("derivative_function", CFUNCTYPE(M_FLOAT, M_FLOAT)),
        ("is_tied", BOOL),
        ("tied_weights", CMATRIX_P),
        ("tied_dW", CMATRIX_P)
    ]


CDENSELAYER_P = POINTER(CDenseLayer)


class CEmbedding(Structure):
    _fields_ = [
        ("vocab_size", UINT32),
        ("dim", UINT32),
        ("table", CMATRIX_P),
        ("dTable", CMATRIX_P),
        ("mTable", CMATRIX_P),
        ("vTable", CMATRIX_P),
        ("ids", UINT32_P),
        ("id_count", UINT32),
        ("id_capacity", UINT32),
        ("context_len", UINT32),
        ("pos_table", CMATRIX_P),
        ("dPos_table", CMATRIX_P),
        ("mPos_table", CMATRIX_P),
        ("vPos_table", CMATRIX_P),
        ("output", CMATRIX_P)

    ]


CEMBEDDING_P = POINTER(CEmbedding)


class CLayerNorm(Structure):
    _fields_ = [
        ("dim", UINT32),
        ("epsilon", M_FLOAT),
        ("gamma", CMATRIX_P),
        ("beta", CMATRIX_P),
        ("dGamma", CMATRIX_P),
        ("dBeta", CMATRIX_P),
        ("mGamma", CMATRIX_P),
        ("vGamma", CMATRIX_P),
        ("mBeta", CMATRIX_P),
        ("vBeta", CMATRIX_P),
        ("norm_out", CMATRIX_P),
        ("inv_std", CMATRIX_P),
        ("output", CMATRIX_P),
        ("dX", CMATRIX_P)
    ]


CLAYERNORM_P = POINTER(CLayerNorm)


class CAttentionLayer(Structure):
    _fields_ = [
        ("activation", ENUM),
        ("embed_dim", UINT32),
        ("batch_size", UINT32),
        ("seq_len", UINT32),
        ("scale", M_FLOAT),
        ("layer_norm", CLAYERNORM_P),
        ("q_proj", CDENSELAYER_P),
        ("k_proj", CDENSELAYER_P),
        ("v_proj", CDENSELAYER_P),
        ("o_proj", CDENSELAYER_P),
        ("P_all", CMATRIX_P),
        ("O_all", CMATRIX_P),
        ("dQ_all", CMATRIX_P),
        ("dK_all", CMATRIX_P),
        ("dV_all", CMATRIX_P),
        ("dX", CMATRIX_P),
        ("Q_b", CMATRIX_P),
        ("K_b", CMATRIX_P),
        ("V_b", CMATRIX_P),
        ("O_b", CMATRIX_P),
        ("dQ_b", CMATRIX_P),
        ("dK_b", CMATRIX_P),
        ("dV_b", CMATRIX_P),
        ("P_b", CMATRIX_P),
        ("S_b", CMATRIX_P),
        ("dP_b", CMATRIX_P),
        ("dS_b", CMATRIX_P),
        ("num_heads", UINT32),
        ("head_dim", UINT32),
        ("Q_h", CMATRIX_P),
        ("K_h", CMATRIX_P),
        ("V_h", CMATRIX_P),
        ("O_h", CMATRIX_P),
        ("dO_h", CMATRIX_P),
        ("dQ_h", CMATRIX_P),
        ("dK_h", CMATRIX_P),
        ("dV_h", CMATRIX_P),

    ]


CATTENTIONLAYER_P = POINTER(CAttentionLayer)


class CFFNLayer(Structure):
    _fields_ = [
        ("activation", ENUM),
        ("embed_dim", UINT32),
        ("hidden_dim", UINT32),
        ("seq_len", UINT32),
        ("batch_size", UINT32),
        ("layer_norm", CLAYERNORM_P),
        ("fc1", CDENSELAYER_P),
        ("fc2", CDENSELAYER_P)
    ]


CFFNLAYER_P = POINTER(CFFNLayer)


class CLayerUnion(Union):
    _fields_ = [
        ("dense", CDENSELAYER_P),
        ("attention", CATTENTIONLAYER_P),
        ("ffn", CFFNLAYER_P)
    ]


class CLayerNode(Structure):
    _anonymous_ = ("data",)
    _fields_ = [
        ("type", ENUM),
        ("data", CLayerUnion),

    ]


CLAYERNODE_P = POINTER(CLayerNode)


class COptimizer(Structure):
    _fields_ = [
        ("type", UINT32),
        ("learning_rate", M_FLOAT),
        ("beta", M_FLOAT),
        ("beta2", M_FLOAT),
        ("epsilon", M_FLOAT),
        ("t", UINT32)
    ]


COPTIMIZER_P = POINTER(COptimizer)


class CNetwork(Structure):
    _fields_ = [
        ("length", UINT32),
        ("batch_size", UINT32),
        ("epoch_size", UINT32),
        ("loss", M_FLOAT),
        ("layers", POINTER(CLAYERNODE_P)),
        ("optimizer", COPTIMIZER_P),
        ("needs_input_grad", BOOL),
        ("embedding", CEMBEDDING_P),
        ("device_type", ENUM)
    ]


CNETWORK_P = POINTER(CNetwork)


class CShape(Structure):
    _fields_ = [
        ("input", UINT32),
        ("output", UINT32),
        ("embed_dim", UINT32),
        ("seq_len", UINT32),
        ("hidden_dim", UINT32),
        ("num_heads", UINT32)
    ]


CHSAPE_P = POINTER(CShape)


class CDataLoader(Structure):
    _fields_ = [
        ("train_x", CMATRIX_P),
        ("train_y", CMATRIX_P),
        ("test_x", CMATRIX_P),
        ("test_y", CMATRIX_P),
    ]


# Matrix Methods
# mat_create(uint32_t rows, uint32_t cols, const m_float * data)
mat_create = _bind("mat_create", POINTER(CMatrix),
                   (UINT32, UINT32, M_FLOAT_P))

CDATALOADER_P = POINTER(CDataLoader)

# void mat_destroy(Matrix *matrix);
mat_destroy = _bind("mat_destroy", None, (POINTER(CMatrix),))

# void mat_multiply_scalar(Matrix *a,  m_float s);
mat_multiply_scalar = _bind("mat_multiply_scalar", None, (CMATRIX_P, M_FLOAT,))

# void mat_gather_embed(const Matrix *table, Matrix *dest, const uint32_t *indices, uint32_t count);
mat_gather_embed = _bind("mat_gather_embed", None, (CMATRIX_P, CMATRIX_P, UINT32_P, UINT32))
# void mat_scatter_add_embed(const Matrix *dOut, Matrix *dTable, const uint32_t *indices, uint32_t count);
mat_scatter_add_embed = _bind("mat_scatter_add_embed", None,
                              (CMATRIX_P, CMATRIX_P, UINT32_P, UINT32))
# void matmul(const Matrix *a, const Matrix *b, Matrix *result);
matmul = _bind("matmul", None, (CMATRIX_P, CMATRIX_P, CMATRIX_P))
# void matmul_a_bt(const Matrix *a, const Matrix *b, Matrix *result);
matmul_a_bt = _bind("matmul_a_bt", None, (CMATRIX_P, CMATRIX_P, CMATRIX_P))
# void matmul_at_b(const Matrix *a, const Matrix *b, Matrix *result);
matmul_at_b = _bind("matmul_at_b", None, (CMATRIX_P, CMATRIX_P, CMATRIX_P))


# Network Methods
# Network *create_network(DeviceType device_type);
create_network = _bind("create_network", CNETWORK_P, (ENUM,))
# void destroy_network(Network *network);
destroy_network = _bind("destroy_network", None, (CNETWORK_P,))
# void set_batch_size(Network *network, uint32_t batch_size);
set_batch_size = _bind("set_batch_size", None, (CNETWORK_P, UINT32,))
# void add_layer(Network *network, Shape shape, Activations activation);
add_layer = _bind("add_layer", None, (CNETWORK_P, CShape, ENUM, ENUM))
#  void set_embedding(Network *network, Embedding* embedding);
set_embedding = _bind("set_embedding", None, (CNETWORK_P, CEMBEDDING_P))
# Matrix *predict(Network *network, const Matrix *input);
predict = _bind("predict", CMATRIX_P,
                (CNETWORK_P, CMATRIX_P))
# m_float evaluate_mse(Network *network, const Matrix *x, const Matrix *y);
evaluate_mse = _bind("evaluate_mse", M_FLOAT, (CNETWORK_P,
                                               CMATRIX_P, CMATRIX_P))
# m_float evaluate_accuracy(Network *network, const Matrix *x, const Matrix *y, m_float threshold);
evaluate_accuracy = _bind("evaluate_accuracy", M_FLOAT,
                          (CNETWORK_P, CMATRIX_P, CMATRIX_P, M_FLOAT))
# uint32_t argmax_row(const Matrix *m, uint32_t row);
argmax_row = _bind("argmax_row", UINT32, (CMATRIX_P, UINT32))
# m_float evaluate_accuracy_argmax(Network *network, const Matrix *x, const Matrix *y);
evaluate_accuracy_argmax = _bind(
    "evaluate_accuracy_argmax", M_FLOAT, (CNETWORK_P, CMATRIX_P, CMATRIX_P))
# void set_optimizer(Network *network, Optimizer *opt);
set_optimizer = _bind("set_optimizer", None, (CNETWORK_P, COPTIMIZER_P))
# void save_model(const char* model_name, Network *Network);
save_model = _bind("save_model", None, (CHAR_P, CNETWORK_P))
# Network *load_model(const char* model_name, DeviceType device_type);
load_model = _bind("load_model", CNETWORK_P, (CHAR_P, ENUM))

# void network_forward(Network *network, Matrix *input);
network_forward = _bind("network_forward", None, (CNETWORK_P, CMATRIX_P))
# void network_backward(Network *network, Matrix *gradient);
network_backward = _bind("network_backward", None, (CNETWORK_P, CMATRIX_P))
# void network_step(Network *network);
network_step = _bind("network_step", None, (CNETWORK_P,))
# Matrix *network_output(Network *network);
network_output = _bind("network_output", CMATRIX_P, (CNETWORK_P,))
# void network_tie_weights(Network *network, Embedding *embed)
network_tie_weights = _bind("network_tie_weights", None, (CNETWORK_P, CEMBEDDING_P))
# void set_learning_rate(Network *network, m_float lr)
set_learning_rate = _bind("set_learning_rate", None, (CNETWORK_P, M_FLOAT))

# Data Loader Methods
# DataLoader *create_dataloader(const char *path,  uint32_t label_col, bool one_hot, uint32_t num_classes, m_float x_scale)
create_dataloader = _bind(
    "create_dataloader", CDATALOADER_P, (CHAR_P, UINT32, BOOL, UINT32, M_FLOAT,))

# void destroy_dataloader(DataLoader *dl);
destroy_dataloader = _bind("destroy_dataloader", None, (CDATALOADER_P,))

# Loss Methods
# m_float mean_square_error(Matrix *output, Matrix *target);
mean_square_error = _bind("mean_square_error", M_FLOAT, (CMATRIX_P, CMATRIX_P))
# m_float softmax_cross_entropy(const Matrix *logit,  Matrix *gradient, const uint32_t *labels);
softmax_cross_entropy = _bind("softmax_cross_entropy", M_FLOAT, (CMATRIX_P, CMATRIX_P, UINT32_P,))
# void gradient_loss(Matrix *output, Matrix *target, Matrix *gradient)
gradient_loss = _bind("gradient_loss", None, (CMATRIX_P, CMATRIX_P, CMATRIX_P))

# UTILS
seed = _bind("seed", None, (UINT32,))
set_num_threads = _bind("set_num_threads", None, (UINT32,))
get_num_threads = _bind("get_num_threads", None, (UINT32,))


# Embeddings
#  Embedding *create_embedding(uint32_t vocab_size, uint32_t dim, uint32_t context_len);
create_embedding = _bind("create_embedding", CEMBEDDING_P, (UINT32, UINT32, UINT32))
# void destroy_embedding(Embedding *embed);
destroy_embedding = _bind("destroy_embedding", None, (CEMBEDDING_P,))

# Matrix *embedding_forward(Embedding *embed, const uint32_t *ids, uint32_t batch_size, uint32_t context_len)
embedding_forward = _bind("embedding_forward", CMATRIX_P, (CEMBEDDING_P, UINT32_P, UINT32, UINT32))
# void embedding_backward(Embedding *embed, const Matrix *dOut);
embedding_backward = _bind("embedding_backward", None, (CEMBEDDING_P, CMATRIX_P))
# void embedding_step(Embedding *embed, const Optimizer *opt, uint32_t batch_size)
embedding_step = _bind("embedding_step", None, (CEMBEDDING_P, COPTIMIZER_P, UINT32))

# print_layer
# void print_network(const Network *network, uint32_t epoch, uint32_t total_epochs, m_float loss, double elapsed_time)
print_network = _bind("print_network", None, (CNETWORK_P, UINT32, UINT32, M_FLOAT, DOUBLE))
training_ui_init = _bind("training_ui_init", None, None)
training_ui_finish = _bind("training_ui_finish", None, None)


# CUDA
# void gpu_init_device()
gpu_init_device = _bind("gpu_init_device", UINT32, ())
# void gpu_free_device()
gpu_free_device = _bind("gpu_free_device", None, ())
