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


class CMatrix(Structure):
    _fields_ = [
        ("data", M_FLOAT_P),
        ("row_size", UINT32),
        ("col_size", UINT32),
    ]


class CDenseLayer(Structure):
    _fields_ = [
        ("input_count", UINT32),
        ("output_count", UINT32),
        ("batch_size", UINT32),
        ("weights", POINTER(CMatrix)),
        ("bias", POINTER(CMatrix)),
        ("stored_input", POINTER(CMatrix)),
        ("pre_activation", POINTER(CMatrix)),
        ("post_activation", POINTER(CMatrix)),
        ("delta", POINTER(CMatrix)),
        ("dW", POINTER(CMatrix)),
        ("dB", POINTER(CMatrix)),
        ("dX", POINTER(CMatrix)),
        ("vW", POINTER(CMatrix)),
        ("vB", POINTER(CMatrix)),
        ("mW", POINTER(CMatrix)),
        ("mB", POINTER(CMatrix)),
        ("activation_type", ENUM),
        ("activation_function", CFUNCTYPE(M_FLOAT, M_FLOAT)),
        ("derivative_function", CFUNCTYPE(M_FLOAT, M_FLOAT))
    ]


class CAttentionLayer(Structure):
    _fields_ = [
        ("embed_dim", UINT32),
        ("batch_size", UINT32),
        ("seq_len", UINT32),
        ("scale", M_FLOAT),
        ("q_proj", POINTER(CDenseLayer)),
        ("k_proj", POINTER(CDenseLayer)),
        ("v_proj", POINTER(CDenseLayer)),
        ("o_proj", POINTER(CDenseLayer)),
        ("P_all", POINTER(CMatrix)),
        ("O_all", POINTER(CMatrix)),
        ("dQ_all", POINTER(CMatrix)),
        ("dK_all", POINTER(CMatrix)),
        ("dV_all", POINTER(CMatrix)),
        ("dX", POINTER(CMatrix)),
        ("S_b", POINTER(CMatrix)),
        ("dP_b", POINTER(CMatrix)),
        ("dS_b", POINTER(CMatrix)),
        ("K_b_T", POINTER(CMatrix)),
        ("V_b_T", POINTER(CMatrix)),
        ("P_b_T", POINTER(CMatrix)),
        ("dS_b_T", POINTER(CMatrix)),
    ]


class CLayerUnion(Union):
    _fields_ = [
        ("dense", POINTER(CDenseLayer)),
        ("attention", POINTER(CAttentionLayer)),
    ]


class CLayerNode(Structure):
    _anonymous_ = ("data",)
    _fields_ = [
        ("type", ENUM),
        ("data", CLayerUnion),

    ]


class COptimizer(Structure):
    _fields_ = [
        ("type", UINT32),
        ("learning_rate", M_FLOAT),
        ("beta", M_FLOAT),
        ("beta2", M_FLOAT),
        ("epsilon", M_FLOAT),
        ("t", UINT32)
    ]


class CNetwork(Structure):
    _fields_ = [
        ("length", UINT32),
        ("batch_size", UINT32),
        ("epoch_size", UINT32),
        ("loss", M_FLOAT),
        ("layers", POINTER(POINTER(CLayerNode))),
        ("optimizer", POINTER(COptimizer)),
        ("needs_input_grad", BOOL)
    ]


class CShape(Structure):
    _fields_ = [
        ("input", UINT32),
        ("output", UINT32),
        ("embed_dim", UINT32),
        ("seq_len", UINT32),
    ]


# pointer definitions
CNETWORK_P = POINTER(CNetwork)
CMATRIX_P = POINTER(CMatrix)
CHSAPE_P = POINTER(CShape)
COPTIMIZER_P = POINTER(COptimizer)
CLAYERNODE_P = POINTER(CLayerNode)


class CDataLoader(Structure):
    _fields_ = [
        ("train_x", CMATRIX_P),
        ("train_y", CMATRIX_P),
        ("test_x", CMATRIX_P),
        ("test_y", CMATRIX_P),
    ]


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
        ("id_capacity", UINT32)
    ]


CEMBEDDING_P = POINTER(CEmbedding)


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
mat_scatter_add_embed = _bind("mat_scatter_add_embed", None, (CMATRIX_P, CMATRIX_P, UINT32_P, UINT32))


# Network Methods
# Network *create_network();
create_network = _bind("create_network", CNETWORK_P, None)
# void destroy_network(Network *network);
destroy_network = _bind("destroy_network", None, (CNETWORK_P,))
# void set_batch_size(Network *network, uint32_t batch_size);
set_batch_size = _bind("set_batch_size", None, (CNETWORK_P, UINT32,))
# void add_layer(Network *network, Shape shape, Activations activation);
add_layer = _bind("add_layer", None, (CNETWORK_P, CShape, ENUM, ENUM))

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
# Network *load_model(const char* model_name);
load_model = _bind("load_model", CNETWORK_P, (CHAR_P,))

# void network_forward(Network *network, Matrix *input);
network_forward = _bind("network_forward", None, (CNETWORK_P, CMATRIX_P))
# void network_backward(Network *network, Matrix *gradient);
network_backward = _bind("network_backward", None, (CNETWORK_P, CMATRIX_P))
# void network_step(Network *network);
network_step = _bind("network_step", None, (CNETWORK_P,))
# Matrix *network_output(Network *network);
network_output = _bind("network_output", CMATRIX_P, (CNETWORK_P,))


# Data Loader Methods
# DataLoader *create_dataloader(const char *path,  u_int32_t label_col, bool one_hot, uint32_t num_classes, m_float x_scale)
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


def get_num_threads() -> int:
    return _neurc.neurc_get_num_threads()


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
# void print_layer(const LayerNode *node, const Optimizer *opt, uint32_t epoch, uint32_t total_epochs, m_float loss, double elapsed_time, uint32_t show_matrices)
print_layer = _bind("print_layer", None, (CLAYERNODE_P, COPTIMIZER_P, UINT32, UINT32, M_FLOAT, DOUBLE, UINT32))
training_ui_init = _bind("training_ui_init", None, None)
training_ui_finish = _bind("training_ui_finish", None, None)
