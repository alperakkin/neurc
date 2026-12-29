CC        = gcc
NVCC      = nvcc
CUDA     ?= 0

UNAME_S := $(shell uname -s)

ifeq ($(UNAME_S),Darwin)
    OPENBLAS_PREFIX := $(shell brew --prefix openblas 2>/dev/null)
    ifneq ($(OPENBLAS_PREFIX),)
        export PKG_CONFIG_PATH := $(OPENBLAS_PREFIX)/lib/pkgconfig:$(PKG_CONFIG_PATH)
    endif
    SHARED_FLAG = -dynamiclib
else
    SHARED_FLAG = -shared
endif

OPENBLAS_CFLAGS := $(shell pkg-config --cflags openblas 2>/dev/null)
OPENBLAS_LIBS   := $(shell pkg-config --libs openblas 2>/dev/null)

ifeq ($(OPENBLAS_CFLAGS),)
    ifneq ($(OPENBLAS_PREFIX),)
        OPENBLAS_CFLAGS := -I$(OPENBLAS_PREFIX)/include
        OPENBLAS_LIBS   := -L$(OPENBLAS_PREFIX)/lib -lopenblas -Wl,-rpath,$(OPENBLAS_PREFIX)/lib
    endif
endif

CFLAGS      = -Wall -Wextra -O3 -march=native -ffast-math -Iinclude -MMD -MP -fPIC $(OPENBLAS_CFLAGS)
DEBUG_FLAGS = -Wall -Wextra -g -O1 -fsanitize=address -fno-omit-frame-pointer -Iinclude -MMD -MP -fPIC
LDFLAGS     = $(OPENBLAS_LIBS)
LDLIBS      = -lm

SRC_DIR    = src
BUILD_DIR  = build
PYTHON_DIR = python/neurc
SHARED     = $(PYTHON_DIR)/libneurc.so

MAIN     = $(SRC_DIR)/main.c
SRCS     = $(filter-out $(MAIN),$(wildcard $(SRC_DIR)/*.c))
OBJS     = $(patsubst $(SRC_DIR)/%.c,$(BUILD_DIR)/%.o,$(SRCS))
CU_SRCS  = $(wildcard $(SRC_DIR)/*.cu)
CU_OBJS  = $(patsubst $(SRC_DIR)/%.cu,$(BUILD_DIR)/%.cu.o,$(CU_SRCS))
DEPS     = $(OBJS:.o=.d) $(CU_OBJS:.o=.d) $(BUILD_DIR)/main.d
LIB      = $(BUILD_DIR)/libneurc.a
BIN      = $(BUILD_DIR)/neurc

ifeq ($(CUDA),1)
    CFLAGS     += -DNEURC_CUDA_IMPLEMENTATION
    DEBUG_FLAGS += -DNEURC_CUDA_IMPLEMENTATION
    NVCCFLAGS   = -O3 -Xcompiler -fPIC -Iinclude -MMD -MP
    CUDA_LIBS   = -lcudart -lcublas
    ALL_OBJS    = $(OBJS) $(CU_OBJS)
else
    CUDA_LIBS   =
    ALL_OBJS    = $(OBJS)
endif

all: $(BIN)

$(BIN): $(BUILD_DIR)/main.o $(LIB)
	$(CC) $< $(LIB) $(LDFLAGS) $(CUDA_LIBS) $(LDLIBS) -o $@

$(LIB): $(ALL_OBJS)
	ar rcs $@ $^

$(BUILD_DIR)/%.o: $(SRC_DIR)/%.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/%.cu.o: $(SRC_DIR)/%.cu | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR):
	mkdir -p $@

run: $(BIN)
	OMP_NUM_THREADS=$(OMP_NUM_THREADS) ./$(BIN)

debug: CFLAGS  = $(DEBUG_FLAGS) $(OPENBLAS_CFLAGS)
debug: LDFLAGS = -fsanitize=address $(OPENBLAS_LIBS)
debug: clean all

debug-run: debug
	./$(BIN)

shared: $(ALL_OBJS)
	$(CC) $(SHARED_FLAG) $(ALL_OBJS) $(LDFLAGS) $(CUDA_LIBS) $(LDLIBS) -o $(SHARED)

clean:
	rm -rf $(BUILD_DIR)

-include $(DEPS)

.PHONY: all run debug debug-run shared clean