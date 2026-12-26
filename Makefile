
CC        = gcc

UNAME_S := $(shell uname -s)

ifeq ($(UNAME_S),Darwin)
    OPENBLAS_PREFIX := $(shell brew --prefix openblas 2>/dev/null)
    ifneq ($(OPENBLAS_PREFIX),)
        export PKG_CONFIG_PATH := $(OPENBLAS_PREFIX)/lib/pkgconfig:$(PKG_CONFIG_PATH)
    endif
endif

OPENBLAS_CFLAGS := $(shell pkg-config --cflags openblas 2>/dev/null)
OPENBLAS_LIBS   := $(shell pkg-config --libs openblas 2>/dev/null)


ifeq ($(OPENBLAS_CFLAGS),)
    ifneq ($(OPENBLAS_PREFIX),)
        OPENBLAS_CFLAGS := -I$(OPENBLAS_PREFIX)/include
        OPENBLAS_LIBS   := -L$(OPENBLAS_PREFIX)/lib -lopenblas -Wl,-rpath,$(OPENBLAS_PREFIX)/lib
    endif
endif


CFLAGS    = -Wall -Wextra -O3 -march=native -ffast-math -Iinclude -MMD -MP -fPIC $(OPENBLAS_CFLAGS)
LDFLAGS   = $(OPENBLAS_LIBS)
LDLIBS    = -lm



DEBUG_FLAGS = -Wall -Wextra -g -O1 -fsanitize=address -fno-omit-frame-pointer -Iinclude -MMD -MP

SRC_DIR   = src
BUILD_DIR = build
PYTHON_DIR = python/neurc
SHARED = $(PYTHON_DIR)/libneurc.so

MAIN  = $(SRC_DIR)/main.c
SRCS  = $(filter-out $(MAIN),$(wildcard $(SRC_DIR)/*.c))
OBJS  = $(patsubst $(SRC_DIR)/%.c,$(BUILD_DIR)/%.o,$(SRCS))
DEPS  = $(OBJS:.o=.d) $(BUILD_DIR)/main.d
LIB   = $(BUILD_DIR)/libneurc.a
BIN   = $(BUILD_DIR)/neurc

all: $(BIN)

$(BIN): $(BUILD_DIR)/main.o $(LIB)
	$(CC) $< $(LIB) $(LDFLAGS) $(LDLIBS) -o $@

$(LIB): $(OBJS)
	ar rcs $@ $^

$(BUILD_DIR)/%.o: $(SRC_DIR)/%.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR):
	mkdir -p $@

run: $(BIN)
	OMP_NUM_THREADS=$(OMP_NUM_THREADS) ./$(BIN)

debug: CFLAGS  = $(DEBUG_FLAGS) $(OPENBLAS_CFLAGS)
debug: LDFLAGS = -fsanitize=address $(OPENBLAS_LIBS)
debug: clean all

debug-run: debug
	./$(BIN)

shared: $(OBJS)
	$(CC) -shared $(OBJS) $(LDFLAGS) $(LDLIBS) -o $(SHARED)

clean:
	rm -rf $(BUILD_DIR)

-include $(DEPS)

.PHONY: all run debug debug-run shared clean