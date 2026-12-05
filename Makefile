OMP = 1
OMP_NUM_THREADS = 12



CC        = gcc
CFLAGS    = -Wall -Wextra -O3 -march=native -Iinclude -MMD -MP -fPIC
LDFLAGS   =
LDLIBS    = -lm

ifeq ($(OMP),1)
  ifeq ($(shell uname),Darwin)
    LIBOMP := $(shell brew --prefix libomp)
    CFLAGS  += -Xpreprocessor -fopenmp -I$(LIBOMP)/include
    LDFLAGS += -L$(LIBOMP)/lib -lomp
  else
    CFLAGS  += -fopenmp
    LDFLAGS += -fopenmp
  endif
endif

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
	$(CC) $(LDFLAGS) $< $(LIB) $(LDLIBS) -o $@

$(LIB): $(OBJS)
	ar rcs $@ $^

$(BUILD_DIR)/%.o: $(SRC_DIR)/%.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR):
	mkdir -p $@

run: $(BIN)
	./$(BIN)

# Debug hedefleri
debug: CFLAGS  = $(DEBUG_FLAGS)
debug: LDFLAGS = -fsanitize=address
debug: clean all

debug-run: debug
	./$(BIN)

shared: $(OBJS)
	$(CC) -shared $(OBJS) $(LDFLAGS) $(LDLIBS) -o $(SHARED)

clean:
	rm -rf $(BUILD_DIR)

-include $(DEPS)

.PHONY: all run debug debug-run clean