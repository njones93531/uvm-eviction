# Makefile for the auto-HELM C core library.
#
# Pure, GPU-free core: builds without CUDA so it can be compiled and tested on
# any machine (AGENT.md Section 5). The CUDA-backed placement wrappers added in
# later steps will need nvcc/cuda_runtime and are kept in a separate target so
# this part stays hardware-free.
#
#   make           build the static library (build/libhelm.a)
#   make test      build and run the GPU-free unit tests
#   make clean     remove build artifacts

CC      ?= cc
CFLAGS  ?= -std=c11 -Wall -Wextra -Wpedantic -O2
INCLUDE := -Iinclude

BUILD   := build
LIB     := $(BUILD)/libhelm.a

SRCS    := $(wildcard src/*.c)
OBJS    := $(patsubst src/%.c,$(BUILD)/%.o,$(SRCS))

TEST_SRCS := $(wildcard tests/*.c)
TEST_BINS := $(patsubst tests/%.c,$(BUILD)/%,$(TEST_SRCS))

.PHONY: all test clean

all: $(LIB)

$(LIB): $(OBJS)
	ar rcs $@ $^

$(BUILD)/%.o: src/%.c | $(BUILD)
	$(CC) $(CFLAGS) $(INCLUDE) -c $< -o $@

$(BUILD)/%: tests/%.c $(LIB) | $(BUILD)
	$(CC) $(CFLAGS) $(INCLUDE) $< $(LIB) -o $@

test: $(TEST_BINS)
	@fail=0; \
	for t in $(TEST_BINS); do \
		echo "== $$t =="; \
		$$t || fail=1; \
	done; \
	exit $$fail

$(BUILD):
	mkdir -p $(BUILD)

clean:
	rm -rf $(BUILD)
