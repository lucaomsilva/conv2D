# Compiler and Flags Configuration (MPICH from the Fedora package)
MPI_BIN     ?= /usr/lib64/mpich/bin
MPICC       ?= $(MPI_BIN)/mpicc
MPIEXEC     ?= $(MPI_BIN)/mpiexec
BASE_CFLAGS ?= -fopt-info-vec-optimized -Wall
COMMON      := -O3 -mavx2 -mfma $(BASE_CFLAGS)
OMP_FLAGS   := $(COMMON) -fopenmp
# Pure MPI: no threads, but keep the omp simd pragmas (AP1 SIMD)
MPI_FLAGS   := $(COMMON) -fopenmp-simd

# Ranks used by the tests (odd count checks the row remainder)
TEST_RANKS  ?= 1 2 3 4

# Directories
SRC_DIR     := src
CONV_DIR    := $(SRC_DIR)/conv
DIST_DIR    := $(SRC_DIR)/dist
TEST_DIR    := tests
BIN_DIR     := bin
SCRIPTS_DIR := scripts

# Source Files
LIB_SRC  := $(CONV_DIR)/conv2d.c $(DIST_DIR)/dist.c
SRC      := $(LIB_SRC) $(SRC_DIR)/main.c
SRC_TEST := $(LIB_SRC) $(TEST_DIR)/test_conv.c

# Format Files
CLANG_FORMAT ?= clang-format
FORMAT_FILES := $(shell find $(SRC_DIR) $(TEST_DIR) -name '*.[ch]')

# Color output
BLUE=\033[0;34m
GREEN=\033[0;32m
YELLOW=\033[0;33m
RED=\033[0;31m
NC=\033[0m # No Color

.DEFAULT_GOAL := help

##@ General

.PHONY: help
help: ## Display this help message
	@echo -e "$(BLUE)Hybrid (MPI and MPI + OpenMP) 2D Convolution Makefile$(NC)"
	@echo ""
	@awk 'BEGIN {FS = ":.*##"; printf "Usage:\n  make $(GREEN)<target>$(NC)\n"} /^[a-zA-Z_0-9\/-]+:.*?##/ { printf "  $(GREEN)%-25s$(NC) %s\n", $$1, $$2 } /^##@/ { printf "\n$(BLUE)%s$(NC)\n", substr($$0, 5) } ' $(MAKEFILE_LIST)
	@echo ""

##@ Build

.PHONY: build
build: ## Compile mpi_pure, hybrid_mpi_omp and their *_full variants (mpiexec -n P bin <N> [T])
	@mkdir -p $(BIN_DIR)
	$(MPICC) $(MPI_FLAGS) $(SRC) -o $(BIN_DIR)/mpi_pure
	$(MPICC) $(MPI_FLAGS) -DCOMM_FULL $(SRC) -o $(BIN_DIR)/mpi_pure_full
	$(MPICC) $(OMP_FLAGS) $(SRC) -o $(BIN_DIR)/hybrid_mpi_omp
	$(MPICC) $(OMP_FLAGS) -DCOMM_FULL $(SRC) -o $(BIN_DIR)/hybrid_mpi_omp_full

##@ Execution & Profiling

.PHONY: run
run: ## Benchmark via scripts/hybrid_mpi.sh (reference, mpi, hybrid, full + weighted)
	@if [ -f "$(BIN_DIR)/hybrid_mpi_omp" ]; then \
		bash $(SCRIPTS_DIR)/hybrid_mpi.sh; \
	else \
		echo -e "$(RED)Error: Binary $(BIN_DIR)/hybrid_mpi_omp not found. Run 'make build' first.$(NC)"; \
		exit 1; \
	fi

##@ Testing & Verification

.PHONY: test
test: test-mpi test-hybrid ## Run all unit tests with mpiexec -n $(TEST_RANKS)

.PHONY: test-mpi
test-mpi: ## Pure MPI tests (sizes x iterations x weights x ranks)
	@mkdir -p $(BIN_DIR)
	$(MPICC) $(MPI_FLAGS) $(SRC_TEST) -o $(BIN_DIR)/test_mpi -lm
	@for p in $(TEST_RANKS); do \
		echo -e "$(YELLOW)Testing Variant: MPI pure, $$p ranks...$(NC)"; \
		$(MPIEXEC) -n $$p ./$(BIN_DIR)/test_mpi || exit 1; \
	done

.PHONY: test-hybrid
test-hybrid: ## MPI + OpenMP tests (also 3 threads per rank)
	@mkdir -p $(BIN_DIR)
	$(MPICC) $(OMP_FLAGS) $(SRC_TEST) -o $(BIN_DIR)/test_hybrid -lm
	@for p in $(TEST_RANKS); do \
		echo -e "$(YELLOW)Testing Variant: MPI + OpenMP, $$p ranks...$(NC)"; \
		$(MPIEXEC) -n $$p ./$(BIN_DIR)/test_hybrid || exit 1; \
	done

##@ Assembly Inspection

.PHONY: asm
asm: ## Generate assembly files (.s) in bin/ for vectorization inspection
	@mkdir -p $(BIN_DIR)
	$(MPICC) $(OMP_FLAGS) -S -fverbose-asm $(CONV_DIR)/conv2d.c -o $(BIN_DIR)/conv2d_hybrid.s
	$(MPICC) $(MPI_FLAGS) -S -fverbose-asm $(CONV_DIR)/conv2d.c -o $(BIN_DIR)/conv2d_mpi.s
	@echo -e "$(GREEN)Assembly files generated in $(BIN_DIR)/$(NC)"

##@ Formatting

.PHONY: format
format: ## Format all .c/.h files in place using the root .clang-format
	$(CLANG_FORMAT) -i $(FORMAT_FILES)
	@echo -e "$(GREEN)Formatted: $(FORMAT_FILES)$(NC)"

.PHONY: format-check
format-check: ## Check .c/.h formatting without modifying files (fails if changes are needed)
	$(CLANG_FORMAT) --dry-run --Werror $(FORMAT_FILES)
	@echo -e "$(GREEN)Formatting OK$(NC)"

##@ Clean

.PHONY: clean
clean: ## Remove build artifacts
	rm -rf $(BIN_DIR)
