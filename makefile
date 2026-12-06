# Makefile for compiling the fvecs project

# Compiler
CC = gcc

# Directories
SRC_DIR = src
OBJ_DIR = obj
HEADER_DIR = headers
TEST_DIR = tests/unit
MOCK_DIR = tests/mocks

# List all .c source files in the source directory
SRC_FILES := $(wildcard $(SRC_DIR)/*.c)

# Test files
TEST_FILES := $(wildcard $(TEST_DIR)/*.c)
TEST_OBJ_FILES := $(TEST_FILES:$(TEST_DIR)/%.c=$(OBJ_DIR)/%.o)

# Executables
TEST_TARGET = run_tests
EXEC = exclude

# # List of files to exclude
EXCLUDE_FILES := $(SRC_DIR)/groundtruth.c $(SRC_DIR)/stitchedVamana.c $(SRC_DIR)/recallStitchedVamana.c $(SRC_DIR)/recallFilteredVamana.c $(SRC_DIR)/vamanaVisualizer.c $(SRC_DIR)/CreateFilteredVamana.c

# # Filter out the excluded files
SRC_FILES := $(filter-out $(EXCLUDE_FILES), $(SRC_FILES))

OBJ_FILES := $(SRC_FILES:$(SRC_DIR)/%.c=$(OBJ_DIR)/%.o)

# Executable name

# Compiler flags (for normal build)
CFLAGS = -mavx2 -O3 -I$(HEADER_DIR) -Wall -Wextra -pthread

# Raylib is used only by the optional live visualizer. Prefer pkg-config when
# the installed development package provides metadata; also support upstream's
# manual Linux install, which installs headers/library but no raylib.pc file.
VISUALIZER_FLAGS = -mavx2 -O3 -I$(HEADER_DIR) -Wall -Wextra -pthread
VISUALIZER_SOURCES = src/vamanaVisualizer.c src/dataset.c src/threadFunctions.c src/graph.c src/timeFunctions.c
RAYLIB_PC_CFLAGS := $(shell command -v pkg-config >/dev/null 2>&1 && pkg-config --cflags raylib 2>/dev/null)
RAYLIB_PC_LIBS := $(shell command -v pkg-config >/dev/null 2>&1 && pkg-config --libs raylib 2>/dev/null)
RAYLIB_HEADER := $(firstword $(wildcard /usr/include/raylib.h /usr/local/include/raylib.h))
RAYLIB_LIBRARY := $(firstword $(wildcard /usr/lib/libraylib.so /usr/lib/libraylib.a /usr/local/lib/libraylib.so /usr/local/lib/libraylib.a /usr/lib/*/libraylib.so /usr/lib/*/libraylib.a))
ifeq ($(strip $(RAYLIB_PC_LIBS)),)
  ifneq ($(and $(RAYLIB_HEADER),$(RAYLIB_LIBRARY)),)
    RAYLIB_CFLAGS := -I$(dir $(RAYLIB_HEADER))
    RAYLIB_LIBS := -L$(dir $(RAYLIB_LIBRARY)) -lraylib -lGL -lm -pthread -ldl -lrt -lX11
  endif
else
  RAYLIB_CFLAGS := $(RAYLIB_PC_CFLAGS)
  RAYLIB_LIBS := $(RAYLIB_PC_LIBS)
endif

# Compiler flags for debug build (-g for debug info, -O0 to disable optimization)
DEBUG_FLAGS = -I$(HEADER_DIR) -Wall -Wextra -g -O0 -pthread

# Linker flags (include -lm to link the math library)
LDFLAGS = -lcheck -lsubunit -lm -pthread

# Default rule (normal build)
all: $(EXEC)


#Rule to link the object files into an executable
$(EXEC): $(OBJ_FILES)
	$(CC) -o $@ $^ $(LDFLAGS)

# Rule to compile source files into object files
$(OBJ_DIR)/%.o: $(SRC_DIR)/%.c
	@mkdir -p $(OBJ_DIR) # Create obj directory if it doesn't exist
	$(CC) $(CFLAGS) -c $< -o $@

recalls: $(SRC_DIR)/dataset.c $(SRC_DIR)/threadFunctions.c $(SRC_DIR)/graph.c $(SRC_DIR)/recallStitchedVamana.c $(SRC_DIR)/recallFunctions.c $(SRC_DIR)/timeFunctions.c
	$(CC) -o recallStitchedVamana $(SRC_DIR)/dataset.c $(SRC_DIR)/threadFunctions.c $(SRC_DIR)/graph.c $(SRC_DIR)/recallStitchedVamana.c $(SRC_DIR)/recallFunctions.c $(SRC_DIR)/timeFunctions.c $(CFLAGS) -lm

recallf: $(SRC_DIR)/dataset.c $(SRC_DIR)/graph.c $(SRC_DIR)/recallFilteredVamana.c
	$(CC) -o recallFilteredVamana $(SRC_DIR)/dataset.c $(SRC_DIR)/graph.c $(SRC_DIR)/recallFilteredVamana.c $(CFLAGS) -lm

stitched: $(SRC_DIR)/dataset.c $(SRC_DIR)/threadFunctions.c $(SRC_DIR)/graph.c $(SRC_DIR)/stitchedVamana.c $(SRC_DIR)/timeFunctions.c
	$(CC) -o stitchedVamana $(SRC_DIR)/dataset.c $(SRC_DIR)/threadFunctions.c $(SRC_DIR)/graph.c $(SRC_DIR)/stitchedVamana.c $(SRC_DIR)/timeFunctions.c $(CFLAGS) -lm

# Interactive 3D visualizer for the real stitched Vamana indexing pipeline.
visualize: vamanaVisualizer

vamanaVisualizer: $(VISUALIZER_SOURCES)
	@test -n "$(RAYLIB_LIBS)" || (echo "Raylib development files are required. Install libraylib-dev or build/install Raylib from source; see README.md."; exit 1)
	$(CC) $(VISUALIZER_FLAGS) $(RAYLIB_CFLAGS) $(VISUALIZER_SOURCES) $(RAYLIB_LIBS) -lm -pthread -o $@

visualize-debug: $(VISUALIZER_SOURCES)
	@test -n "$(RAYLIB_LIBS)" || (echo "Raylib development files are required. Install libraylib-dev or build/install Raylib from source; see README.md."; exit 1)
	$(CC) -mavx2 -g -O0 -I$(HEADER_DIR) -Wall -Wextra -pthread $(RAYLIB_CFLAGS) $(VISUALIZER_SOURCES) $(RAYLIB_LIBS) -lm -pthread -o vamanaVisualizer-debug

#create the  filtered vamana
createFiltered: $(SRC_DIR)/dataset.c $(SRC_DIR)/graph.c $(SRC_DIR)/CreateFilteredVamana.c
	$(CC) -mavx2 -O3 -o createFilteredVamana $(SRC_DIR)/dataset.c $(SRC_DIR)/graph.c $(SRC_DIR)/CreateFilteredVamana.c $(CFLAGS) -lm

# Rule to compile and link the test executable
smth: smth.c $(SRC_DIR)/dataset.c
	$(CC) -o smth smth.c $(SRC_DIR)/dataset.c $(SRC_DIR)/graph.c $(CFLAGS) $(LDFLAGS)

# Rule to compile and link the test executable
test: $(TEST_OBJ_FILES) $(OBJ_FILES)
	@mkdir -p $(OBJ_DIR) # Ensure obj directory exists before compiling test files
	$(CC) $(CFLAGS) $(TEST_OBJ_FILES) $(OBJ_FILES) $(LDFLAGS) -o $(TEST_TARGET)
	./$(TEST_TARGET)

# Compile test files into object files
$(OBJ_DIR)/%.o: $(TEST_DIR)/%.c
	@mkdir -p $(OBJ_DIR) # Ensure obj directory exists for test files
	$(CC) $(CFLAGS) -c $< -o $@

groundtruth: $(SRC_DIR)/groundtruth.c $(SRC_DIR)/dataset.c $(SRC_DIR)/graph.c
	$(CC) -o groundtruth $(SRC_DIR)/groundtruth.c $(SRC_DIR)/dataset.c $(SRC_DIR)/graph.c $(CFLAGS) $(LDFLAGS)

# Clean rule to remove object files and executables
clean:
	rm -rf $(OBJ_DIR)/*.o recallSticthedVamana recallFilteredVamana smth groundtruth output.txt stitchedVamana vamanaVisualizer vamanaVisualizer-debug run_tests

# Phony targets
.PHONY: all debug clean test visualize visualize-debug
