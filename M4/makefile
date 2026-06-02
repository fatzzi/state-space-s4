# Makefile - Milestone 4:  S4D 

# Toolchain
RISCV_PREFIX ?= riscv32-unknown-elf-
CC = $(RISCV_PREFIX)gcc
OBJDUMP = $(RISCV_PREFIX)objdump

# Architecture: RV32IMFV (Integer, Multiply, Float, Vector)
ARCH_FLAGS = -march=rv32imfv -mabi=ilp32f

# Linker settings
LDSCRIPT =veer/link.ld
LDFLAGS = -T $(LDSCRIPT) -nostdlib -static

# Simulator configuration
WHISPER = /home/zonex/VeeR-ISS/build-Linux/whisper
WHISPER_CFG = veer/whisper_riscv.json
WHISPER_FLAGS = --isa rv32imfv --tohost 0xd0580000 --configfile $(WHISPER_CFG) --profileinst profile_vec.csv

# Source files 
SRCS = src/main_vec.s \
       src/hilbert_vec.s \
       src/linear_vec.s \
       src/mathV.s \
       src/gelu.s \
       src/geluV.s \
       src/takelast.s \
       src/fc_softmax.s \
       src/weights.s \
       src/s4d_vec.s \
       data/hilbert_idx.s \
       data/img_data.s

# Output
BUILD_DIR = build
TARGET = $(BUILD_DIR)/s4_vec.elf

# =============================================================================
# Build Rules
# =============================================================================

.PHONY: all clean run validate disasm

all: $(TARGET)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(TARGET): $(SRCS) $(LDSCRIPT) | $(BUILD_DIR)
	$(CC) $(ARCH_FLAGS) $(LDFLAGS) -o $@ $(SRCS)
	@echo "[BUILD] Success: $(TARGET)"

# =============================================================================
# Simulation & Validation
# =============================================================================

run: $(TARGET)
	$(WHISPER) $(WHISPER_FLAGS) $(TARGET) 2>&1 | tee $(BUILD_DIR)/sim.log

validate: $(TARGET)
	python3 scripts/validate_riscv.py

disasm: $(TARGET)
	$(OBJDUMP) -d $(TARGET) > $(BUILD_DIR)/s4_vec_vec.disasm
	@echo "[DISASM] Written to $(BUILD_DIR)/s4_vec.disasm"

# =============================================================================
# Cleanup
# =============================================================================

clean:
	rm -rf $(BUILD_DIR)
	rm -f profile_vec.csv
