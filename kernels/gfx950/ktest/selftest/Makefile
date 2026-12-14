NASM ?= nasm
BUILD := build
all: $(BUILD)/k_red_test.bin
$(BUILD)/%.bin: %.asm ../../../../toolchain/cdna4_gfx950.inc
	@mkdir -p $(BUILD)
	$(NASM) -f bin -Wall -Werror -o $@ $<
clean:
	rm -rf $(BUILD) jobs
