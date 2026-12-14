# kernels/gfx950/bench/Makefile - dispatch-overhead benchmark (gfx950)
BUILD := build
NASMH := nasm -Wall -Werror -w-reloc-rel -w-reloc-abs -I..
all: $(BUILD)/dispatch_bench
$(BUILD):
	mkdir -p $@
$(BUILD)/%.bin: %.asm ../../../toolchain/cdna4_gfx950.inc | $(BUILD)
	nasm -Wall -Werror -f bin $< -o $@
$(BUILD)/kfd.o: ../kfd.asm ../kfd_consts.inc | $(BUILD)
	$(NASMH) -f elf64 $< -o $@
$(BUILD)/dispatch_bench.o: dispatch_bench.asm $(BUILD)/k_empty.bin $(BUILD)/k_store.bin $(BUILD)/k_load.bin | $(BUILD)
	$(NASMH) -f elf64 $< -o $@
$(BUILD)/dispatch_bench: $(BUILD)/dispatch_bench.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $@ $^
