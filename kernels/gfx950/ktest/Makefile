BUILD := build
.PHONY: all clean
all: $(BUILD)/ktest
$(BUILD):
	mkdir -p $@
$(BUILD)/kfd.o: ../kfd.asm ../kfd_consts.inc | $(BUILD)
	nasm -Wall -Werror -w-reloc-rel -w-reloc-abs -I.. -f elf64 $< -o $@
$(BUILD)/ktest.o: ktest.asm ../kfd_consts.inc | $(BUILD)
	nasm -Wall -Werror -w-reloc-rel -w-reloc-abs -I.. -f elf64 $< -o $@
$(BUILD)/ktest: $(BUILD)/ktest.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $@ $^
clean:
	rm -rf $(BUILD)
