#!/usr/bin/env python3
"""cdna4_verify.py - check toolchain/cdna4_gfx950.inc against LLVM (gfx950).

Every test line in toolchain/cdna4_gfx950_tests.asm is one of:
  <NASM macro call>      ;= <llvm-mc gfx950 assembly>
  <CDNA4_KERNEL_DESC ..> ;~ vgpr=N agpr=N sgpr=N kernarg=N lds=N tgid=0|1

For ';=' lines the script assembles the macro with NASM and the text with
`llvm-mc -mcpu=gfx950 -show-encoding`, and compares the bytes.
For ';~' lines it builds the same kernel descriptor with an LLVM
.amdhsa_kernel block and compares the 64 bytes.

Needs nasm and llvm-mc (AMD LLVM) on PATH, or LLVM_BIN=<dir>.
Exit status 0 = all tests pass.
"""
import argparse
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def tool(name):
    d = os.environ.get("LLVM_BIN")
    return str(Path(d) / name) if d and name != "nasm" else name


def nasm_bytes(inc: Path, body: str, tmp: Path) -> bytes:
    src = tmp / "t.asm"
    out = tmp / "t.bin"
    src.write_text(f'bits 64\n%include "{inc}"\n{body}\nt_next:\n')
    subprocess.run([tool("nasm"), "-f", "bin", str(src), "-o", str(out)],
                   check=True, capture_output=True, text=True)
    return out.read_bytes()


def llvm_encodings(lines, tmp: Path):
    src = tmp / "l.s"
    src.write_text(".text\n" + "\n".join(lines) + "\n")
    r = subprocess.run([tool("llvm-mc"), "-triple=amdgcn-amd-amdhsa", "-mcpu=gfx950",
                        "-show-encoding", str(src)], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit("llvm-mc failed:\n" + r.stderr)
    encs = []
    for ln in r.stdout.splitlines():
        m = re.search(r"encoding: \[([^\]]*)\]", ln)
        if m:
            encs.append(bytes(int(x, 16) for x in m.group(1).split(",")))
    if len(encs) != len(lines):
        sys.exit(f"llvm-mc gave {len(encs)} encodings for {len(lines)} lines")
    return encs


def elf_section(data: bytes, want: str) -> bytes:
    shoff, = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    def sh(i):
        return struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize)
    stro = sh(shstrndx)[4]
    for i in range(shnum):
        s = sh(i)
        name = data[stro + s[0]:data.index(b"\0", stro + s[0])].decode()
        if name == want:
            return data[s[4]:s[4] + s[5]]
    raise KeyError(want)


def llvm_desc(p: dict, tmp: Path) -> bytes:
    vgpr, agpr = p["vgpr"], p["agpr"]
    acc = max(4, (vgpr + 3) & ~3)
    nfv = acc + agpr if agpr else vgpr
    src = tmp / "d.s"
    src.write_text(f""".amdgcn_target "amdgcn-amd-amdhsa--gfx950"
.text
.p2align 8
k:
  s_endpgm
.rodata
.p2align 6
.amdhsa_kernel k
  .amdhsa_next_free_vgpr {nfv}
  .amdhsa_next_free_sgpr {p["sgpr"]}
  .amdhsa_accum_offset {acc}
  .amdhsa_user_sgpr_kernarg_segment_ptr 1
  .amdhsa_system_sgpr_workgroup_id_x {p["tgid"]}
  .amdhsa_kernarg_size {p["kernarg"]}
  .amdhsa_group_segment_fixed_size {p["lds"]}
  .amdhsa_reserve_vcc 0
  .amdhsa_float_denorm_mode_32 3
  .amdhsa_float_denorm_mode_16_64 3
  .amdhsa_dx10_clamp 0
  .amdhsa_ieee_mode 0
.end_amdhsa_kernel
""")
    obj = tmp / "d.o"
    r = subprocess.run([tool("llvm-mc"), "-triple=amdgcn-amd-amdhsa", "-mcpu=gfx950",
                        "-filetype=obj", str(src), "-o", str(obj)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit("llvm-mc (descriptor) failed:\n" + r.stderr)
    return elf_section(obj.read_bytes(), ".rodata")[:64]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", default=str(HERE / "cdna4_gfx950_tests.asm"))
    ap.add_argument("--inc", default=str(HERE / "cdna4_gfx950.inc"))
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    inc = Path(a.inc).resolve()

    ins, descs = [], []
    for n, ln in enumerate(Path(a.tests).read_text().splitlines(), 1):
        if ln.lstrip().startswith(";") or not ln.strip():
            continue
        if ";=" in ln:
            mac, ref = ln.split(";=", 1)
            ins.append((n, mac.strip(), ref.strip()))
        elif ";~" in ln:
            mac, spec = ln.split(";~", 1)
            p = {k: int(v, 0) for k, v in (kv.split("=") for kv in spec.split())}
            descs.append((n, mac.strip(), p))
        else:
            sys.exit(f"line {n}: no ;= or ;~ reference")

    fails = 0
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        encs = llvm_encodings([r for _, _, r in ins], tmp)
        for (n, mac, ref), want in zip(ins, encs):
            got = nasm_bytes(inc, mac, tmp)
            ok = got == want
            fails += not ok
            if a.verbose or not ok:
                print(f"{'ok  ' if ok else 'FAIL'} {n:4d} {mac:44s} {ref}")
                if not ok:
                    print(f"       nasm {got.hex(' ')}\n       llvm {want.hex(' ')}")
        for n, mac, p in descs:
            got = nasm_bytes(inc, mac, tmp)
            want = llvm_desc(p, tmp)
            # +0x10 kernel_code_entry_byte_offset is a relocation in the LLVM
            # object (0 there); NASM writes the real offset. Check it apart.
            entry = int.from_bytes(got[16:24], "little")
            ok = (len(got) == 64 and got[:16] + got[24:] == want[:16] + want[24:]
                  and entry == int(mac.split()[1].rstrip(","), 0))
            fails += not ok
            if a.verbose or not ok:
                print(f"{'ok  ' if ok else 'FAIL'} {n:4d} {mac}")
                if not ok:
                    for off in range(0, 64, 16):
                        print(f"       +{off:02x} nasm {got[off:off+16].hex(' ')}\n"
                              f"           llvm {want[off:off+16].hex(' ')}")
    total = len(ins) + len(descs)
    print(f"cdna4_verify: {total - fails}/{total} pass")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
