"""Retarget one glibc version requirement of a shared library to an older version the system provides.

Zaratan runs glibc 2.28. vLLM 0.11.0's `_moe_C.abi3.so` (needed for mixture-of-experts models such as
gpt-oss-20b) requires GLIBC_2.29 from libm.so.6 for a single function, `log2`, which glibc 2.28 also exports
(as log2@GLIBC_2.2.5). After `patchelf --clear-symbol-version log2`, the library still carries the version
*requirement* record, and the loader refuses it. This script rewrites that record (in .gnu.version_r) to
require GLIBC_2.2.5 instead: the name offset is pointed at an existing "GLIBC_2.2.5" string in .dynstr and the
hash is replaced. Keep a backup of the original file; rerun after reinstalling vLLM.

  python patch_glibc_verneed.py <lib.so> [GLIBC_2.29] [GLIBC_2.2.5]
"""

import struct
import sys


def elf_hash(name: bytes) -> int:
    h = 0
    for c in name:
        h = (h << 4) + c
        g = h & 0xF0000000
        if g:
            h ^= g >> 24
        h &= ~g
    return h & 0xFFFFFFFF


def main() -> None:
    path = sys.argv[1]
    old = (sys.argv[2] if len(sys.argv) > 2 else "GLIBC_2.29").encode()
    new = (sys.argv[3] if len(sys.argv) > 3 else "GLIBC_2.2.5").encode()
    data = bytearray(open(path, "rb").read())
    assert data[:4] == b"\x7fELF" and data[4] == 2 and data[5] == 1, "expects a little-endian ELF64 file"
    shoff, = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    sections = []
    for i in range(shnum):
        name, kind, _, _, offset, size, link, info = struct.unpack_from("<IIQQQQII", data, shoff + i * shentsize)
        sections.append({"name": name, "type": kind, "offset": offset, "size": size, "link": link, "info": info})
    verneed = next(s for s in sections if s["type"] == 0x6FFFFFFE)  # SHT_GNU_verneed
    dynstr = sections[verneed["link"]]

    def string_at(offset: int) -> bytes:
        start = dynstr["offset"] + offset
        return bytes(data[start : data.index(b"\0", start)])

    table = bytes(data[dynstr["offset"] : dynstr["offset"] + dynstr["size"]])
    at = table.find(b"\0" + new + b"\0")
    if at < 0:
        sys.exit(f"{new.decode()} is not in the library's string table; cannot retarget to it")
    new_offset = at + 1
    patched = 0
    entry = verneed["offset"]
    for _ in range(verneed["info"]):
        _, count, file_name, aux, nxt = struct.unpack_from("<HHIII", data, entry)
        aux_at = entry + aux
        for _ in range(count):
            _, flags, other, name, aux_next = struct.unpack_from("<IHHII", data, aux_at)
            if string_at(name) == old:
                struct.pack_into("<IHHII", data, aux_at, elf_hash(new), flags, other, new_offset, aux_next)
                patched += 1
                print(f"{string_at(file_name).decode()}: {old.decode()} -> {new.decode()}")
            if not aux_next:
                break
            aux_at += aux_next
        if not nxt:
            break
        entry += nxt
    if not patched:
        print(f"no requirement on {old.decode()} found; nothing changed")
        return
    open(path, "wb").write(data)


if __name__ == "__main__":
    main()
