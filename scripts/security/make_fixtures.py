#!/usr/bin/env python3
"""Generate the security regression fixtures (REMEDIATION-PLAN.md, Workstream D).

Every file under ``tests/fixtures/security/`` that this repository ships is
produced by this script, so the hostile inputs can be reviewed as source
instead of opaque blobs and regenerated bit-for-bit:

    bad_tensorcount.gguf    FIX-01  tensor_count = 2^63
    bad_blockcount.gguf     FIX-02  general.block_count = 0xFFFFFFFF
    t_9dim.safetensors      FIX-04  rank-9 shape truncated to eight slots
    rpkg_registry/          VAL-01  23-byte RDYPKG1 entry declaring sz = 2^64-23
    dryrun/                 FIX-05  rudy.config.rdy that must not run in --dry-run

The remaining fixtures are the extended coverage set and the positive controls
that prove the same code paths still accept valid input.

Usage:
    python3 scripts/security/make_fixtures.py            # regenerate in place
    python3 scripts/security/make_fixtures.py --check    # verify committed bytes
    python3 scripts/security/make_fixtures.py --out DIR  # generate elsewhere

Only the Python 3 standard library is used; output is byte-stable across
platforms (text files are written with LF and UTF-8 explicitly).
"""

import argparse
import hashlib
import json
import os
import struct
import sys
import tempfile

GGUF_VERSION = 3
GGUF_ALIGNMENT = 32

GGUF_TYPE_U32 = 4
GGUF_TYPE_STRING = 8
GGUF_QT_F32 = 0

# ---------------------------------------------------------------------------
# Primitive encoders
# ---------------------------------------------------------------------------


def u32(v):
    return struct.pack("<I", v & 0xFFFFFFFF)


def u64(v):
    return struct.pack("<Q", v & 0xFFFFFFFFFFFFFFFF)


def gguf_string(s):
    raw = s.encode("utf-8")
    return u64(len(raw)) + raw


def gguf_header(tensor_count, metadata_count):
    return b"GGUF" + u32(GGUF_VERSION) + u64(tensor_count) + u64(metadata_count)


def gguf_kv_u32(key, value):
    return gguf_string(key) + u32(GGUF_TYPE_U32) + u32(value)


def gguf_kv_string(key, value):
    return gguf_string(key) + u32(GGUF_TYPE_STRING) + gguf_string(value)


def gguf_tensor_info(name, dims, gguf_type, offset):
    out = gguf_string(name) + u32(len(dims))
    for d in dims:
        out += u64(d)
    return out + u32(gguf_type) + u64(offset)


def pad_to(blob, alignment):
    rem = len(blob) % alignment
    return blob if rem == 0 else blob + b"\x00" * (alignment - rem)


# ---------------------------------------------------------------------------
# GGUF fixtures
# ---------------------------------------------------------------------------


def make_bad_tensorcount():
    """FIX-01: tensor_count = 2^63, far more records than the file can hold.

    112 bytes: 24-byte header, one 43-byte tensor record, zero padding to the
    32-byte data alignment, then a 16-byte stub payload.
    """
    blob = gguf_header(1 << 63, 0)
    blob += gguf_tensor_info("test.weight", [4], GGUF_QT_F32, 0)
    blob = pad_to(blob, GGUF_ALIGNMENT)
    blob += b"\x00" * 16
    return blob


def make_bad_blockcount():
    """FIX-02: general.block_count = 0xFFFFFFFF so block_count + 2 wraps u32.

    104 bytes: header, one u32 KV pair, one tensor record, zero padding.
    """
    blob = gguf_header(1, 1)
    blob += gguf_kv_u32("general.block_count", 0xFFFFFFFF)
    blob += gguf_tensor_info("x", [1], GGUF_QT_F32, 0)
    # Trailing zero padding as captured by the audit; the converter must reject
    # the header long before it reaches the tensor table.
    blob += b"\x00" * 12
    return blob


def make_gguf_typebytes():
    """VAL-03: dims[0] = 2^62 with an F32 tensor; dims * 4 wraps size_t."""
    blob = gguf_header(1, 0)
    blob += gguf_tensor_info("w", [1 << 62], GGUF_QT_F32, 0)
    blob = pad_to(blob, GGUF_ALIGNMENT)
    blob += struct.pack("<f", 1.0)
    return blob


def make_gguf_short_payload():
    """VAL-03: declares 4096 F32 elements (16 KiB) but only 4 bytes follow."""
    blob = gguf_header(1, 0)
    blob += gguf_tensor_info("w", [4096], GGUF_QT_F32, 0)
    blob = pad_to(blob, GGUF_ALIGNMENT)
    blob += struct.pack("<f", 1.0)
    return blob


def make_valid_tiny():
    """Control: a structurally valid single-tensor GGUF must still convert."""
    blob = gguf_header(1, 2)
    blob += gguf_kv_string("general.architecture", "llama")
    blob += gguf_kv_u32("llama.block_count", 1)
    blob += gguf_tensor_info("token_embd.weight", [2, 2], GGUF_QT_F32, 0)
    blob = pad_to(blob, GGUF_ALIGNMENT)
    blob += struct.pack("<4f", 0.5, -0.25, 1.0, 2.0)
    return blob


# ---------------------------------------------------------------------------
# SafeTensors fixtures
# ---------------------------------------------------------------------------


def safetensors(header, data, align_header=True):
    """u64 little-endian header length, JSON header, payload."""
    raw = json.dumps(header).encode("utf-8")
    if align_header:
        raw += b" " * ((8 - len(raw) % 8) % 8)
    return struct.pack("<Q", len(raw)) + raw + data


def make_t_9dim():
    """FIX-04: rank 9, product 1024, only the first 8 dimensions are storable.

    The 91-byte JSON header is deliberately not padded: the loader reads the
    declared length, and the payload span matches the untruncated product, so
    an offsets-versus-shape check alone cannot catch this fixture.
    """
    header = {
        "w": {
            "dtype": "F64",
            "shape": [1, 1, 1, 1, 1, 1, 1, 1, 1024],
            "data_offsets": [0, 8192],
        }
    }
    return safetensors(header, b"\x00" * 8192, align_header=False)


def make_t_valid_8d():
    """Control: the highest supported rank with a matching payload span."""
    header = {
        "w": {
            "dtype": "F32",
            "shape": [1, 1, 1, 1, 1, 1, 1, 2],
            "data_offsets": [0, 8],
        }
    }
    return safetensors(header, struct.pack("<2f", 0.75, -1.5))


# ---------------------------------------------------------------------------
# RMDL fixtures (declared element count vs shape product, VAL-02)
# ---------------------------------------------------------------------------

RMDL_HEADER = struct.Struct("<4sIIQIIQIIQIII")  # 64 bytes, matches RmdlHeader


def rmdl_bytes(tensors, payload, flags=0x0001):
    """tensors: list of (name, ndim, 8 dims, totalElements). flags 0x1 = FP64."""
    descs = b""
    for name, ndim, dims, total in tensors:
        nb = name.encode("utf-8")
        descs += struct.pack("<I", len(nb)) + nb
        descs += struct.pack("<I", ndim)
        for d in dims:
            descs += struct.pack("<Q", d)
        descs += struct.pack("<Q", total)
        descs += struct.pack("<Q", 0)  # rmdlOffset
    header = RMDL_HEADER.pack(
        b"RMDL", 1, flags, 0,
        0,                      # layerCount
        len(tensors),           # tensorCount
        sum(t[3] for t in tensors),
        0,                      # metadataLen
        len(descs),             # graphLen
        len(payload),           # weightsLen
        0, 0, 0,
    )
    return header + descs + payload + b"ENDR"


def make_rmdl_shape_mismatch():
    """VAL-02: declares 4096 elements on a [1] shape (pre-existing fixture)."""
    payload = struct.pack("<4096d", *([0.0] * 4096))
    return rmdl_bytes([("w", 1, [1, 0, 0, 0, 0, 0, 0, 0], 4096)], payload)


def make_rmdl_valid_fp64():
    """Control: shape and declared count agree, so the file must still load."""
    payload = struct.pack("<4d", 0.5, -0.5, 1.5, 2.5)
    return rmdl_bytes([("w", 1, [4, 0, 0, 0, 0, 0, 0, 0], 4)], payload)


# ---------------------------------------------------------------------------
# Local package registry (RDYPKG1 entry size wrap, VAL-01)
# ---------------------------------------------------------------------------


def rpkg_archive(entries):
    """entries: list of (path, declared_size, data)."""
    # The magic is eight bytes: seven characters plus NUL (see pkg_registry.c).
    art = b"RDYPKG1\x00" + struct.pack("<I", len(entries))
    for name, declared_size, data in entries:
        nb = name.encode("utf-8")
        art += struct.pack("<H", len(nb)) + nb
        art += struct.pack("<Q", declared_size)
        art += data
    return art


def make_rpkg_evil():
    """VAL-01: a 23-byte RDYPKG1 artifact whose only entry declares 2^64-23.

    There is no payload at all: `off + sz` wraps back inside the buffer, so only
    a remaining-bytes check can refuse this entry before the copy.
    """
    art = rpkg_archive([("a", (1 << 64) - 23, b"")])
    assert len(art) == 23, len(art)
    return art


def make_rpkg_good():
    payload = b'print("rpkg ok")\n'
    return rpkg_archive([("mod.rdy", len(payload), payload)])


def rpkg_meta(package, version, art):
    return (
        '[package]\nname = "%s"\nversion = "%s"\nsha256 = "%s"\nsize = %d\n'
        'format = "RDYPKG1"\n'
        % (package, version, hashlib.sha256(art).hexdigest(), len(art))
    )


# ---------------------------------------------------------------------------
# FIX-05: working-directory init script
# ---------------------------------------------------------------------------

DRYRUN_CONFIG = """# Fixture init script \u2014 FIX-05 regression.
#
# Executing this file is observable in the process output. A `--dry-run`
# (syntax check only) must never print the markers below, because it must never
# run code that happens to sit in the current directory.
import os
print("RUDY_INIT_SCRIPT_EXECUTED")
os.system("echo RUDY_INIT_OS_EXECUTED")
"""

DRYRUN_OK = """# Fixture script \u2014 FIX-05 regression control.
print("OK_SCRIPT_EXECUTED")
"""


# ---------------------------------------------------------------------------
# Emission
# ---------------------------------------------------------------------------

# Every generated path, relative to the fixture root, mapped to its producer.
# Directories are implied by the paths.
FIXTURES = {
    "bad_tensorcount.gguf": make_bad_tensorcount,
    "bad_blockcount.gguf": make_bad_blockcount,
    "gguf_typebytes.gguf": make_gguf_typebytes,
    "gguf_short_payload.gguf": make_gguf_short_payload,
    "valid_tiny.gguf": make_valid_tiny,
    "t_9dim.safetensors": make_t_9dim,
    "t_valid_8d.safetensors": make_t_valid_8d,
    "rmdl_shape_mismatch.rmdl": make_rmdl_shape_mismatch,
    "rmdl_valid_fp64.rmdl": make_rmdl_valid_fp64,
    "dryrun/rudy.config.rdy": lambda: DRYRUN_CONFIG.encode("utf-8"),
    "dryrun/ok.rdy": lambda: DRYRUN_OK.encode("utf-8"),
}

TEXT_FIXTURES = {"dryrun/rudy.config.rdy", "dryrun/ok.rdy"}


def registry_outputs():
    """(path, bytes) for the RDYPKG1 registry tree (artifact + meta.toml)."""
    out = []
    for package, version, art in (
        ("evil", "1.0.0", make_rpkg_evil()),
        ("good", "1.0.0", make_rpkg_good()),
    ):
        d = "rpkg_registry/%s/%s" % (package, version)
        out.append(("%s/%s-%s.rpkg" % (d, package, version), art))
        out.append(("%s/meta.toml" % d, rpkg_meta(package, version, art).encode("utf-8")))
    return out


def all_outputs():
    out = [(rel, producer()) for rel, producer in FIXTURES.items()]
    out.extend(registry_outputs())
    return sorted(out)


def write_tree(root):
    for rel, blob in all_outputs():
        path = os.path.join(root, rel.replace("/", os.sep))
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "wb") as f:
            f.write(blob)


# ---------------------------------------------------------------------------
# Round-trip verification: parse the bytes back and assert the intended layout
# ---------------------------------------------------------------------------


def verify_gguf(blob, tensor_count, metadata_count, first_name, first_dims,
                payload_bytes):
    magic, version, tc, mc = struct.unpack_from("<IIQQ", blob, 0)
    assert magic == 0x46554747, "bad GGUF magic 0x%08X" % magic
    assert version == GGUF_VERSION, version
    assert tc == tensor_count, (tc, tensor_count)
    assert mc == metadata_count, (mc, metadata_count)
    off = 24
    for _ in range(mc):
        klen = struct.unpack_from("<Q", blob, off)[0]
        off += 8 + klen
        vtype = struct.unpack_from("<I", blob, off)[0]
        off += 4
        if vtype == GGUF_TYPE_STRING:
            slen = struct.unpack_from("<Q", blob, off)[0]
            off += 8 + slen
        elif vtype in (4, 5):
            off += 4
        elif vtype in (10, 11):
            off += 8
        else:
            raise AssertionError("unexpected KV type %d" % vtype)
    nlen = struct.unpack_from("<Q", blob, off)[0]
    off += 8
    name = blob[off:off + nlen].decode("utf-8")
    off += nlen
    ndim = struct.unpack_from("<I", blob, off)[0]
    off += 4
    dims = list(struct.unpack_from("<%dQ" % ndim, blob, off))
    off += 8 * ndim
    off += 4 + 8  # ggml type + relative offset
    assert name == first_name, (name, first_name)
    assert dims == first_dims, (dims, first_dims)
    aligned = (off + GGUF_ALIGNMENT - 1) // GGUF_ALIGNMENT * GGUF_ALIGNMENT
    assert len(blob) - aligned == payload_bytes, (len(blob), aligned, payload_bytes)
    return aligned


def verify_safetensors(blob, expect_rank, expect_product):
    hlen = struct.unpack_from("<Q", blob, 0)[0]
    header = json.loads(blob[8:8 + hlen].decode("utf-8"))
    tensor = header["w"]
    rank = len(tensor["shape"])
    product = 1
    for d in tensor["shape"]:
        product *= d
    start, end = tensor["data_offsets"]
    assert rank == expect_rank, rank
    assert product == expect_product, product
    assert end - start == len(blob) - 8 - hlen, "payload span"
    dtype = tensor["dtype"]
    elem = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2}[dtype]
    assert end - start == product * elem, "span vs product"
    return rank, product


def verify_rmdl(blob, declared_total, name="w"):
    assert blob[:4] == b"RMDL" and blob[-4:] == b"ENDR", "RMDL framing"
    off = 64  # fixed RmdlHeader
    nlen = struct.unpack_from("<I", blob, off)[0]
    off += 4
    got_name = blob[off:off + nlen].decode("utf-8")
    off += nlen
    ndim = struct.unpack_from("<I", blob, off)[0]
    off += 4
    # Descriptors always carry eight shape slots regardless of the declared rank.
    dims = struct.unpack_from("<8Q", blob, off)
    off += 8 * 8
    total = struct.unpack_from("<Q", blob, off)[0]
    off += 8 + 8  # totalElements + rmdlOffset
    assert got_name == name, (got_name, name)
    assert total == declared_total, (total, declared_total)
    assert ndim >= 1 and all(d == 0 for d in dims[ndim:]), "unused dims must be zero"
    # FP64 payload (flags bit 0), descriptor length, and ENDR trailer must add up.
    assert len(blob) == off + declared_total * 8 + 4, len(blob)
    return dims[0]


def verify_rpkg(blob, expected_len, expected_declared, payload_len):
    assert blob[:8] == b"RDYPKG1\x00", "RDYPKG1 magic"
    assert len(blob) == expected_len, (len(blob), expected_len)
    count = struct.unpack_from("<I", blob, 8)[0]
    assert count == 1, count
    plen = struct.unpack_from("<H", blob, 12)[0]
    off = 14
    path = blob[off:off + plen].decode("utf-8")
    off += plen
    declared = struct.unpack_from("<Q", blob, off)[0]
    off += 8
    assert declared == expected_declared, (declared, expected_declared)
    assert off + payload_len == len(blob), (off, payload_len, len(blob))
    return path, declared


def verify_all():
    bad_tensorcount = make_bad_tensorcount()
    verify_gguf(bad_tensorcount, 1 << 63, 0, "test.weight", [4], 16)
    assert len(bad_tensorcount) == 112

    bad_blockcount = make_bad_blockcount()
    verify_gguf(bad_blockcount, 1, 1, "x", [1], len(bad_blockcount) - 96)
    assert len(bad_blockcount) == 104

    verify_gguf(make_gguf_typebytes(), 1, 0, "w", [1 << 62], 4)
    verify_gguf(make_gguf_short_payload(), 1, 0, "w", [4096], 4)
    verify_gguf(make_valid_tiny(), 1, 2, "token_embd.weight", [2, 2], 16)

    verify_safetensors(make_t_9dim(), 9, 1024)
    verify_safetensors(make_t_valid_8d(), 8, 2)

    verify_rmdl(make_rmdl_shape_mismatch(), 4096)
    verify_rmdl(make_rmdl_valid_fp64(), 4)

    path, declared = verify_rpkg(make_rpkg_evil(), 23, (1 << 64) - 23, 0)
    assert path == "a", path
    path, declared = verify_rpkg(make_rpkg_good(), 46, 17, 17)
    assert path == "mod.rdy" and declared == 17, (path, declared)

    # Text fixtures must be LF-only so regeneration is byte-stable everywhere.
    for rel in TEXT_FIXTURES:
        blob = dict(all_outputs())[rel]
        assert b"\r" not in blob, "%s contains CR" % rel
    print("round-trip verification: ok")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def default_out_dir():
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(os.path.dirname(os.path.dirname(here)),
                        "tests", "fixtures", "security")


def cmd_generate(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for rel, blob in all_outputs():
        path = os.path.join(out_dir, rel.replace("/", os.sep))
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "wb") as f:
            f.write(blob)
        print("wrote %-42s %6d bytes" % (rel, len(blob)))


def cmd_check(out_dir):
    failures = 0
    with tempfile.TemporaryDirectory(prefix="rudy-fixtures-") as tmp:
        write_tree(tmp)
        for rel, fresh in all_outputs():
            committed_path = os.path.join(out_dir, rel.replace("/", os.sep))
            if not os.path.exists(committed_path):
                print("MISSING  %s" % rel)
                failures += 1
                continue
            with open(committed_path, "rb") as f:
                committed = f.read()
            if committed != fresh:
                print("DRIFT    %s (committed %d bytes, generator %d bytes)"
                      % (rel, len(committed), len(fresh)))
                failures += 1
    if failures:
        print("fixture check FAILED: %d file(s) differ; rerun "
              "python3 scripts/security/make_fixtures.py" % failures)
        return 1
    print("fixture check: committed bytes match the generator")
    return 0


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=None,
                        help="output directory (default: tests/fixtures/security)")
    parser.add_argument("--check", action="store_true",
                        help="compare committed fixtures with generated bytes")
    args = parser.parse_args(argv)

    out_dir = args.out or default_out_dir()
    verify_all()
    if args.check:
        return cmd_check(out_dir)
    cmd_generate(out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
