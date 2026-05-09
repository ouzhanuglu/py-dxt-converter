#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[Wii] Coraline
  .dxt <-> BMP
Requirements:
  pip install -U pillow
Usage:
# ./*.dxt -> ./*.dxt.bmp
  script.py
# filename.dxt -> filename.dxt.bmp
  script.py filename.dxt
# filename.dxt.bmp + filename.dxt (header) -> filename.dxt
  script.py filename.dxt.bmp
Useful Tool:
  Color quantizer - http://x128.ho.ua/color-quantizer.html
"""
__version__ = "1.1"
__author__  = "infval"


import sys
from pathlib import Path
from struct import unpack
from collections import OrderedDict

from PIL import Image

HEADER_SIZE = 0x80
MAX_DIMENSION = 16384
PALETTE_SIZE = 256 * 4


def _c8_tiled_size(w, h):
    tiles_x = (w + 7) // 8
    tiles_y = (h + 3) // 4
    return tiles_x * tiles_y * 32


def _decode_dimension(raw_value):
    """
    Decode a dimension byte from the header.
    Some files store log2(size), others store literal size.
    """
    if raw_value == 0:
        raise ValueError("Invalid dimension byte 0 in header.")

    # Legacy files: width/height stored as exponents.
    if raw_value <= 15:
        value = 1 << raw_value
    else:
        # Other files: width/height stored as literal bytes.
        value = raw_value

    if value <= 0 or value > MAX_DIMENSION:
        raise ValueError(f"Unsupported decoded dimension: {value}.")
    return value


def _read_dimensions(path):
    with open(path, "rb") as f:
        f.seek(0x0A)
        raw_w, raw_h = unpack("<BB", f.read(2))
    w = _decode_dimension(raw_w)
    h = _decode_dimension(raw_h)
    return w, h


def _read_layout(path):
    w, h = _read_dimensions(path)
    file_size = path.stat().st_size
    image_size = _c8_tiled_size(w, h)
    expected_pal_offset = HEADER_SIZE + image_size

    if expected_pal_offset + PALETTE_SIZE <= file_size:
        # Standard layout: image indices followed by palette.
        pal_offset = expected_pal_offset
    elif file_size >= HEADER_SIZE + PALETTE_SIZE:
        # Variant layout: palette located at file end.
        pal_offset = file_size - PALETTE_SIZE
    else:
        raise ValueError(f"File too small for indexed texture + palette: {path}")

    if HEADER_SIZE + image_size > file_size:
        raise ValueError(
            f"Image index data out of range for {path}: {w}x{h} requires {image_size} bytes."
        )
    if pal_offset + PALETTE_SIZE > file_size:
        raise ValueError(f"Palette data out of range for {path}.")

    return w, h, pal_offset


def _rgb565_to_rgba(c):
    r = ((c >> 11) & 0x1F) * 255 // 31
    g = ((c >> 5) & 0x3F) * 255 // 63
    b = (c & 0x1F) * 255 // 31
    return (r, g, b, 255)


def _decode_dxt1_rgba(data, w, h):
    block_w = (w + 3) // 4
    block_h = (h + 3) // 4
    expected = block_w * block_h * 8
    if len(data) < expected:
        raise ValueError(f"DXT1 payload too short: got {len(data)}, need {expected}.")

    out = bytearray(w * h * 4)
    off = 0
    for by in range(block_h):
        for bx in range(block_w):
            c0, c1, bits = unpack("<HHI", data[off:off + 8])
            off += 8

            c = [_rgb565_to_rgba(c0), _rgb565_to_rgba(c1), None, None]
            if c0 > c1:
                c[2] = (
                    (2 * c[0][0] + c[1][0]) // 3,
                    (2 * c[0][1] + c[1][1]) // 3,
                    (2 * c[0][2] + c[1][2]) // 3,
                    255,
                )
                c[3] = (
                    (c[0][0] + 2 * c[1][0]) // 3,
                    (c[0][1] + 2 * c[1][1]) // 3,
                    (c[0][2] + 2 * c[1][2]) // 3,
                    255,
                )
            else:
                c[2] = (
                    (c[0][0] + c[1][0]) // 2,
                    (c[0][1] + c[1][1]) // 2,
                    (c[0][2] + c[1][2]) // 2,
                    255,
                )
                c[3] = (0, 0, 0, 0)

            for py in range(4):
                for px in range(4):
                    x = bx * 4 + px
                    y = by * 4 + py
                    if x >= w or y >= h:
                        continue
                    sel = (bits >> (2 * (py * 4 + px))) & 0x3
                    p = (y * w + x) * 4
                    out[p:p + 4] = bytes(c[sel])

    return Image.frombytes("RGBA", (w, h), bytes(out))


def _decode_dxt3_rgba(data, w, h):
    block_w = (w + 3) // 4
    block_h = (h + 3) // 4
    expected = block_w * block_h * 16
    if len(data) < expected:
        raise ValueError(f"DXT3 payload too short: got {len(data)}, need {expected}.")

    out = bytearray(w * h * 4)
    off = 0
    for by in range(block_h):
        for bx in range(block_w):
            alpha_bits = unpack("<Q", data[off:off + 8])[0]
            c0, c1, bits = unpack("<HHI", data[off + 8:off + 16])
            off += 16

            c = [_rgb565_to_rgba(c0), _rgb565_to_rgba(c1), None, None]
            c[2] = (
                (2 * c[0][0] + c[1][0]) // 3,
                (2 * c[0][1] + c[1][1]) // 3,
                (2 * c[0][2] + c[1][2]) // 3,
                255,
            )
            c[3] = (
                (c[0][0] + 2 * c[1][0]) // 3,
                (c[0][1] + 2 * c[1][1]) // 3,
                (c[0][2] + 2 * c[1][2]) // 3,
                255,
            )

            for py in range(4):
                for px in range(4):
                    x = bx * 4 + px
                    y = by * 4 + py
                    if x >= w or y >= h:
                        continue

                    a4 = (alpha_bits >> (4 * (py * 4 + px))) & 0xF
                    a = a4 * 17
                    sel = (bits >> (2 * (py * 4 + px))) & 0x3
                    rgb = c[sel]
                    p = (y * w + x) * 4
                    out[p:p + 4] = bytes((rgb[0], rgb[1], rgb[2], a))

    return Image.frombytes("RGBA", (w, h), bytes(out))


def _decode_dxt5_rgba(data, w, h):
    block_w = (w + 3) // 4
    block_h = (h + 3) // 4
    expected = block_w * block_h * 16
    if len(data) < expected:
        raise ValueError(f"DXT5 payload too short: got {len(data)}, need {expected}.")

    out = bytearray(w * h * 4)
    off = 0
    for by in range(block_h):
        for bx in range(block_w):
            a0 = data[off]
            a1 = data[off + 1]
            alpha_idx = int.from_bytes(data[off + 2:off + 8], "little")
            c0, c1, bits = unpack("<HHI", data[off + 8:off + 16])
            off += 16

            at = [a0, a1]
            if a0 > a1:
                at += [
                    (6 * a0 + 1 * a1) // 7,
                    (5 * a0 + 2 * a1) // 7,
                    (4 * a0 + 3 * a1) // 7,
                    (3 * a0 + 4 * a1) // 7,
                    (2 * a0 + 5 * a1) // 7,
                    (1 * a0 + 6 * a1) // 7,
                ]
            else:
                at += [
                    (4 * a0 + 1 * a1) // 5,
                    (3 * a0 + 2 * a1) // 5,
                    (2 * a0 + 3 * a1) // 5,
                    (1 * a0 + 4 * a1) // 5,
                    0,
                    255,
                ]

            c = [_rgb565_to_rgba(c0), _rgb565_to_rgba(c1), None, None]
            if c0 > c1:
                c[2] = (
                    (2 * c[0][0] + c[1][0]) // 3,
                    (2 * c[0][1] + c[1][1]) // 3,
                    (2 * c[0][2] + c[1][2]) // 3,
                    255,
                )
                c[3] = (
                    (c[0][0] + 2 * c[1][0]) // 3,
                    (c[0][1] + 2 * c[1][1]) // 3,
                    (c[0][2] + 2 * c[1][2]) // 3,
                    255,
                )
            else:
                c[2] = (
                    (c[0][0] + c[1][0]) // 2,
                    (c[0][1] + c[1][1]) // 2,
                    (c[0][2] + c[1][2]) // 2,
                    255,
                )
                c[3] = (0, 0, 0, 0)

            for py in range(4):
                for px in range(4):
                    x = bx * 4 + px
                    y = by * 4 + py
                    if x >= w or y >= h:
                        continue

                    a_sel = (alpha_idx >> (3 * (py * 4 + px))) & 0x7
                    a = at[a_sel]
                    sel = (bits >> (2 * (py * 4 + px))) & 0x3
                    rgb = c[sel]
                    p = (y * w + x) * 4
                    out[p:p + 4] = bytes((rgb[0], rgb[1], rgb[2], a))

    return Image.frombytes("RGBA", (w, h), bytes(out))


def _decode_c8_rgba(index_data, palette_data, w, h):
    if len(palette_data) < PALETTE_SIZE:
        raise ValueError(
            f"C8 palette too short: got {len(palette_data)}, need {PALETTE_SIZE}."
        )

    pal = []
    for i in range(256):
        p = i * 2
        pal.append(
            (
                palette_data[p + 1],         # R
                palette_data[p + 0],         # G
                palette_data[p + 1 + 0x200], # B
                palette_data[p + 0 + 0x200], # A
            )
        )

    tw = 8
    th = 4
    bytes_in_tile = tw * th
    bytes_in_row = w * th

    out = bytearray(w * h * 4)
    x = 0
    y = 0
    for i in range(w * h):
        idx = i // bytes_in_row * bytes_in_row
        idx += x // tw * bytes_in_tile
        idx += (y % th) * tw + x % tw
        if idx >= len(index_data):
            raise ValueError(f"C8 index out of range: {idx} >= {len(index_data)}")
        c = pal[index_data[idx]]
        p = (y * w + x) * 4
        out[p:p + 4] = bytes(c)
        x += 1
        if x == w:
            x = 0
            y += 1

    return Image.frombytes("RGBA", (w, h), bytes(out))


def _read_dxtntf(path):
    b = path.read_bytes()
    if len(b) < 32:
        raise ValueError("File too small for DXTNTF.")

    path_len = b[0]
    hdr = 1 + path_len
    if hdr + 23 > len(b):
        raise ValueError("Corrupt DXTNTF header.")
    if b[hdr:hdr + 6] != b"DXTNTF":
        raise ValueError("Not a DXTNTF file.")

    dim_pow = b[hdr + 6]
    if dim_pow == 0 or dim_pow > 15:
        raise ValueError(f"Unsupported DXTNTF dimension exponent: {dim_pow}")
    exp_w = exp_h = 1 << dim_pow
    field_w = unpack("<I", b[hdr + 7:hdr + 11])[0]
    field_h = unpack("<I", b[hdr + 11:hdr + 15])[0]

    # DXTNTF fields here are little-endian.
    fmt = unpack("<I", b[hdr + 15:hdr + 19])[0]
    has_mips = unpack("<I", b[hdr + 19:hdr + 23])[0] != 0
    data = b[hdr + 23:]

    w, h = exp_w, exp_h
    if field_w > 0 and field_h > 0 and field_w <= MAX_DIMENSION and field_h <= MAX_DIMENSION:
        # Some DXTNTF files store true dimensions in u32 fields, while others use exponent.
        # Pick dimensions that best match available payload.
        if fmt == 0x15:
            exp_need = exp_w * exp_h * 4
            field_need = field_w * field_h * 4
            if len(data) < exp_need <= MAX_DIMENSION * MAX_DIMENSION * 4 and len(data) >= field_need:
                w, h = field_w, field_h
        elif fmt == 0x16:
            exp_rgba = exp_w * exp_h * 4
            field_rgba = field_w * field_h * 4
            exp_c8 = _c8_tiled_size(exp_w, exp_h) + PALETTE_SIZE
            field_c8 = _c8_tiled_size(field_w, field_h) + PALETTE_SIZE
            field_c8_with_pad = field_c8 + 64

            # Prefer field dimensions when payload clearly matches them.
            if len(data) == field_rgba or len(data) == field_c8 or len(data) == field_c8_with_pad:
                w, h = field_w, field_h
            elif len(data) != exp_rgba and len(data) < exp_c8 and len(data) >= field_rgba:
                w, h = field_w, field_h

    if fmt == 0x15:
        expected = w * h * 4
        if len(data) < expected:
            raise ValueError(
                f"DXTNTF RGBA payload too short: got {len(data)}, need {expected}."
            )
        return Image.frombytes("RGBA", (w, h), data[:expected])

    if fmt == 0x16:
        rgba_size = w * h * 4
        if len(data) == rgba_size:
            # Some fmt 0x16 files are raw RGBA8888 blocks.
            return Image.frombytes("RGBA", (w, h), data)

        image_size = _c8_tiled_size(w, h)
        # Some fmt 0x16 files prepend 64 bytes before C8 data.
        if len(data) >= 64 + image_size + PALETTE_SIZE:
            c8_off = 64
        elif len(data) >= image_size + PALETTE_SIZE:
            c8_off = 0
        else:
            raise ValueError(
                f"DXTNTF C8 payload too short: got {len(data)}, need at least {image_size + PALETTE_SIZE}."
            )
        idx = data[c8_off:c8_off + image_size]
        pal = data[c8_off + image_size:c8_off + image_size + PALETTE_SIZE]
        return _decode_c8_rgba(idx, pal, w, h)

    if fmt in (0x19, 0x1A):
        if has_mips:
            # Keep only top mip level for BMP export.
            top_size = ((w + 3) // 4) * ((h + 3) // 4) * 8
            data = data[:top_size]
        return _decode_dxt1_rgba(data, w, h)

    raise ValueError(f"Unsupported DXTNTF format code: 0x{fmt:X}")


def _read_ntf(path):
    b = path.read_bytes()
    if len(b) < 24:
        raise ValueError("File too small for NTF.")
    if b[4:7] != b"NTF":
        raise ValueError("Not an NTF file.")

    w = unpack("<I", b[8:12])[0]
    h = unpack("<I", b[12:16])[0]
    fmt_bytes = b[16:20]
    fmt = unpack("<I", fmt_bytes)[0]
    has_mips = unpack("<I", b[20:24])[0] != 0
    data = b[24:]

    if w == 0 or h == 0 or w > MAX_DIMENSION or h > MAX_DIMENSION:
        raise ValueError(f"Unsupported NTF dimensions: {w}x{h}")

    if fmt == 0x15:
        expected = w * h * 4
        if len(data) < expected:
            raise ValueError(f"NTF RGBA payload too short: got {len(data)}, need {expected}.")
        # NTF 0x15 stores raw RGBA8888.
        return Image.frombytes("RGBA", (w, h), data[:expected])

    if fmt == 0x16:
        rgba_size = w * h * 4
        if len(data) >= rgba_size:
            # Common NTF fmt 0x16 variant: raw RGBA8888.
            return Image.frombytes("RGBA", (w, h), data[:rgba_size])

        image_size = _c8_tiled_size(w, h)
        if len(data) >= image_size + PALETTE_SIZE:
            idx = data[:image_size]
            pal = data[image_size:image_size + PALETTE_SIZE]
            return _decode_c8_rgba(idx, pal, w, h)
        raise ValueError(
            f"Unsupported NTF fmt 0x16 payload size: got {len(data)}, need {rgba_size} or at least {image_size + PALETTE_SIZE}."
        )

    if fmt in (0x19, 0x1A) or fmt_bytes == b"DXT1":
        if has_mips:
            top_size = ((w + 3) // 4) * ((h + 3) // 4) * 8
            data = data[:top_size]
        return _decode_dxt1_rgba(data, w, h)
    if fmt_bytes == b"DXT3":
        if has_mips:
            top_size = ((w + 3) // 4) * ((h + 3) // 4) * 16
            data = data[:top_size]
        return _decode_dxt3_rgba(data, w, h)
    if fmt_bytes == b"DXT5":
        if has_mips:
            top_size = ((w + 3) // 4) * ((h + 3) // 4) * 16
            data = data[:top_size]
        return _decode_dxt5_rgba(data, w, h)

    raise ValueError(f"Unsupported NTF format code: 0x{fmt:X}")


def _read_raw_rgba(path):
    """
    Raw RGBA8888 variant with a 44-byte header:
    [0x00]: u16 = 0
    [0x02]: u16 = 2  (magic / version)
    [0x04-0x0B]: zeros
    [0x0C]: u16 = width
    [0x0E]: u16 = height
    [0x10]: u16 = format flags (e.g. 0x0820)
    [0x12-0x2B]: zeros
    [0x2C]: raw RGBA8888 pixel data (w * h * 4 bytes)
    """
    RAW_RGBA_HEADER = 44
    b = path.read_bytes()
    if len(b) < RAW_RGBA_HEADER:
        raise ValueError("File too small for raw-RGBA header.")
    if b[0] != 0 or b[1] != 0 or b[2] != 2 or b[3] != 0:
        raise ValueError("Not a raw-RGBA file (magic mismatch).")

    w = unpack("<H", b[0x0C:0x0E])[0]
    h = unpack("<H", b[0x0E:0x10])[0]
    if w == 0 or h == 0 or w > MAX_DIMENSION or h > MAX_DIMENSION:
        raise ValueError(f"Unsupported raw-RGBA dimensions: {w}x{h}")

    expected = w * h * 4
    data = b[RAW_RGBA_HEADER:]
    if len(data) < expected:
        raise ValueError(
            f"Raw-RGBA payload too short: got {len(data)}, need {expected}."
        )
    return Image.frombytes("RGBA", (w, h), data[:expected])


def _read_path_ntf(path):
    """
    Path-prefixed NTF variant:
    [path_len:u8][path bytes...]['NTF'][ver:u8][w:u32][h:u32][fmt:u32][mips:u32][data...]
    """
    b = path.read_bytes()
    marker = b.find(b"NTF")
    if marker < 0:
        raise ValueError("Not a path-prefixed NTF file.")
    if marker + 20 > len(b):
        raise ValueError("Corrupt path-prefixed NTF header.")

    w = unpack("<I", b[marker + 4:marker + 8])[0]
    h = unpack("<I", b[marker + 8:marker + 12])[0]
    fmt_bytes = b[marker + 12:marker + 16]
    fmt = unpack("<I", fmt_bytes)[0]
    has_mips = unpack("<I", b[marker + 16:marker + 20])[0] != 0
    data = b[marker + 20:]

    if w == 0 or h == 0 or w > MAX_DIMENSION or h > MAX_DIMENSION:
        raise ValueError(f"Unsupported path-NTF dimensions: {w}x{h}")

    if fmt == 0x15:
        need = w * h * 4
        if len(data) < need:
            raise ValueError(f"Path-NTF RGBA payload too short: got {len(data)}, need {need}.")
        return Image.frombytes("RGBA", (w, h), data[:need])

    if fmt == 0x16:
        rgba_size = w * h * 4
        if len(data) >= rgba_size:
            return Image.frombytes("RGBA", (w, h), data[:rgba_size])

        image_size = _c8_tiled_size(w, h)
        if len(data) >= image_size + PALETTE_SIZE:
            idx = data[:image_size]
            pal = data[image_size:image_size + PALETTE_SIZE]
            return _decode_c8_rgba(idx, pal, w, h)
        raise ValueError(f"Unsupported path-NTF fmt 0x16 payload size: got {len(data)}.")

    if fmt in (0x19, 0x1A) or fmt_bytes == b"DXT1":
        if has_mips:
            top_size = ((w + 3) // 4) * ((h + 3) // 4) * 8
            data = data[:top_size]
        return _decode_dxt1_rgba(data, w, h)

    if fmt_bytes == b"DXT3":
        if has_mips:
            top_size = ((w + 3) // 4) * ((h + 3) // 4) * 16
            data = data[:top_size]
        return _decode_dxt3_rgba(data, w, h)

    if fmt_bytes == b"DXT5":
        if has_mips:
            top_size = ((w + 3) // 4) * ((h + 3) // 4) * 16
            data = data[:top_size]
        return _decode_dxt5_rgba(data, w, h)

    raise ValueError(f"Unsupported path-NTF format code: 0x{fmt:X}")

class Texture:
    """
    [Wii] Color Index 8-bits (C8) + Palette RGBA8
    """

    def __init__(self, path, offset, w, h, pal_offset):
        self.path = path
        self.offset = offset
        self.w = w
        self.h = h
        self.pal_offset = pal_offset

    def to_bmp(self, bmp_path):
        im = Image.new("RGBA", (self.w, self.h))
        pixels = im.load()

        with open(self.path, "rb") as f:
            f.seek(self.offset)
            b = f.read(_c8_tiled_size(self.w, self.h))

            f.seek(self.pal_offset)
            b_pal = f.read(PALETTE_SIZE)
            if len(b_pal) < PALETTE_SIZE:
                raise ValueError(
                    f"Palette read is too short ({len(b_pal)} bytes) for {self.path}."
                )

            pal = []
            for i in range(256):
                index = i * 2
                pal.append((b_pal[index+1],        # R
                            b_pal[index+0],        # G
                            b_pal[index+1+0x200],  # B
                            b_pal[index+0+0x200])) # A

            tw = 8
            th = 4
            bytes_in_tile = tw * th
            bytes_in_row = self.w * th

            x = 0
            y = 0
            for i in range(self.w * self.h):
                index = i // bytes_in_row * bytes_in_row
                index += x // tw * bytes_in_tile
                index += (y % th) * tw + x % tw

                c = b[index]
                pixels[x, y] = pal[c]
                x += 1
                if x == self.w:
                    x = 0
                    y += 1

        im.save(bmp_path, "BMP")
        print("Unpacked: {} -> {}".format(self.path, bmp_path))

    def from_bmp(self, bin_path, base_path=None):
        im = Image.open(self.path).convert("RGBA")
        pixels = im.load()
        self.w, self.h = im.size

        if not base_path:
            # Raw
            self.offset = 0
            self.pal_offset = _c8_tiled_size(self.w, self.h)
            b = bytearray(_c8_tiled_size(self.w, self.h) + PALETTE_SIZE)
        else:
            with open(base_path, "rb") as f:
                b = bytearray(f.read())

        pal = OrderedDict()
        pal_i = 0

        b_img = bytearray(_c8_tiled_size(self.w, self.h))

        tw = 8
        th = 4
        bytes_in_tile = tw * th
        bytes_in_row = self.w * th

        i = 0
        for y in range(self.h):
            for x in range(self.w):
                c = pixels[x, y]
                if c not in pal:
                    if len(pal) >= 256:
                        print("Too many colors! Max: 256.", self.path)
                        sys.exit(1)
                    else:
                        pal[c] = pal_i
                        pal_i += 1

                index = i // bytes_in_row * bytes_in_row
                index += x // tw * bytes_in_tile
                index += (y % th) * tw + x % tw

                b_img[index] = pal[c]
                i += 1

        b[self.offset: self.offset + len(b_img)] = b_img

        pal = list(pal.keys())
        pal += [(0, 0, 0, 0)] * (256 - len(pal)) # Unused colors

        for i in range(256):
            index1 = self.pal_offset + i * 2
            index2 = self.pal_offset + i * 2 + 0x200
            cR, cG, cB, cA = pal[i]
            b[index2+0] = cA
            b[index2+1] = cB
            b[index1+0] = cG
            b[index1+1] = cR

        with open(bin_path, "wb") as f:
            f.write(b)
        print("Packed: {} -> {}".format(self.path, bin_path))

def dxt_to_bmp(path):
    bmp_path = path.with_name(path.name + ".bmp")
    try:
        im = _read_dxtntf(path)
        im.save(bmp_path, "BMP")
        print("Unpacked: {} -> {}".format(path, bmp_path))
        return
    except ValueError:
        pass

    try:
        im = _read_ntf(path)
        im.save(bmp_path, "BMP")
        print("Unpacked: {} -> {}".format(path, bmp_path))
        return
    except ValueError:
        pass

    try:
        im = _read_path_ntf(path)
        im.save(bmp_path, "BMP")
        print("Unpacked: {} -> {}".format(path, bmp_path))
        return
    except ValueError:
        # Fallback to legacy C8+palette format.
        pass

    try:
        im = _read_raw_rgba(path)
        im.save(bmp_path, "BMP")
        print("Unpacked: {} -> {}".format(path, bmp_path))
        return
    except ValueError:
        # Fallback to legacy C8+palette format.
        pass

    w, h, pal_offset = _read_layout(path)
    Texture(path, HEADER_SIZE, w, h, pal_offset).to_bmp(bmp_path)

def bmp_to_dxt(path):
    bin_path = path.with_suffix('')
    w, h, pal_offset = _read_layout(bin_path)
    Texture(path, HEADER_SIZE, None, None, pal_offset).from_bmp(bin_path, bin_path)

if __name__ == '__main__':
    if len(sys.argv) == 1:
        path = Path(".")
        for p in path.glob("*.dxt"):
            dxt_to_bmp(p)
    else:
        p = Path(sys.argv[1])
        if p.suffix.lower() == ".bmp":
            bmp_to_dxt(p)
        else:
            dxt_to_bmp(p)
