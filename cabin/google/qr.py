"""Minimal zero-dependency ISO/IEC 18004 QR Code encoder (Byte mode, ECC Level L, versions 1-10) -> PNG/data URI."""
from __future__ import annotations

import base64
import io

from PIL import Image

# (total_data_codewords, ec_codewords_per_block, g1_blocks, g1_data_cw, g2_blocks, g2_data_cw)
_VERSION_SPECS: dict[int, tuple[int, int, int, int, int, int]] = {
    1: (19, 7, 1, 19, 0, 0),
    2: (34, 10, 1, 34, 0, 0),
    3: (55, 15, 1, 55, 0, 0),
    4: (80, 20, 1, 80, 0, 0),
    5: (108, 26, 1, 108, 0, 0),
    6: (136, 18, 2, 68, 0, 0),
    7: (156, 20, 2, 78, 0, 0),
    8: (194, 24, 2, 97, 0, 0),
    9: (232, 30, 2, 116, 0, 0),
    10: (274, 18, 2, 68, 2, 69),
}

_ALIGN_POS: dict[int, tuple[int, ...]] = {
    1: (),
    2: (6, 18),
    3: (6, 22),
    4: (6, 26),
    5: (6, 30),
    6: (6, 34),
    7: (6, 22, 38),
    8: (6, 24, 42),
    9: (6, 26, 46),
    10: (6, 28, 50),
}

_REMAINDER_BITS: dict[int, int] = {
    1: 0,
    2: 7,
    3: 7,
    4: 7,
    5: 7,
    6: 7,
    7: 0,
    8: 0,
    9: 0,
    10: 0,
}

# GF(256) with primitive polynomial 0x11D (x^8 + x^4 + x^3 + x^2 + 1)
_GF_EXP = [0] * 512
_GF_LOG = [0] * 256
_x = 1
for _i in range(255):
    _GF_EXP[_i] = _x
    _GF_LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
for _i in range(255, 512):
    _GF_EXP[_i] = _GF_EXP[_i - 255]


def _gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _GF_EXP[_GF_LOG[a] + _GF_LOG[b]]


def _rs_generator(degree: int) -> list[int]:
    poly = [1]
    for i in range(degree):
        # Multiply poly by (x - alpha^i) == (x + alpha^i) in GF(256)
        nxt = [0] * (len(poly) + 1)
        root = _GF_EXP[i]
        for j, coeff in enumerate(poly):
            nxt[j] ^= coeff
            nxt[j + 1] ^= _gf_mul(coeff, root)
        poly = nxt
    return poly


def _rs_remainder(data: list[int], ec_len: int) -> list[int]:
    gen = _rs_generator(ec_len)
    rem = list(data) + [0] * ec_len
    for i in range(len(data)):
        factor = rem[i]
        if factor != 0:
            for j in range(1, len(gen)):
                rem[i + j] ^= _gf_mul(gen[j], factor)
    return rem[len(data) :]


def _select_version(nbytes: int) -> int:
    for ver in range(1, 11):
        data_cw = _VERSION_SPECS[ver][0]
        count_bits = 8 if ver < 10 else 16
        cap_bits = data_cw * 8 - (4 + count_bits)
        if nbytes * 8 <= cap_bits:
            return ver
    raise ValueError(f"QR payload too long ({nbytes} bytes; max 271 bytes)")


def _encode_data_codewords(payload: bytes, ver: int) -> list[int]:
    total_cw = _VERSION_SPECS[ver][0]
    count_bits = 8 if ver < 10 else 16
    bits: list[int] = []

    def push_bits(val: int, width: int) -> None:
        for shift in range(width - 1, -1, -1):
            bits.append((val >> shift) & 1)

    push_bits(0b0100, 4)  # Byte mode
    push_bits(len(payload), count_bits)
    for b in payload:
        push_bits(b, 8)

    cap_bits = total_cw * 8
    terminator = min(4, cap_bits - len(bits))
    bits.extend([0] * terminator)
    while len(bits) % 8 != 0:
        bits.append(0)

    cws: list[int] = []
    for idx in range(0, len(bits), 8):
        byte = 0
        for bit in bits[idx : idx + 8]:
            byte = (byte << 1) | bit
        cws.append(byte)

    pad_cycle = (0xEC, 0x11)
    p = 0
    while len(cws) < total_cw:
        cws.append(pad_cycle[p & 1])
        p += 1
    return cws


def _interleave(data_cws: list[int], ver: int) -> list[int]:
    _, ec_len, g1_n, g1_len, g2_n, g2_len = _VERSION_SPECS[ver]
    blocks: list[list[int]] = []
    ec_blocks: list[list[int]] = []
    pos = 0
    for count, length in ((g1_n, g1_len), (g2_n, g2_len)):
        for _ in range(count):
            blk = data_cws[pos : pos + length]
            pos += length
            blocks.append(blk)
            ec_blocks.append(_rs_remainder(blk, ec_len))

    out: list[int] = []
    max_data = max(len(b) for b in blocks)
    for i in range(max_data):
        for b in blocks:
            if i < len(b):
                out.append(b[i])
    for i in range(ec_len):
        for eb in ec_blocks:
            out.append(eb[i])

    bits: list[int] = []
    for byte in out:
        for shift in range(7, -1, -1):
            bits.append((byte >> shift) & 1)
    bits.extend([0] * _REMAINDER_BITS[ver])
    return bits


def _format_bits(mask_id: int) -> int:
    # ECC L = 0b01; 5 data bits = (0b01 << 3) | mask_id
    data = (0b01 << 3) | (mask_id & 0x07)
    rem = data << 10
    for shift in range(14, 9, -1):
        if rem & (1 << shift):
            rem ^= 0x537 << (shift - 10)
    raw = (data << 10) | rem
    return raw ^ 0x5412


def _version_bits(ver: int) -> int:
    rem = ver << 12
    for shift in range(17, 11, -1):
        if rem & (1 << shift):
            rem ^= 0x1F25 << (shift - 12)
    return (ver << 12) | rem


def _build_base_matrix(ver: int) -> tuple[list[list[bool | None]], list[list[bool]]]:
    n = 17 + 4 * ver
    grid: list[list[bool | None]] = [[None] * n for _ in range(n)]
    func: list[list[bool]] = [[False] * n for _ in range(n)]

    def set_fn(r: int, c: int, val: bool) -> None:
        if 0 <= r < n and 0 <= c < n:
            grid[r][c] = val
            func[r][c] = True

    def place_finder(top: int, left: int) -> None:
        for dr in range(-1, 8):
            for dc in range(-1, 8):
                r, c = top + dr, left + dc
                if not (0 <= r < n and 0 <= c < n):
                    continue
                if dr in (-1, 7) or dc in (-1, 7):
                    set_fn(r, c, False)
                elif dr in (0, 6) or dc in (0, 6) or (2 <= dr <= 4 and 2 <= dc <= 4):
                    set_fn(r, c, True)
                else:
                    set_fn(r, c, False)

    place_finder(0, 0)
    place_finder(0, n - 7)
    place_finder(n - 7, 0)

    # Alignment patterns
    centers = _ALIGN_POS[ver]
    for cr in centers:
        for cc in centers:
            if (cr <= 8 and cc <= 8) or (cr <= 8 and cc >= n - 9) or (cr >= n - 9 and cc <= 8):
                continue
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    dark = abs(dr) == 2 or abs(dc) == 2 or (dr == 0 and dc == 0)
                    set_fn(cr + dr, cc + dc, dark)

    # Timing patterns
    for i in range(8, n - 8):
        val = (i % 2) == 0
        if not func[6][i]:
            set_fn(6, i, val)
        if not func[i][6]:
            set_fn(i, 6, val)

    # Dark module + reserve format info areas
    set_fn(4 * ver + 9, 8, True)
    for i in range(9):
        if i != 6:
            set_fn(8, i, bool(grid[8][i] or False))
            set_fn(i, 8, bool(grid[i][8] or False))
    for i in range(8):
        set_fn(8, n - 1 - i, False)
        if i < 7:
            set_fn(n - 1 - i, 8, False)

    if ver >= 7:
        vbits = _version_bits(ver)
        bit_idx = 0
        for i in range(6):
            for j in range(3):
                v = bool((vbits >> bit_idx) & 1)
                set_fn(i, n - 11 + j, v)
                set_fn(n - 11 + j, i, v)
                bit_idx += 1

    return grid, func


def _apply_format(mat: list[list[bool]], mask_id: int) -> None:
    n = len(mat)
    fmt = _format_bits(mask_id)
    # ISO/IEC 18004 format bits: bit 14 MSB first down to bit 0 LSB
    coords_a = [
        (8, 0), (8, 1), (8, 2), (8, 3), (8, 4), (8, 5), (8, 7), (8, 8),
        (7, 8), (5, 8), (4, 8), (3, 8), (2, 8), (1, 8), (0, 8),
    ]
    coords_b = [
        (n - 1, 8), (n - 2, 8), (n - 3, 8), (n - 4, 8), (n - 5, 8), (n - 6, 8), (n - 7, 8),
        (8, n - 8), (8, n - 7), (8, n - 6), (8, n - 5), (8, n - 4), (8, n - 3), (8, n - 2), (8, n - 1),
    ]
    for idx in range(15):
        bit = bool((fmt >> (14 - idx)) & 1)
        ra, ca = coords_a[idx]
        rb, cb = coords_b[idx]
        mat[ra][ca] = bit
        mat[rb][cb] = bit


def _mask_cond(mask_id: int, r: int, c: int) -> bool:
    if mask_id == 0:
        return (r + c) % 2 == 0
    if mask_id == 1:
        return r % 2 == 0
    if mask_id == 2:
        return c % 3 == 0
    if mask_id == 3:
        return (r + c) % 3 == 0
    if mask_id == 4:
        return ((r // 2) + (c // 3)) % 2 == 0
    if mask_id == 5:
        return ((r * c) % 2) + ((r * c) % 3) == 0
    if mask_id == 6:
        return (((r * c) % 2) + ((r * c) % 3)) % 2 == 0
    return (((r + c) % 2) + ((r * c) % 3)) % 2 == 0


def _penalty(mat: list[list[bool]]) -> int:
    n = len(mat)
    score = 0
    for r in range(n):
        run = 1
        for c in range(1, n):
            if mat[r][c] == mat[r][c - 1]:
                run += 1
            else:
                if run >= 5:
                    score += 3 + (run - 5)
                run = 1
        if run >= 5:
            score += 3 + (run - 5)
    for c in range(n):
        run = 1
        for r in range(1, n):
            if mat[r][c] == mat[r - 1][c]:
                run += 1
            else:
                if run >= 5:
                    score += 3 + (run - 5)
                run = 1
        if run >= 5:
            score += 3 + (run - 5)
    for r in range(n - 1):
        for c in range(n - 1):
            v = mat[r][c]
            if mat[r][c + 1] == v and mat[r + 1][c] == v and mat[r + 1][c + 1] == v:
                score += 3
    dark = sum(1 for row in mat for cell in row if cell)
    pct = (dark * 100) // (n * n)
    score += min(abs(pct - (pct // 5) * 5 - 50) // 5, abs((pct // 5) * 5 - 50) // 5) * 10
    return score


def make_qr_matrix(data: str) -> list[list[bool]]:
    """Return a 2D boolean QR matrix (True = dark module) for UTF-8 ``data``."""
    payload = (data or "").encode("utf-8")
    ver = _select_version(len(payload))
    bits = _interleave(_encode_data_codewords(payload, ver), ver)
    base, func = _build_base_matrix(ver)
    n = len(base)

    # Zig-zag placement into non-function modules
    placed: list[list[bool]] = [[bool(cell) for cell in row] for row in base]
    bi = 0
    col = n - 1
    up = True
    while col > 0:
        if col == 6:
            col -= 1
        rows = range(n - 1, -1, -1) if up else range(n)
        for r in rows:
            for dc in (0, -1):
                c = col + dc
                if not func[r][c]:
                    placed[r][c] = bool(bits[bi]) if bi < len(bits) else False
                    bi += 1
        up = not up
        col -= 2

    best_mat: list[list[bool]] | None = None
    best_score = 1 << 60
    for mask_id in range(8):
        cand = [
            [
                placed[r][c] if func[r][c] else (placed[r][c] ^ _mask_cond(mask_id, r, c))
                for c in range(n)
            ]
            for r in range(n)
        ]
        _apply_format(cand, mask_id)
        sc = _penalty(cand)
        if sc < best_score:
            best_score = sc
            best_mat = cand
    assert best_mat is not None
    return best_mat


def make_qr_png_bytes(data: str, *, scale: int = 8, border: int = 4) -> bytes:
    """Render UTF-8 ``data`` to crisp black-on-white PNG bytes."""
    mat = make_qr_matrix(data)
    n = len(mat)
    size = (n + 2 * border) * scale
    img = Image.new("RGB", (size, size), (255, 255, 255))
    px = img.load()
    assert px is not None
    for r, row in enumerate(mat):
        y0 = (r + border) * scale
        for c, dark in enumerate(row):
            if dark:
                x0 = (c + border) * scale
                for dy in range(scale):
                    for dx in range(scale):
                        px[x0 + dx, y0 + dy] = (0, 0, 0)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_qr_data_uri(data: str, *, scale: int = 8, border: int = 4) -> str:
    """Return a ``data:image/png;base64,...`` URI suitable for QML ``Image.source``."""
    png = make_qr_png_bytes(data, scale=scale, border=border)
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")