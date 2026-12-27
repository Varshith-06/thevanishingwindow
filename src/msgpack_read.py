"""Minimal msgpack reader: data only, no extension types."""
import struct
def load(b):
    p = 0
    def rd():
        nonlocal p
        c = b[p]; p += 1
        def u(f, n):
            nonlocal p
            v = struct.unpack_from(">" + f, b, p)[0]; p += n; return v
        def s(n):
            nonlocal p
            v = b[p:p + n]; p += n; return v
        if c < 0x80: return c
        if c < 0x90: return {rd(): rd() for _ in range(c & 15)}
        if c < 0xa0: return [rd() for _ in range(c & 15)]
        if c < 0xc0: return s(c & 31).decode("utf8", "replace")
        if c >= 0xe0: return c - 256
        if c == 0xc0: return None
        if c == 0xc2: return False
        if c == 0xc3: return True
        if c in (0xc4, 0xc5, 0xc6): return s(u("BHI"[c - 0xc4], 1 << (c - 0xc4)))
        if c == 0xca: return u("f", 4)
        if c == 0xcb: return u("d", 8)
        if 0xcc <= c <= 0xcf: return u("BHIQ"[c - 0xcc], 1 << (c - 0xcc))
        if 0xd0 <= c <= 0xd3: return u("bhiq"[c - 0xd0], 1 << (c - 0xd0))
        if c in (0xd9, 0xda, 0xdb): return s(u("BHI"[c - 0xd9], 1 << (c - 0xd9))).decode("utf8", "replace")
        if c in (0xdc, 0xdd): n = u("HI"[c - 0xdc], 2 << (c - 0xdc)); return [rd() for _ in range(n)]
        if c in (0xde, 0xdf): n = u("HI"[c - 0xde], 2 << (c - 0xde)); return {rd(): rd() for _ in range(n)}
        raise ValueError(hex(c))
    v = rd(); assert p == len(b), (p, len(b)); return v
