"""X4: DMA buffer layout of one layer, shared by the board harness (sw/x4_chost.py)
and the PC check (sw/pc_sim/x4_pc_check.py), so the PC check tests the real code.

No PYNQ import here: the caller passes `alloc(shape, dtype) -> (array, phys_addr)`.
On the board that is pynq.allocate(..., cacheable=False); on the PC a NumPy array
with a made-up physical address that the fabric model maps.

Two layouts (results/x4/prediction_2026-12-19.txt, "Two activation layouts"):
  rep8   input buffer (Ct, Kt, 8+M, 8) int8, exactly the X1b layout
         (sw/x1b_kacc.py KBufs): block [c, k] = 8 weight rows of tile (k, c),
         flipped (row 7 first), then M activation rows. Job c = slice [c], one
         DMA transfer. The C fill writes the activations into all Ct blocks.
  share  activations written once, (Kt, M, 8) int8; weight tiles in their own
         buffer (Ct, Kt, 8, 8), flipped the same way. Pass k of job c is fed by two
         transfers: weight tile [c, k] (64 B), then activation block [k] (8M B).
Output, both layouts: (Ct, M, 8) int32, the finished sums of job c in slice [c].
The flip matches the RTL testbench's stream (tb/tb_systolic_axi.cpp job_beats:
beat t of pass k = weight row k*8 + 7 - t).
"""
import ctypes

import numpy as np

N = 8


class Layer(ctypes.Structure):
    """Same field order as `Layer` in sw/x4_chost/x4_host.c."""
    _fields_ = [("in_", ctypes.c_void_p), ("in_pa", ctypes.c_uint32),
                ("w", ctypes.c_void_p), ("w_pa", ctypes.c_uint32),
                ("out", ctypes.c_void_p), ("out_pa", ctypes.c_uint32),
                ("Kt", ctypes.c_int32), ("Ct", ctypes.c_int32),
                ("M", ctypes.c_int32), ("C", ctypes.c_int32)]


def weight_tiles(W):
    """(K, C) int8 -> (Ct, Kt, 8, 8) int8: tile [c, k] = W[8k:8k+8, 8c:8c+8], zero
    padded, rows flipped (np.flipud), as the wrapper wants them on the stream."""
    K, C = W.shape
    Kt, Ct = -(-K // N), -(-C // N)
    Wp = np.zeros((Kt * N, Ct * N), np.int8)
    Wp[:K, :C] = W
    tiles = Wp.reshape(Kt, N, Ct, N).transpose(2, 0, 1, 3)       # (Ct, Kt, k, c)
    return np.ascontiguousarray(tiles[:, :, ::-1, :])


class LayerBufs:
    """DMA buffers of one layer at one batch size M, in one layout."""

    def __init__(self, W, M, share, alloc):
        K, C = W.shape
        self.K, self.C, self.M, self.share = K, C, M, share
        self.Kt, self.Ct = -(-K // N), -(-C // N)
        tiles = weight_tiles(W)
        if share:
            self.inb, self.in_pa = alloc((self.Kt, M, N), np.int8)
            self.wb, self.w_pa = alloc((self.Ct, self.Kt, N, N), np.int8)
            self.wb[...] = tiles
            self.inb[...] = 0
        else:
            self.inb, self.in_pa = alloc((self.Ct, self.Kt, N + M, N), np.int8)
            self.inb[:, :, :N, :] = tiles
            self.inb[:, :, N:, :] = 0
            self.wb, self.w_pa = None, 0
        self.outb, self.out_pa = alloc((self.Ct, M, N), np.int32)
        self.outb[...] = 0

    def struct(self, out_pa=None):
        """ctypes Layer for x4_run. out_pa overrides the S2MM address (negative
        control P3: the DMA writes elsewhere, the driver reads self.outb)."""
        return Layer(self.inb.ctypes.data, self.in_pa,
                     self.wb.ctypes.data if self.wb is not None else None, self.w_pa,
                     self.outb.ctypes.data, self.out_pa if out_pa is None else out_pa,
                     self.Kt, self.Ct, self.M, self.C)

    def weight_byte(self, k, col):
        """(array, index) of the DMA-buffer byte that holds weight W[k, col] (for F1).
        rep8: inside the input buffer; share: inside the weight buffer."""
        c, j = divmod(col, N)
        kt, r = divmod(k, N)
        if self.share:
            return self.wb, (c, kt, N - 1 - r, j)
        return self.inb, (c, kt, N - 1 - r, j)
