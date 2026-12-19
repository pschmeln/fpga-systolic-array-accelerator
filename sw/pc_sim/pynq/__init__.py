# PC-only stand-in for PYNQ (sw/pc_sim): a fake 8x8 array that computes each
# tile with NumPy, so the HOST logic of sw/e3d_mlp.py can be dry-run and
# mutation-checked on the PC. It is NOT evidence about the fabric.
import numpy as np
__version__ = "fake"
class _Buf(np.ndarray):
    def flush(self): pass
    def invalidate(self): pass
    def freebuffer(self): pass
_next_pa = [0x10000000]
def allocate(shape, dtype, **kw):
    b = np.zeros(shape, dtype).view(_Buf)
    b.physical_address = _next_pa[0]          # fake, 4 KB aligned (X1a PC check)
    _next_pa[0] += (b.nbytes + 4095) // 4096 * 4096
    return b
class _State: inb=None; outb=None; M=0; regs={}
class _Ch:
    def __init__(s, kind): s.kind=kind
    idle=True
    def transfer(s, buf):
        if s.kind=="recv": _State.outb=buf
        else: _State.inb=buf
class _DmaMMIO:
    def read(s, off): return 32*_State.M if off==0x58 else 0
class _Dma:
    recvchannel=_Ch("recv"); sendchannel=_Ch("send"); mmio=_DmaMMIO()
class MMIO:
    def __init__(s, a, n): pass
    def write(s, off, v):
        if off==0x08: _State.M=v
        if off==0x00:
            M=_State.M; inb=np.asarray(_State.inb)
            W=np.flipud(inb[:8]).astype(np.int64); A=inb[8:].astype(np.int64)
            _State.outb[:]=(A@W).astype(np.int32)
    def read(s, off):
        M=_State.M
        return {0x04:1,0x08:M,0x0c:23+4*M,0x10:M+14,0x14:0,0x18:0,0x1c:0x08200808}[off]
class Overlay:
    def __init__(s, bit, download=True):
        s.axi_dma=_Dma(); s.ip_dict={"systolic":{"phys_addr":0x40000000},"axi_dma":{"phys_addr":0x40400000}}
