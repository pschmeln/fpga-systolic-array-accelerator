"""B2 diagnosis: read (only) the Zynq SLCR clock registers and compare with PYNQ.

Run on the board after loading an overlay:  sudo python3 b2_clock_regs.py
Opens /dev/mem read-only; writes nothing.
"""
import mmap, os, struct, glob
import pynq
from pynq.ps import Clocks, CPU_ARCH
f = os.open('/dev/mem', os.O_RDONLY | os.O_SYNC)
m = mmap.mmap(f, 0x1000, mmap.MAP_SHARED, mmap.PROT_READ, offset=0xF8000000)
rd = lambda o: struct.unpack('<I', m[o:o+4])[0]
regs = {'ARM_PLL_CTRL':0x100,'DDR_PLL_CTRL':0x104,'IO_PLL_CTRL':0x108,'ARM_CLK_CTRL':0x120,
        'FPGA0_CLK_CTRL':0x170,'FPGA1_CLK_CTRL':0x180,'FPGA2_CLK_CTRL':0x190,'FPGA3_CLK_CTRL':0x1A0}
v = {}
for n,o in regs.items():
    v[n] = rd(o); print(f"{n:15s} @0xF8000{o:03X} = 0x{v[n]:08X}")
fb = lambda r: (r >> 12) & 0x7F
for p in ('ARM','DDR','IO'):
    print(f"{p}_PLL FBDIV = {fb(v[p+'_PLL_CTRL'])}  bypass={(v[p+'_PLL_CTRL']>>4)&1}")
r = v['FPGA0_CLK_CTRL']
src = (r>>4)&3; d0=(r>>8)&0x3F; d1=(r>>20)&0x3F
print(f"FPGA0: SRCSEL={src} (0/1=IO PLL, 2=ARM, 3=DDR) DIVISOR0={d0} DIVISOR1={d1}")
for xtal in (33.333333, 50.0):
    io = xtal*fb(v['IO_PLL_CTRL'])
    print(f"if PS_CLK={xtal}: IO PLL={io:.3f} MHz, FCLK0={io/d0/d1:.3f} MHz, ARM PLL={xtal*fb(v['ARM_PLL_CTRL']):.1f}")
print("Clocks.fclk0_mhz =", Clocks.fclk0_mhz, " cpu_mhz =", Clocks.cpu_mhz)
print("CPU_ARCH", CPU_ARCH)
