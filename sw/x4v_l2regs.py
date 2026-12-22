# X4v exploratory (not pre-registered): READ-ONLY dump of PL310 L2 controller and SCU registers.
import mmap, os, struct
fd = os.open("/dev/mem", os.O_RDONLY | os.O_SYNC)
def rd(base, offs):
    m = mmap.mmap(fd, 0x1000, mmap.MAP_SHARED, mmap.PROT_READ, offset=base)
    out = {o: struct.unpack_from("<I", m, o)[0] for o in offs}
    m.close(); return out
L2 = rd(0xF8F02000, [0x000, 0x004, 0x100, 0x104, 0x108, 0x10C, 0xF40, 0xF60, 0xF80, 0x950]
        + [0x900 + 8 * i for i in range(8)] + [0x904 + 8 * i for i in range(8)])
names = {0x000: "cache_id", 0x004: "cache_type", 0x100: "ctrl", 0x104: "aux_ctrl", 0x108: "tag_ram_lat",
         0x10C: "data_ram_lat", 0xF40: "debug_ctrl", 0xF60: "prefetch_ctrl", 0xF80: "power_ctrl",
         0x950: "lockdown_by_line_en"}
for i in range(8):
    names[0x900 + 8 * i] = f"d_lockdown{i} (master {i})"; names[0x904 + 8 * i] = f"i_lockdown{i} (master {i})"
for o in sorted(L2): print(f"L2 0x{o:03X} {names[o]:28s} 0x{L2[o]:08X}")
SCU = rd(0xF8F00000, [0x00, 0x04, 0x08, 0x40, 0x44, 0x50, 0x54])
sn = {0x00: "scu_ctrl", 0x04: "scu_config", 0x08: "cpu_power_status", 0x40: "filter_start", 0x44: "filter_end",
      0x50: "sac", 0x54: "snsac"}
for o in sorted(SCU): print(f"SCU 0x{o:02X} {sn[o]:20s} 0x{SCU[o]:08X}")
