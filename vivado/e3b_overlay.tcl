# =============================================================================
# e3b_overlay.tcl -- Work item E3b: block design + first accelerator bitstream
# -----------------------------------------------------------------------------
# WHAT IT BUILDS
#   Block design "accel":
#
#     ps7 (Zynq PS, the board's base.hwh PS7 config, FCLK0 = 100 MHz)
#      |-- M_AXI_GP0 -> AXI interconnect -> axi_dma/S_AXI_LITE   (DMA registers)
#      |                                 -> systolic/s_axi        (wrapper registers)
#      `-- S_AXI_HP0 (64-bit) <- AXI interconnect <- axi_dma/M_AXI_MM2S (reads DDR)
#                                                 <- axi_dma/M_AXI_S2MM (writes DDR)
#     axi_dma/M_AXIS_MM2S (64-bit) -> systolic/s_axis   (W rows, then A rows)
#     systolic/m_axis     (64-bit) -> axi_dma/S_AXIS_S2MM (int32 result rows)
#
#   Everything runs on FCLK0 (100 MHz), one reset from proc_sys_reset.
#   systolic = rtl/systolic_axi.v (N=8, DATA_W=8, ACC_W=32, OUT_W=64), added
#   as a module reference, i.e. straight from the RTL that E3a verified.
#
# WHY THESE SETTINGS (see docs/E3B_NOTES.md for the long version)
#   * OUT_W = 64. The PS's HP ports are at most 64 bits wide, so at 100 MHz one
#     HP port moves at most 8 bytes per cycle. A 256-bit output stream would
#     only be narrowed back to 64 bits on the way to DDR. The bottleneck E3a
#     measured (4 beats per int32 result row) is the link, not the wrapper;
#     the fix is fewer result bytes (int8 requantize in fabric, X1), not a
#     wider stream.
#   * AXI DMA in simple (direct register) mode, no scatter-gather: one job =
#     one MM2S transfer + one S2MM transfer, which is what pynq.lib.dma drives.
#   * Buffer length register 26 bits (max 64 MiB - 1 per transfer). The largest
#     planned job (M = 1024) is (8 + 1024) * 8 B in and 1024 * 32 B out.
#   * No interrupts: PYNQ's DMA wait() polls the status register. Keeps the PS
#     interrupt configuration identical to what the wrapper needs (none).
#
# HOW TO RUN -- either way works
#   A) Vivado GUI: Tools -> Run Tcl Script... -> vivado/e3b_overlay.tcl
#   B) "Vivado 2025.1 Tcl Shell":
#        cd C:/fpga/ai-accelerator
#        vivado -mode batch -source vivado/e3b_overlay.tcl
#      Optional: -tclargs out C:/fpga/e3b
#      X1b build (same block design, the X1b wrapper with the k-accumulation
#      buffer): -tclargs name x1b   -> project C:/fpga/x1b/x1b_accel.xpr,
#      overlays/x1b/, reports in results/x1b/vivado/. The default name e3b
#      keeps the E3b paths. (Since X1b the RTL has the KT register; a fresh
#      e3b build therefore gets it too. KT resets to 1 = the E3b behavior.)
#
# OUTPUT
#   <out>/e3b_accel.xpr                     open in the GUI; Open Block Design
#   <repo>/overlays/e3b/accel.bit, accel.hwh   copy to the board
#   <repo>/results/e3b/                     utilization, timing, address map, versions
# =============================================================================
set repo [file normalize [file join [file dirname [info script]] ..]]
set name e3b
set out  ""
# Accept "key=<v>" and "key <v>" (vivado.bat splits arguments at '=').
for {set i 0} {$i < [llength $argv]} {incr i} {
    set a [lindex $argv $i]
    if {[regexp {^out=(.+)$} $a -> v]} { set out [file normalize $v] }
    if {$a eq "out" && $i + 1 < [llength $argv]} { set out [file normalize [lindex $argv [incr i]]] }
    if {[regexp {^name=(.+)$} $a -> v]} { set name $v }
    if {$a eq "name" && $i + 1 < [llength $argv]} { set name [lindex $argv [incr i]] }
}
if {$out eq ""} { set out C:/fpga/$name }
source [file join $repo vivado pynq_z2_ps7.tcl]
set proj ${name}_accel
set bd   accel
set part xc7z020clg400-1
set rtl  [file join $repo rtl]

create_project $proj $out -part $part -force
# Vivado writes some side files (ps7_summary.html under NA/, dfx_runtime.txt)
# to the working directory; keep them in the build folder, not the repo.
cd $out
# The wrapper RTL. SYNTHESIS skips the simulation-only $fatal checks
# (Vivado does not predefine it).
add_files -norecurse [list [file join $rtl mac_cell.v] [file join $rtl systolic_array.v] \
                           [file join $rtl systolic_axi.v]]
set_property verilog_define {SYNTHESIS=1} [get_filesets sources_1]
update_compile_order -fileset sources_1

create_bd_design $bd

# --- Zynq PS --------------------------------------------------------------
set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7 ps7]
set_property CONFIG.PCW_USE_M_AXI_GP0 {1} $ps
apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 \
    -config {make_external "FIXED_IO, DDR" apply_board_preset "0" Master "Disable" Slave "Disable"} $ps
pynq_z2_ps7_config $ps 100   ;# the board's base.hwh PS7 config in full, FCLK0 100
# PS <-> PL interface for this overlay (not part of the base config copy):
# one 64-bit high-performance slave port for the DMA to reach DDR.
set_property -dict [list CONFIG.PCW_USE_S_AXI_HP0 {1} CONFIG.PCW_S_AXI_HP0_DATA_WIDTH {64}] $ps

# --- AXI DMA --------------------------------------------------------------
set dma [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_dma axi_dma]
set_property -dict [list \
    CONFIG.c_include_sg               {0} \
    CONFIG.c_sg_length_width          {26} \
    CONFIG.c_include_mm2s             {1} \
    CONFIG.c_include_s2mm             {1} \
    CONFIG.c_addr_width               {32} \
    CONFIG.c_m_axi_mm2s_data_width    {64} \
    CONFIG.c_m_axis_mm2s_tdata_width  {64} \
    CONFIG.c_m_axi_s2mm_data_width    {64} \
    CONFIG.c_s_axis_s2mm_tdata_width  {64} \
    CONFIG.c_mm2s_burst_size          {16} \
    CONFIG.c_s2mm_burst_size          {16} \
] $dma

# --- the accelerator (module reference to the E3a RTL) ----------------------
set acc [create_bd_cell -type module -reference systolic_axi systolic]
set_property -dict [list CONFIG.N {8} CONFIG.DATA_W {8} CONFIG.ACC_W {32} CONFIG.OUT_W {64}] $acc

# --- control path: GP0 -> DMA registers and wrapper registers ----------------
foreach slv [list axi_dma/S_AXI_LITE systolic/s_axi] {
    apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
        -config [list Clk_master {/ps7/FCLK_CLK0 (100 MHz)} Clk_slave {Auto} Clk_xbar {Auto} \
                      Master {/ps7/M_AXI_GP0} Slave /$slv intc_ip {Auto} master_apm {0}] \
        [get_bd_intf_pins $slv]
}

# --- data path to DDR: both DMA masters -> one interconnect -> HP0 ------------
# Wired by hand: running the automation once per DMA master (first attempt,
# Dec 18) created a second interconnect whose output went nowhere, leaving
# S2MM with no path to DDR (BD 41-2670 "incomplete address path").
set mem [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect axi_mem_intercon]
set_property -dict [list CONFIG.NUM_SI {2} CONFIG.NUM_MI {1}] $mem
connect_bd_intf_net [get_bd_intf_pins axi_dma/M_AXI_MM2S] [get_bd_intf_pins axi_mem_intercon/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins axi_dma/M_AXI_S2MM] [get_bd_intf_pins axi_mem_intercon/S01_AXI]
connect_bd_intf_net [get_bd_intf_pins axi_mem_intercon/M00_AXI] [get_bd_intf_pins ps7/S_AXI_HP0]

# --- streams ----------------------------------------------------------------
connect_bd_intf_net [get_bd_intf_pins axi_dma/M_AXIS_MM2S] [get_bd_intf_pins systolic/s_axis]
connect_bd_intf_net [get_bd_intf_pins systolic/m_axis]     [get_bd_intf_pins axi_dma/S_AXIS_S2MM]

# --- clocks and resets not wired by the GP0 automation ----------------------
# Everything is on FCLK0. The interconnect's own ARESETN takes the
# interconnect reset; every other reset input takes the peripheral reset.
set rst [get_bd_cells -filter {VLNV =~ "*proc_sys_reset*"}]
if {[llength $rst] != 1} { error "expected one proc_sys_reset, found: $rst" }
proc e3b_unwired {pin} { expr {[llength [get_bd_nets -quiet -of_objects $pin]] == 0} }
foreach c [list ps7 axi_dma systolic axi_mem_intercon] {
    foreach pin [get_bd_pins -of_objects [get_bd_cells $c] -filter {TYPE == clk && DIR == I}] {
        if {[e3b_unwired $pin]} { connect_bd_net [get_bd_pins ps7/FCLK_CLK0] $pin }
    }
    foreach pin [get_bd_pins -of_objects [get_bd_cells $c] -filter {TYPE == rst && DIR == I}] {
        if {![e3b_unwired $pin]} { continue }
        if {[get_property NAME $pin] eq "ARESETN"} {
            connect_bd_net [get_bd_pins $rst/interconnect_aresetn] $pin
        } else {
            connect_bd_net [get_bd_pins $rst/peripheral_aresetn] $pin
        }
    }
}

assign_bd_address
validate_bd_design
# Gate: both DMA channels must reach DDR through HP0, and the PS must see both
# register blocks. A missing path otherwise only shows up as a warning.
foreach sp {axi_dma/Data_MM2S axi_dma/Data_S2MM} {
    set segs [get_bd_addr_segs -of_objects [get_bd_addr_spaces $sp]]
    if {[llength [lsearch -all -glob $segs *HP0_DDR*]] != 1} {
        error "E3b gate: $sp does not reach DDR through HP0 (segments: $segs)"
    }
}
set ps_segs [get_bd_addr_segs -of_objects [get_bd_addr_spaces ps7/Data]]
foreach want {*axi_dma* *systolic*} {
    if {[llength [lsearch -all -glob $ps_segs $want]] != 1} {
        error "E3b gate: ps7/Data has no single segment matching $want (segments: $ps_segs)"
    }
}
puts "E3b gate: address paths OK"
save_bd_design

# --- wrapper, build -------------------------------------------------------
set bdfile [get_files $bd.bd]
make_wrapper -files $bdfile -top
add_files -norecurse [file join $out $proj.gen sources_1 bd $bd hdl ${bd}_wrapper.v]
set_property top ${bd}_wrapper [current_fileset]
update_compile_order -fileset sources_1

launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} {
    error "impl_1 did not finish: [get_property STATUS [get_runs impl_1]]"
}

# --- collect results --------------------------------------------------------
set ovl [file join $repo overlays $name]
if {$name eq "e3b"} {
    set res [file join $repo results e3b]
} else {
    set res [file join $repo results $name vivado]
}
file mkdir $ovl $res
set gen_hwh [file join $out $proj.gen sources_1 bd $bd hw_handoff $bd.hwh]
# Gate: fails the build unless the .hwh gives FCLK0 = 100 MHz on the board.
# Runs before anything is copied, so a bad overlay never reaches overlays/.
pynq_z2_check_hwh $gen_hwh [file join $res hwh_clock_check.txt] 100
file copy -force [file join $out $proj.runs impl_1 ${bd}_wrapper.bit] [file join $ovl $bd.bit]
file copy -force $gen_hwh [file join $ovl $bd.hwh]

open_run impl_1
report_utilization                -file [file join $res utilization.rpt]
report_utilization -hierarchical  -file [file join $res utilization_hier.rpt]
report_timing_summary -max_paths 10 -file [file join $res timing_summary.rpt]
report_clocks                     -file [file join $res clocks.rpt]

set fh [open [file join $res address_map.txt] w]
foreach seg [get_bd_addr_segs -of_objects [get_bd_addr_spaces ps7/Data]] {
    puts $fh [format "%-45s offset 0x%08X  range %s" $seg \
        [get_property OFFSET $seg] [get_property RANGE $seg]]
}
foreach sp [list axi_dma/Data_MM2S axi_dma/Data_S2MM] {
    foreach seg [get_bd_addr_segs -of_objects [get_bd_addr_spaces $sp]] {
        puts $fh [format "%-45s offset 0x%08X  range %s" $seg \
            [get_property OFFSET $seg] [get_property RANGE $seg]]
    }
}
close $fh

set fh [open [file join $res versions.txt] w]
puts $fh "vivado: [version -short]"
puts $fh "part: $part"
puts $fh "ps7 ip: [get_property VLNV $ps]"
puts $fh "axi_dma ip: [get_property VLNV $dma]"
puts $fh "systolic: module reference systolic_axi N=[get_property CONFIG.N $acc] DATA_W=[get_property CONFIG.DATA_W $acc] ACC_W=[get_property CONFIG.ACC_W $acc] OUT_W=[get_property CONFIG.OUT_W $acc] M_MAX=[get_property CONFIG.M_MAX $acc]"
foreach k {c_include_sg c_sg_length_width c_m_axi_mm2s_data_width c_m_axis_mm2s_tdata_width
           c_m_axi_s2mm_data_width c_s_axis_s2mm_tdata_width c_mm2s_burst_size c_s2mm_burst_size} {
    puts $fh "axi_dma $k: [get_property CONFIG.$k $dma]"
}
puts $fh "ps7 S_AXI_HP0 data width: [get_property CONFIG.PCW_S_AXI_HP0_DATA_WIDTH $ps]"
puts $fh "wns_ns: [get_property STATS.WNS [get_runs impl_1]]"
puts $fh "whs_ns: [get_property STATS.WHS [get_runs impl_1]]"
puts $fh "built: [clock format [clock seconds] -format {%Y-%m-%d %H:%M}]"
close $fh
puts "$name build done: $ovl"
