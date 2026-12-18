# =============================================================================
# b2_gpio_overlay.tcl -- Work item B2: tool-version check
# -----------------------------------------------------------------------------
# WHY
#   PYNQ 3.1 is built and tested with Vivado 2024.1; this PC has 2025.1. Before
#   the accelerator depends on it, build the smallest real PYNQ overlay in
#   2025.1 -- Zynq PS + one AXI GPIO driving the 4 LEDs, no custom RTL -- and
#   check that PYNQ 3.1 loads it and can drive it over AXI. If it loads, keep
#   2025.1. If not, board builds move to 2024.1 and a later E3 failure can't
#   be blamed on the tool version.
#
# WHAT IT BUILDS
#   Block design "gpio_test":
#     processing_system7 (FCLK_CLK0 = 100 MHz, M_AXI_GP0 on)
#       -> AXI interconnect -> axi_gpio (4 bits, all outputs) -> led[3:0]
#   Part xc7z020clg400-1 (no board files needed). PYNQ keeps the PS as it
#   booted and copies only the FCLK divisors from the .hwh, so the PS7 must be
#   configured exactly as the board booted; vivado/pynq_z2_ps7.tcl copies the
#   whole PS7 config of the board's base.hwh and, after the build, fails it
#   unless the .hwh gives FCLK0 = 100 MHz on the board. (Dec 18: the first
#   build left the PS at Vivado defaults and ran at 62.5 MHz.)
#
# HOW TO RUN -- either way works
#   A) Vivado GUI: Tools -> Run Tcl Script... -> vivado/b2_gpio_overlay.tcl
#   B) "Vivado 2025.1 Tcl Shell":
#        cd C:/fpga/ai-accelerator
#        vivado -mode batch -source vivado/b2_gpio_overlay.tcl
#      Optional: -tclargs out=C:/fpga/b2
#
# OUTPUT
#   <out>/b2_gpio.xpr                    open in the GUI; Open Block Design
#   <repo>/overlays/b2_gpio/gpio_test.bit, gpio_test.hwh   copy to the board
#   <repo>/results/b2/                   utilization, timing, address map, versions
# =============================================================================
set repo [file normalize [file join [file dirname [info script]] ..]]
set out  C:/fpga/b2
# Accept "out=<dir>" and also "out <dir>": vivado.bat (cmd.exe) splits
# arguments at '=', so out=C:/vb/b2 arrives as two words.
for {set i 0} {$i < [llength $argv]} {incr i} {
    set a [lindex $argv $i]
    if {[regexp {^out=(.+)$} $a -> v]} { set out [file normalize $v] }
    if {$a eq "out" && $i + 1 < [llength $argv]} { set out [file normalize [lindex $argv [incr i]]] }
}
source [file join $repo vivado pynq_z2_ps7.tcl]
set bd   gpio_test
set part xc7z020clg400-1

create_project b2_gpio $out -part $part -force
create_bd_design $bd

# --- Zynq PS --------------------------------------------------------------
set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7 ps7]
set_property CONFIG.PCW_USE_M_AXI_GP0 {1} $ps
apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 \
    -config {make_external "FIXED_IO, DDR" apply_board_preset "0" Master "Disable" Slave "Disable"} $ps
pynq_z2_ps7_config $ps 100   ;# the board's base.hwh PS7 config in full, FCLK0 100

# --- AXI GPIO -> LEDs -------------------------------------------------------
set gpio [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_gpio leds_gpio]
set_property -dict [list CONFIG.C_GPIO_WIDTH {4} CONFIG.C_ALL_OUTPUTS {1}] $gpio
apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
    -config {Clk_master {/ps7/FCLK_CLK0 (100 MHz)} Clk_slave {Auto} Clk_xbar {Auto} \
             Master {/ps7/M_AXI_GP0} Slave {/leds_gpio/S_AXI} \
             intc_ip {New AXI Interconnect} master_apm {0}} \
    [get_bd_intf_pins leds_gpio/S_AXI]
create_bd_port -dir O -from 3 -to 0 led
connect_bd_net [get_bd_pins leds_gpio/gpio_io_o] [get_bd_ports led]

assign_bd_address
validate_bd_design
save_bd_design

# --- wrapper, constraints, build -----------------------------------------
set bdfile [get_files $bd.bd]
make_wrapper -files $bdfile -top
add_files -norecurse [file join $out b2_gpio.gen sources_1 bd $bd hdl ${bd}_wrapper.v]
set_property top ${bd}_wrapper [current_fileset]
add_files -fileset constrs_1 -norecurse [file join $repo vivado b2_pynq_z2_leds.xdc]

launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} {
    error "impl_1 did not finish: [get_property STATUS [get_runs impl_1]]"
}

# --- collect results --------------------------------------------------------
set ovl [file join $repo overlays b2_gpio]
set res [file join $repo results b2]
file mkdir $ovl $res
set gen_hwh [file join $out b2_gpio.gen sources_1 bd $bd hw_handoff $bd.hwh]
# Fails the build (Tcl error) unless the .hwh gives FCLK0 = 100 MHz on the
# board. Runs before anything is copied, so a bad overlay never reaches overlays/.
pynq_z2_check_hwh $gen_hwh [file join $res hwh_clock_check.txt] 100
file copy -force [file join $out b2_gpio.runs impl_1 ${bd}_wrapper.bit] [file join $ovl $bd.bit]
file copy -force $gen_hwh [file join $ovl $bd.hwh]

open_run impl_1
report_utilization    -file [file join $res utilization.rpt]
report_timing_summary -file [file join $res timing_summary.rpt]

set fh [open [file join $res address_map.txt] w]
foreach seg [get_bd_addr_segs -of_objects [get_bd_addr_spaces ps7/Data]] {
    puts $fh [format "%-40s offset 0x%08X  range %s" $seg \
        [get_property OFFSET $seg] [get_property RANGE $seg]]
}
close $fh

set fh [open [file join $res versions.txt] w]
puts $fh "vivado: [version -short]"
puts $fh "part: $part"
puts $fh "ps7 ip: [get_property VLNV $ps]"
puts $fh "axi_gpio ip: [get_property VLNV $gpio]"
puts $fh "wns_ns: [get_property STATS.WNS [get_runs impl_1]]"
puts $fh "built: [clock format [clock seconds] -format {%Y-%m-%d %H:%M}]"
close $fh
puts "B2 build done: $ovl"
