# =============================================================================
# pynq_z2_ps7.tcl -- PYNQ-Z2 Zynq PS settings + a build-time .hwh clock check
# -----------------------------------------------------------------------------
# Source this from any overlay build script (B2, E3b, ...):
#     source [file join $repo vivado pynq_z2_ps7.tcl]
#     pynq_z2_ps7_config $ps              ;# after creating processing_system7
#     ...build...
#     pynq_z2_check_hwh $hwh $report_file ;# errors out (fails the build) on mismatch
#
# WHY
#   PYNQ never reprograms the PS PLLs: they stay as the PYNQ-Z2 boot loader set
#   them (50 MHz PS crystal, IO PLL = 50 x 20 = 1000 MHz). When an overlay is
#   loaded, PYNQ copies only the two FCLK divisors from the .hwh into the
#   FPGA0_CLK_CTRL register. So the .hwh must have been generated for the real
#   crystal, or the divisors are wrong. B2's first build left the crystal at
#   Vivado's 33.333 MHz default: Vivado planned IO PLL 1600 MHz with divisors
#   4 x 4, and on the board that became 1000 / 16 = 62.5 MHz.
#
# SOURCE OF THE VALUES (Dec 18 decision: match the board's PS7 in full)
#   The whole PS7 configuration of the board's own base overlay: every PCW_*
#   parameter of processing_system7 in
#   /usr/local/share/pynq-venv/lib/python3.10/site-packages/pynq/overlays/base/base.hwh
#   on the PYNQ-Z2 image v3.1.1 (MD5 098a519f0ab6dfa850fb4e57a481acc7), i.e.
#   peripherals, MIO, PLLs, clock sources and divisors, DDR. It is turned into
#   vivado/pynq_z2_ps7_base.tcl by scripts/hwh_ps7_to_tcl.py. Only the PS <-> PL
#   interface (which AXI ports, PL interrupts, extra resets) is left to each
#   overlay. This is what PYNQ's own overlays do: their PS7 is the base one.
#
# WHY NOT JUST THE CLOCK INPUTS (tried first, Dec 18; insufficient)
#   Setting crystal 50 / APU 650 / DDR 525 / FCLK0 100 alone left no PS
#   peripherals enabled, so Vivado was free to pick IO PLL = 50 x 32 = 1600 MHz
#   with FCLK0 divisors 4 x 4 -> 62.5 MHz on the board. base.hwh reaches IO PLL
#   FBDIV 20 (1000 MHz) because its enabled peripherals (ENET0 125 MHz, UART0,
#   SD0, QSPI, USB0, I2C0/1) constrain the choice. pynq_z2_check_hwh caught it.
#   Evidence: results/b2/raw/rebuild_attempts_2026-12-18.txt
# =============================================================================

source [file join [file dirname [info script]] pynq_z2_ps7_base.tcl]

namespace eval pynq_z2 {
    # What the PYNQ-Z2 boot loader leaves in the PS (from base.hwh, see above).
    variable crystal_mhz  50
    variable iopll_fbdiv  20
    variable armpll_fbdiv 26
    variable ddrpll_fbdiv 21
}

# Apply the PYNQ-Z2 base-overlay PS7 configuration to a processing_system7
# cell, then the requested FCLK0. Errors if any copied parameter did not take
# (so a read-only or rejected parameter can't slip through silently).
# fclk0_mhz: requested PL clock 0 (default 100, same as base).
proc pynq_z2_ps7_config {ps {fclk0_mhz 100}} {
    set_property -dict $pynq_z2::base_ps7_config $ps
    set_property CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ $fclk0_mhz $ps
    set bad {}
    dict for {k v} $pynq_z2::base_ps7_config {
        # FCLK0's own derived values change if a non-base FCLK0 is requested.
        if {$fclk0_mhz != 100 && [regexp {FPGA0|FCLK0|CLK0_FREQ} $k]} { continue }
        if {[get_property $k $ps] ne $v} { lappend bad "$k=[get_property $k $ps] (base $v)" }
    }
    if {[llength $bad]} {
        error "pynq_z2_ps7_config: [llength $bad] parameter(s) differ from base.hwh: [join $bad {; }]"
    }
    puts "pynq_z2_ps7_config: [dict size $pynq_z2::base_ps7_config] PS7 parameters match base.hwh (md5 $pynq_z2::base_hwh_md5)"
}

# Read every PCW_* parameter of the ps7 module in a .hwh into a dict.
# Errors if one name appears with two different values.
proc pynq_z2_hwh_params {hwh} {
    set fh [open $hwh r]; set txt [read $fh]; close $fh
    set d [dict create]
    foreach {- name val} [regexp -all -inline {NAME="(PCW_[A-Z0-9_]+)" VALUE="([^"]*)"} $txt] {
        if {[dict exists $d $name] && [dict get $d $name] ne $val} {
            error "pynq_z2_check_hwh: $name has two values in $hwh"
        }
        dict set d $name $val
    }
    return $d
}

# Fail (Tcl error) unless the .hwh will give FCLK0 = fclk0_mhz on a PYNQ-Z2.
# Writes a human-readable report to report_file (if given) either way.
proc pynq_z2_check_hwh {hwh {report_file ""} {fclk0_mhz 100}} {
    set p [pynq_z2_hwh_params $hwh]
    set need {PCW_CRYSTAL_PERIPHERAL_FREQMHZ PCW_IOPLL_CTRL_FBDIV PCW_ARMPLL_CTRL_FBDIV
              PCW_DDRPLL_CTRL_FBDIV PCW_FCLK0_PERIPHERAL_CLKSRC
              PCW_FCLK0_PERIPHERAL_DIVISOR0 PCW_FCLK0_PERIPHERAL_DIVISOR1}
    foreach n $need {
        if {![dict exists $p $n]} { error "pynq_z2_check_hwh: $n missing from $hwh" }
    }
    set xtal [dict get $p PCW_CRYSTAL_PERIPHERAL_FREQMHZ]
    set iofb [dict get $p PCW_IOPLL_CTRL_FBDIV]
    set d0   [dict get $p PCW_FCLK0_PERIPHERAL_DIVISOR0]
    set d1   [dict get $p PCW_FCLK0_PERIPHERAL_DIVISOR1]
    set src  [dict get $p PCW_FCLK0_PERIPHERAL_CLKSRC]
    # What the board will really produce: boot-loader IO PLL / the .hwh divisors.
    set board_io  [expr {$pynq_z2::crystal_mhz * $pynq_z2::iopll_fbdiv}]
    set board_f0  [expr {double($board_io) / ($d0 * $d1)}]

    set rows {}
    set fails 0
    foreach {what got want ok} [list \
        "PS crystal (MHz)"          $xtal [expr {$pynq_z2::crystal_mhz}] [expr {$xtal == $pynq_z2::crystal_mhz}] \
        "IO PLL FBDIV"              $iofb $pynq_z2::iopll_fbdiv  [expr {$iofb == $pynq_z2::iopll_fbdiv}] \
        "ARM PLL FBDIV"             [dict get $p PCW_ARMPLL_CTRL_FBDIV] $pynq_z2::armpll_fbdiv \
                                    [expr {[dict get $p PCW_ARMPLL_CTRL_FBDIV] == $pynq_z2::armpll_fbdiv}] \
        "DDR PLL FBDIV"             [dict get $p PCW_DDRPLL_CTRL_FBDIV] $pynq_z2::ddrpll_fbdiv \
                                    [expr {[dict get $p PCW_DDRPLL_CTRL_FBDIV] == $pynq_z2::ddrpll_fbdiv}] \
        "FCLK0 source"              $src "IO PLL" [expr {$src eq "IO PLL"}] \
        "FCLK0 on board (MHz)"      [format %.3f $board_f0] $fclk0_mhz \
                                    [expr {abs($board_f0 - $fclk0_mhz) < 1e-9}] \
    ] {
        lappend rows [format "%-4s %-22s got %-10s want %s" [expr {$ok ? "PASS" : "FAIL"}] $what $got $want]
        if {!$ok} { incr fails }
    }
    set hdr [list "pynq_z2_check_hwh: $hwh" \
        "FCLK0 divisors $d0 x $d1; board IO PLL $pynq_z2::crystal_mhz x $pynq_z2::iopll_fbdiv = $board_io MHz -> $board_io / ($d0 x $d1) = [format %.3f $board_f0] MHz"]
    set out [join [concat $hdr $rows [list "RESULT: [expr {$fails ? "FAIL ($fails)" : "PASS"}]"]] "\n"]
    puts $out
    if {$report_file ne ""} {
        set fh [open $report_file w]; puts $fh $out; close $fh
    }
    if {$fails} { error "pynq_z2_check_hwh: $fails check(s) failed for $hwh; see above" }
    return 1
}
