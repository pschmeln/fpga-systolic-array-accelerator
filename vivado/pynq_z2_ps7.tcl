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
# SOURCE OF THE VALUES
#   The PS7 parameters of the board's own base overlay, read from
#   /usr/local/share/pynq-venv/lib/python3.10/site-packages/pynq/overlays/base/base.hwh
#   on the PYNQ-Z2 image v3.1.1 (file MD5 098a519f0ab6dfa850fb4e57a481acc7,
#   copied 2026-12-18). No PYNQ-Z2 Vivado board files are installed on this PC,
#   so the board preset could not be used; base.hwh is what the board actually
#   boots with. Only the clock-defining user parameters are set here; the PLL
#   feedback dividers and FCLK divisors are derived by Vivado and then checked.
#
#   base.hwh value                       used here
#   PCW_CRYSTAL_PERIPHERAL_FREQMHZ 50    set
#   PCW_APU_PERIPHERAL_FREQMHZ     650   set  (ARM PLL FBDIV 26)
#   PCW_UIPARAM_DDR_FREQ_MHZ       525   set  (DDR PLL FBDIV 21)
#   PCW_FPGA0_PERIPHERAL_FREQMHZ   100   set
#   PCW_IOPLL_CTRL_FBDIV           20    checked (derived)
#   PCW_FCLK0_PERIPHERAL_DIVISOR0/1 5/2  checked as a product (derived)
#
# KNOWN GAP (2026-12-18): these four settings are NOT enough. With no PS
#   peripherals enabled, Vivado picks IO PLL = 50 x 32 = 1600 MHz and FCLK0
#   divisors 4 x 4, so pynq_z2_check_hwh fails (correctly). base.hwh gets
#   FBDIV 20 because it enables ENET0 (125 MHz), UART0, SD0, QSPI, USB0, I2C0/1.
#   Fix pending a decision: either enable the same peripherals as base.hwh, or
#   set PCW_OVERRIDE_BASIC_CLOCK 1 with IO PLL FBDIV 20 and divisors 5 / 2.
#   Evidence: results/b2/raw/rebuild_attempts_2026-12-18.txt
# =============================================================================

namespace eval pynq_z2 {
    # What the PYNQ-Z2 boot loader leaves in the PS (from base.hwh, see above).
    variable crystal_mhz  50
    variable iopll_fbdiv  20
    variable armpll_fbdiv 26
    variable ddrpll_fbdiv 21
}

# Apply the PYNQ-Z2 PS clock settings to a processing_system7 cell.
# fclk0_mhz: requested PL clock 0 (default 100).
proc pynq_z2_ps7_config {ps {fclk0_mhz 100}} {
    set_property -dict [list \
        CONFIG.PCW_CRYSTAL_PERIPHERAL_FREQMHZ {50} \
        CONFIG.PCW_APU_PERIPHERAL_FREQMHZ     {650} \
        CONFIG.PCW_UIPARAM_DDR_FREQ_MHZ       {525} \
        CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ   $fclk0_mhz \
    ] $ps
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
