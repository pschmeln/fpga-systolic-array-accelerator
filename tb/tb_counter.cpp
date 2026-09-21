// Verilator C++ testbench harness for counter.v
// Toggles clk, applies reset, dumps a VCD waveform, and self-checks the count.
#include "Vcounter.h"
#include "verilated.h"
#include "verilated_vcd_c.h"

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Vcounter* dut = new Vcounter;

    Verilated::traceEverOn(true);
    VerilatedVcdC* tfp = new VerilatedVcdC;
    dut->trace(tfp, 5);
    tfp->open("waves.vcd");

    vluint64_t time_ns = 0;
    dut->rst_n = 0;
    dut->clk = 0;

    for (int i = 0; i < 200; i++) {
        // release reset after a few cycles
        if (i == 4) dut->rst_n = 1;

        dut->clk = !dut->clk;
        dut->eval();
        tfp->dump(time_ns);
        time_ns += 5;
    }

    // Sanity check: after 200 half-cycles (~98 clk edges post-reset),
    // an 8-bit counter should have wrapped at least once and be > 0.
    if (dut->count == 0) {
        printf("FAIL: counter did not advance\n");
        tfp->close();
        return 1;
    }

    printf("PASS: counter = %d\n", dut->count);
    tfp->close();
    delete dut;
    return 0;
}
