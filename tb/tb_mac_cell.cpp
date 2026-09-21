// =============================================================================
// tb_mac_cell.cpp -- Verilator testbench for rtl/mac_cell.v
// -----------------------------------------------------------------------------
// Phase 1, Track A, step 1: "Testbench it against hand-computed values."
//
// VERIFICATION STRATEGY
// ---------------------
// Six layers, cheapest and most diagnosable first:
//
//   1. RESET / CLR       -- the registers are DIRTIED first, then reset. A reset
//                           check that runs on an already-zero register proves
//                           nothing except that Verilator zero-initialises.
//   2. HOLD / STALL      -- weight held when w_en is low, compute frozen when
//                           en is low, and the w_en-over-en interlock.
//   3. HAND-COMPUTED     -- products worked out on paper. If these fail you can
//                           debug them in a waveform viewer in two minutes.
//   4. CORNER CASES      -- the signed-arithmetic traps, especially -128*-128,
//                           the one product an 8-bit signed result cannot hold.
//   5. ACCUMULATION      -- psum fed back on itself, to exercise a column.
//   6. EXHAUSTIVE SWEEP  -- ALL 65,536 (activation, weight) int8 pairs, each
//                           with a pseudo-random partial sum spanning the FULL
//                           int32 range so every bit of the accumulator is
//                           exercised. For a block this small, exhaustive beats
//                           random: it is a proof, not a sample, and it takes
//                           under a second.
//
// A NOTE ON SIGNEDNESS IN VERILATOR
// ---------------------------------
// Verilator hands you raw bits, not signed C types: an 8-bit port arrives as
// uint8_t and a 32-bit port as uint32_t regardless of the `signed` keyword in
// the Verilog. Every read is therefore cast back through the matching signed
// type. Forgetting that cast makes a correct DUT look broken (-1 reads as 255)
// and is the single most common false failure in a Verilator int8 testbench.
// =============================================================================
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <string>

#include "Vmac_cell.h"
#include "verilated.h"
#include "verilated_vcd_c.h"

static const int kTraceLimit = 4000;    // stop dumping VCD after this many edges
static int       g_fails     = 0;
static int       g_checks    = 0;

// -----------------------------------------------------------------------------
// Small clock/IO harness around the DUT.
// -----------------------------------------------------------------------------
struct Harness {
    Vmac_cell*     dut;
    VerilatedVcdC* tfp     = nullptr;
    uint64_t       time_ns = 0;
    long long      edges   = 0;

    // Outputs sampled during the current cycle (i.e. produced by the PREVIOUS
    // cycle's inputs -- everything in this cell is registered).
    int8_t  a_out = 0, w_out = 0;
    int32_t psum_out = 0;

    explicit Harness(Vmac_cell* d) : dut(d) {}

    void dump() {
        if (tfp && edges < kTraceLimit) tfp->dump(time_ns);
        time_ns += 5;
    }

    // One clock cycle: apply inputs, let combinational logic settle, sample the
    // outputs visible during this cycle, then take the rising edge.
    void cycle(int a_in, int32_t psum_in, bool en, bool w_en, int w_in,
               bool clr = false) {
        dut->a_in    = static_cast<uint8_t>(static_cast<int8_t>(a_in));
        dut->w_in    = static_cast<uint8_t>(static_cast<int8_t>(w_in));
        dut->psum_in = static_cast<uint32_t>(psum_in);
        dut->en      = en;
        dut->w_en    = w_en;
        dut->clr     = clr;

        dut->clk = 0; dut->eval(); dump();
        a_out    = static_cast<int8_t>(dut->a_out);
        w_out    = static_cast<int8_t>(dut->w_out);
        psum_out = static_cast<int32_t>(dut->psum_out);

        dut->clk = 1; dut->eval(); dump();
        ++edges;
    }

    void reset(int cycles = 3) {
        dut->rst_n = 0;
        for (int i = 0; i < cycles; ++i) cycle(0, 0, true, false, 0);
        dut->rst_n = 1;
    }

    // Put every register into a known NON-ZERO state, so that a subsequent
    // reset/clr check is actually testing something.
    void dirty(int w, int a, int32_t p) {
        cycle(0, 0, false, true, w);        // load the weight
        cycle(a, p, true, false, 0);        // a_out <- a, psum_out <- p + a*w
        cycle(0, 0, false, false, 0);       // settle (en low so nothing moves)
    }
};

// -----------------------------------------------------------------------------
static void check_eq(long long got, long long exp, const std::string& what) {
    ++g_checks;
    if (got != exp) {
        if (g_fails < 20)
            std::printf("  FAIL [%s]: got %lld, expected %lld\n",
                        what.c_str(), got, exp);
        ++g_fails;
    }
}

// Deterministic 32-bit LCG. Deterministic on purpose: a failing run must be
// reproducible exactly, with no seed hunting.
static uint32_t lcg_state = 0x12345678u;
static int32_t lcg_next() {
    lcg_state = lcg_state * 1664525u + 1013904223u;
    return static_cast<int32_t>(lcg_state);
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Vmac_cell* dut = new Vmac_cell;
    Harness h(dut);

    Verilated::traceEverOn(true);
    h.tfp = new VerilatedVcdC;
    dut->trace(h.tfp, 5);
    h.tfp->open("waves_mac_cell.vcd");

    std::printf("=== tb_mac_cell: int8 MAC processing element ===\n");

    // -------------------------------------------------------------------------
    // 1. Reset and clr -- on DIRTY state, not on power-up zeros
    // -------------------------------------------------------------------------
    std::printf("[1] reset / clr on dirtied state\n");
    h.reset();

    // Establish that the dirtying actually worked, or the test below is vacuous.
    h.dirty(-55, 77, 12345);
    check_eq(h.w_out, -55, "dirty: weight loaded");
    check_eq(h.a_out, 77, "dirty: a_out non-zero");
    check_eq(h.psum_out, 12345 + 77 * -55, "dirty: psum_out non-zero");

    // rst_n clears EVERYTHING, including the weight. That is a real interface
    // hazard: a soft-reset bit wired to rst_n in Phase 4 silently invalidates
    // the loaded tile, and the driver must know to reload it.
    dut->rst_n = 0;
    h.cycle(0, 0, true, false, 0);
    dut->rst_n = 1;
    h.cycle(0, 0, false, false, 0);
    check_eq(h.a_out, 0, "rst_n clears a_out");
    check_eq(h.psum_out, 0, "rst_n clears psum_out");
    check_eq(h.w_out, 0, "rst_n ALSO clears the weight (documented hazard)");

    // clr clears the pipeline but the weight SURVIVES -- this is the operation
    // a tiling controller actually wants between tiles.
    h.dirty(-55, 77, 12345);
    check_eq(h.psum_out, 12345 + 77 * -55, "dirty again before clr");
    h.cycle(0, 0, true, false, 0, /*clr=*/true);
    h.cycle(0, 0, false, false, 0);
    check_eq(h.a_out, 0, "clr clears a_out");
    check_eq(h.psum_out, 0, "clr clears psum_out");
    check_eq(h.w_out, -55, "clr PRESERVES the weight");

    // clr must outrank a simultaneous compute step.
    h.dirty(3, 4, 0);
    h.cycle(9, 1000, /*en=*/true, false, 0, /*clr=*/true);
    h.cycle(0, 0, false, false, 0);
    check_eq(h.psum_out, 0, "clr beats en");

    // -------------------------------------------------------------------------
    // 2. Hold, stall, and the w_en/en interlock
    // -------------------------------------------------------------------------
    std::printf("[2] weight hold / stall / interlock\n");
    h.reset();
    h.cycle(0, 0, false, /*w_en=*/true, 42);
    h.cycle(0, 0, false, /*w_en=*/false, -99);
    check_eq(h.w_out, 42, "w_out one cycle after load");
    h.cycle(0, 0, false, false, -99);
    check_eq(h.w_out, 42, "weight held while w_en low");

    // Shift chain: with w_en high, w_out tracks w_in delayed exactly one cycle.
    // This is the property systolic_array.v relies on to fill a column.
    const int seq[] = {1, -1, 127, -128, 55, 0, -7};
    int prev = 42;
    for (int v : seq) {
        h.cycle(0, 0, false, true, v);
        check_eq(h.w_out, prev, "shift chain: w_out = w_in delayed 1 cycle");
        prev = v;
    }
    h.cycle(0, 0, false, false, 0);
    check_eq(h.w_out, -7, "final shifted weight resident");

    // en LOW freezes the compute path even though inputs are changing.
    h.reset();
    h.cycle(0, 0, false, true, 10);            // weight = 10
    h.cycle(5, 100, /*en=*/true, false, 0);    // -> psum_out becomes 150
    h.cycle(0, 0, /*en=*/false, false, 0);
    check_eq(h.psum_out, 150, "psum_out = 100 + 5*10");
    for (int i = 0; i < 4; ++i) {
        h.cycle(99, 12345, /*en=*/false, false, 0);
        check_eq(h.psum_out, 150, "psum_out frozen while en low");
        check_eq(h.a_out, 5, "a_out frozen while en low");
    }
    h.cycle(2, 7, true, false, 0);
    h.cycle(0, 0, false, false, 0);
    check_eq(h.psum_out, 7 + 2 * 10, "compute resumes after stall");

    // THE INTERLOCK: asserting w_en and en together must load the weight and
    // freeze compute. Without the interlock the cell would MAC with the OLD
    // weight while shifting in the new one -- a deterministic wrong answer that
    // looks completely normal in a waveform.
    h.reset();
    h.cycle(0, 0, false, true, 10);
    h.cycle(5, 100, true, false, 0);
    h.cycle(0, 0, false, false, 0);
    check_eq(h.psum_out, 150, "interlock setup: psum_out = 150");
    h.cycle(7, 999, /*en=*/true, /*w_en=*/true, /*w_in=*/-20);
    h.cycle(0, 0, false, false, 0);
    check_eq(h.psum_out, 150, "en+w_en: compute frozen (weight load wins)");
    check_eq(h.a_out, 5, "en+w_en: a_out frozen");
    check_eq(h.w_out, -20, "en+w_en: weight still loaded");

    // -------------------------------------------------------------------------
    // 3. Hand-computed values
    // -------------------------------------------------------------------------
    std::printf("[3] hand-computed products\n");
    struct HandCase { int w, a; int32_t psum_in, expect; const char* note; };
    const HandCase hand[] = {
        {  -7,    3,      0,      -21, "3 * -7 = -21"                        },
        {  -7,   -5,    100,      135, "100 + (-5 * -7) = 100 + 35"          },
        {  -7,    0,     -3,       -3, "zero activation passes psum through" },
        {  10,   10,      0,      100, "10 * 10 = 100"                       },
        {   1, -128,      0,     -128, "weight of 1 is a pass-through"       },
        {  -1, -128,      0,      128, "-1 * -128 = +128 (needs 9 bits)"     },
        {  16,   16,  -1000,     -744, "-1000 + 256"                         },
    };
    for (const auto& c : hand) {
        h.reset();
        h.cycle(0, 0, false, true, c.w);          // load the weight
        h.cycle(c.a, c.psum_in, true, false, 0);
        h.cycle(0, 0, false, false, 0);           // result now visible
        check_eq(h.psum_out, c.expect, c.note);
        check_eq(h.a_out, c.a, "a_out passes activation to the right");
    }

    // -------------------------------------------------------------------------
    // 4. Signed corner cases
    // -------------------------------------------------------------------------
    std::printf("[4] signed corner cases\n");
    struct Corner { int w, a; int32_t expect; const char* note; };
    const Corner corners[] = {
        {-128, -128,  16384, "-128 * -128 = +16384 (the classic int8 trap)"},
        {-128,  127, -16256, "-128 * 127 = -16256 (most negative product)" },
        { 127,  127,  16129, "127 * 127 = 16129 (most positive square)"    },
        { 127, -128, -16256, "127 * -128 = -16256"                         },
        {-128,    1,   -128, "-128 * 1"                                    },
        {   0, -128,      0, "zero weight kills the term"                  },
    };
    for (const auto& c : corners) {
        h.reset();
        h.cycle(0, 0, false, true, c.w);
        h.cycle(c.a, 0, true, false, 0);
        h.cycle(0, 0, false, false, 0);
        check_eq(h.psum_out, c.expect, c.note);
    }

    // -------------------------------------------------------------------------
    // 5. Accumulation chain -- feed psum_out back into psum_in
    // -------------------------------------------------------------------------
    // This is what a column of the array does to one partial sum, collapsed into
    // a single cell. Eight terms of (-128 * -128) is 131,072: past int8 and past
    // int16, so it also proves the wide accumulator path is real.
    std::printf("[5] 8-deep accumulation (the column, in one cell)\n");
    h.reset();
    h.cycle(0, 0, false, true, -128);
    int32_t running = 0;
    for (int i = 0; i < 8; ++i) {
        h.cycle(-128, running, true, false, 0);
        h.cycle(0, running, false, false, 0);     // sample
        running = h.psum_out;
    }
    check_eq(running, 8 * 16384, "8 x (-128 * -128) = 131072");

    // -------------------------------------------------------------------------
    // 6. Exhaustive sweep: every int8 x int8 pair, with a full-range psum
    // -------------------------------------------------------------------------
    // psum_in spans the WHOLE int32 range (clamped only by the largest possible
    // product, so the expected value stays well defined). An earlier version of
    // this sweep shifted psum right by 2, which left the top two accumulator
    // bits as sign copies -- a 31-bit or 30-bit truncation bug would have
    // survived. Full range closes that.
    std::printf("[6] exhaustive sweep: all 65,536 int8 x int8 pairs\n");
    const int32_t kGuard = 16384;               // max |product| for int8 x int8
    long long swept = 0;
    int32_t psum_or = 0, psum_and = -1;
    for (int w = -128; w <= 127; ++w) {
        h.reset(1);
        h.cycle(0, 0, false, true, w);          // load this weight once
        int32_t pending_expect = 0;
        bool    have_pending   = false;
        for (int a = -128; a <= 127; ++a) {
            int32_t p = lcg_next();
            if (p >  INT32_MAX - kGuard) p =  INT32_MAX - kGuard;
            if (p <  INT32_MIN + kGuard) p =  INT32_MIN + kGuard;
            psum_or |= p; psum_and &= p;
            // Outputs are registered, so the value visible during THIS cycle
            // is the result of the PREVIOUS cycle's inputs. Sample first, then
            // record what this cycle's inputs should produce next time round.
            h.cycle(a, p, true, false, 0);
            if (have_pending) check_eq(h.psum_out, pending_expect, "exhaustive");
            pending_expect = p + static_cast<int32_t>(a) * static_cast<int32_t>(w);
            have_pending = true;
            ++swept;
        }
        h.cycle(0, 0, false, false, 0);
        check_eq(h.psum_out, pending_expect, "exhaustive (last)");
    }
    std::printf("    swept %lld (activation, weight) pairs; psum_in bit coverage "
                "OR=0x%08x AND=0x%08x\n", swept,
                static_cast<uint32_t>(psum_or), static_cast<uint32_t>(psum_and));
    check_eq(static_cast<uint32_t>(psum_or), 0xFFFFFFFFu,
             "every psum_in bit reached 1");
    check_eq(static_cast<uint32_t>(psum_and), 0x00000000u,
             "every psum_in bit reached 0");

    // -------------------------------------------------------------------------
    h.tfp->close();
    delete dut;

    std::printf("-----------------------------------------------\n");
    std::printf("%s: tb_mac_cell -- %d checks, %d failures\n",
                g_fails ? "FAIL" : "PASS", g_checks, g_fails);
    std::printf("waveform: tb/waves_mac_cell.vcd (first %d edges)\n", kTraceLimit);
    return g_fails ? 1 : 0;
}
