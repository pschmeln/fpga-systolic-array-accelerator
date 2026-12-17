// =============================================================================
// tb_systolic_axi.cpp -- Verilator testbench for rtl/systolic_axi.v (E3a)
// -----------------------------------------------------------------------------
// The wrapper is driven ONLY through its three AXI ports, the way the Zynq and
// the AXI DMA will drive it on the board:
//
//   AXI-Lite master   writes M and START, polls STATUS, reads the counters
//   AXI-Stream source sends N weight rows (bottom row first), then M rows of A
//   AXI-Stream sink   collects the int32 result rows
//
// WHAT IS CHECKED
// ---------------
// 1. Bit-exact results. Every case from tb/vectors/array_tests.txt (Phase 1
//    corners and randoms) and tb/vectors/axi_tests.txt (real MNIST tiles and
//    long jobs up to M = 1024) must come back identical to the NumPy answer in
//    the file AND to an independent C++ matmul here (so a parser bug cannot
//    hide behind the file).
// 2. Every case runs twice: once with both streams always ready ("clean"), and
//    once with random gaps on the input, random back-pressure on the output,
//    or both. AXI allows both; the DMA will do both.
// 3. Cycle counts. Predicted before the RTL was written:
//        CYC_ADV   = M + 2N - 2                    (every job)
//        CYC_TOTAL = 3N - 1 + B*M                  (clean jobs, B = beats/row)
//        CYC_TOTAL = N + ADV + IN_WAIT + OUT_WAIT + (B-1)*M + 1   (every job)
// 4. AXI rules the wrapper must obey: an output beat, once offered, stays
//    offered with the same data until taken; TLAST only on the final beat; no
//    beats after the job; no write response before address and data; no read
//    data before the address.
// 5. Control corner cases: START with M = 0, START and M writes while busy,
//    partial-byte writes, a misplaced input TLAST, and a second job's data
//    already waiting in the input stream while the first job runs.
//
// All jobs run back to back after ONE reset, and the registers without a reset
// (skew chains, AXI holding registers) start from random values, so nothing
// depends on lucky initial state.
//
// Build-time parameter: OUT_W (output stream width). The Makefile builds this
// file twice: OUT_W = 64 (B = 4, the default for the board) and OUT_W = 256
// (B = 1, where the job time should equal the Phase 1 figure M + 3N - 1).
// =============================================================================
#include <cstdio>
#include <cstdint>
#include <deque>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "Vsystolic_axi.h"
#include "verilated.h"
#include "verilated_vcd_c.h"

#ifndef OUT_W
#define OUT_W 64
#endif

static const int N      = 8;          // must match the RTL parameters
static const int DATA_W = 8;
static const int ACC_W  = 32;
static const int B      = N * ACC_W / OUT_W;   // output beats per result row
static const int WPB    = OUT_W / 32;          // 32-bit words per output beat

// register byte offsets
enum : uint32_t { R_CTRL = 0x00, R_STATUS = 0x04, R_M = 0x08, R_TOTAL = 0x0C,
                  R_ADV = 0x10, R_IN_WAIT = 0x14, R_OUT_WAIT = 0x18,
                  R_INFO = 0x1C };

static int g_fails = 0, g_checks = 0, g_jobs = 0;

static void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        if (g_fails < 25) std::printf("  FAIL %s\n", what.c_str());
        ++g_fails;
    }
}

// -----------------------------------------------------------------------------
// Vector file (same format and same strictness as tb_systolic_array.cpp)
// -----------------------------------------------------------------------------
struct TestCase {
    std::string          name;
    int                  M = 0, K = 0, Ncol = 0;
    std::vector<int>     A, W;
    std::vector<int32_t> Y;
};

static bool load_cases(const char* path, std::vector<TestCase>& out) {
    std::ifstream f(path);
    if (!f) { std::printf("  VECTOR FILE ERROR: cannot open %s\n", path); return false; }
    std::string line;
    TestCase cur;
    bool open = false;
    long declared = -1;
    size_t first = out.size();
    auto finish = [&]() -> bool {
        if (!open) return true;
        if (cur.name.empty() || cur.M <= 0 || cur.K <= 0 || cur.Ncol <= 0 ||
            cur.A.size() != size_t(cur.M) * cur.K ||
            cur.W.size() != size_t(cur.K) * cur.Ncol ||
            cur.Y.size() != size_t(cur.M) * cur.Ncol) {
            std::printf("  VECTOR FILE ERROR in case '%s': bad sizes\n", cur.name.c_str());
            return false;
        }
        out.push_back(cur);
        open = false;
        return true;
    };
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream is(line);
        std::string tag; is >> tag;
        if (tag == "NCASES") {
            is >> declared;
        } else if (tag == "CASE") {
            if (!finish()) return false;
            cur = TestCase(); is >> cur.name; open = true;
        } else if (tag == "M") {
            std::string k, n;
            if (!(is >> cur.M >> k >> cur.K >> n >> cur.Ncol)) {
                std::printf("  VECTOR FILE ERROR: bad dimension line\n"); return false;
            }
        } else if (tag == "A" || tag == "W" || tag == "Y") {
            if (!open) { std::printf("  VECTOR FILE ERROR: data before CASE\n"); return false; }
            std::vector<int> v; int x;
            while (is >> x) v.push_back(x);
            if (tag == "A") cur.A = v;
            else if (tag == "W") cur.W = v;
            else cur.Y.assign(v.begin(), v.end());
        } else {
            std::printf("  VECTOR FILE ERROR: unknown tag '%s'\n", tag.c_str());
            return false;
        }
    }
    if (!finish()) return false;
    if (declared < 0 || size_t(declared) != out.size() - first) {
        std::printf("  VECTOR FILE ERROR: %s: NCASES does not match the file\n", path);
        return false;
    }
    return true;
}

// Independent reference: the dumbest possible triple loop.
static std::vector<int32_t> reference_matmul(const TestCase& c) {
    std::vector<int32_t> Y(size_t(c.M) * c.Ncol, 0);
    for (int m = 0; m < c.M; ++m)
        for (int j = 0; j < c.Ncol; ++j) {
            int64_t acc = 0;
            for (int i = 0; i < c.K; ++i)
                acc += int64_t(c.A[m * c.K + i]) * int64_t(c.W[i * c.Ncol + j]);
            Y[m * c.Ncol + j] = int32_t(acc);
        }
    return Y;
}

struct Rng {
    uint32_t s;
    explicit Rng(uint32_t seed) : s(seed ? seed : 1u) {}
    uint32_t next() { s = s * 1664525u + 1013904223u; return s >> 8; }
    bool pct(int p) { return int(next() % 100) < p; }      // true with p %
    uint64_t u64() { return (uint64_t(next()) << 40) ^ (uint64_t(next()) << 16) ^ next(); }
};

// -----------------------------------------------------------------------------
// The bench: clock, stream source, stream sink, AXI-Lite master
// -----------------------------------------------------------------------------
struct Beat { uint64_t data; bool last; };

struct Bench {
    Vsystolic_axi* d;
    VerilatedVcdC* tfp = nullptr;
    bool           tracing = false;
    uint64_t       time_ps = 0;
    Rng            rng{12345};

    // stream source (the DMA's MM2S side)
    std::deque<Beat> src;
    bool src_valid = false;
    Beat src_cur{0, false};
    int  in_gap_pct = 0;

    // stream sink (the DMA's S2MM side)
    std::vector<std::vector<uint32_t>> sink;
    std::vector<bool> sink_last;
    int  out_stall_pct = 0;

    // AXIS rule check on the wrapper's output
    bool     out_held = false;
    std::vector<uint32_t> held_data;
    bool     held_last = false;

    // AXI-Lite outputs, sampled just before each rising edge
    bool awready = false, wready = false, bvalid = false;
    bool arready = false, rvalid = false;
    uint32_t rdata = 0;

    explicit Bench(Vsystolic_axi* dut) : d(dut) {
        d->s_axi_awvalid = 0; d->s_axi_wvalid = 0; d->s_axi_bready = 0;
        d->s_axi_arvalid = 0; d->s_axi_rready = 0;
        d->s_axis_tvalid = 0; d->m_axis_tready = 0;
    }

    void dump() { if (tfp && tracing) tfp->dump(time_ps); time_ps += 5000; }

    std::vector<uint32_t> out_words() const {
        std::vector<uint32_t> w(WPB);
#if OUT_W > 64
        for (int k = 0; k < WPB; ++k) w[k] = d->m_axis_tdata[k];
#elif OUT_W == 64
        w[0] = uint32_t(d->m_axis_tdata); w[1] = uint32_t(d->m_axis_tdata >> 32);
#else
        w[0] = uint32_t(d->m_axis_tdata);
#endif
        return w;
    }

    // One clock cycle. AXI-Lite inputs are set by the caller beforehand.
    void tick() {
        // ---- source: raise valid at random; once raised, hold it ----
        if (!src_valid && !src.empty() && !rng.pct(in_gap_pct)) {
            src_cur = src.front(); src.pop_front(); src_valid = true;
        }
        d->s_axis_tvalid = src_valid;
        d->s_axis_tdata  = src_valid ? src_cur.data : rng.u64();   // garbage when idle
        d->s_axis_tlast  = src_valid ? src_cur.last : (rng.next() & 1);
        const bool ready = !rng.pct(out_stall_pct);
        d->m_axis_tready = ready;

        d->aclk = 0; d->eval(); dump();

        // ---- sample everything the rising edge will act on ----
        const bool in_fire = d->s_axis_tvalid && d->s_axis_tready;
        const bool ov = d->m_axis_tvalid;
        const std::vector<uint32_t> ow = out_words();
        const bool ol = d->m_axis_tlast;
        if (out_held) {
            check(ov, "AXIS: m_axis_tvalid dropped before the beat was taken");
            check(ow == held_data && ol == held_last,
                  "AXIS: m_axis_tdata/tlast changed while waiting for tready");
        }
        if (ov && ready) { sink.push_back(ow); sink_last.push_back(ol); }
        out_held = ov && !ready;
        held_data = ow; held_last = ol;
        const uint32_t keep_all = uint32_t((1ull << (OUT_W / 8)) - 1ull);
        check(uint32_t(d->m_axis_tkeep) == keep_all, "AXIS: tkeep not all ones");

        awready = d->s_axi_awready; wready = d->s_axi_wready; bvalid = d->s_axi_bvalid;
        arready = d->s_axi_arready; rvalid = d->s_axi_rvalid; rdata = d->s_axi_rdata;
        check(d->s_axi_bresp == 0 && d->s_axi_rresp == 0, "AXI-Lite: response not OKAY");

        d->aclk = 1; d->eval(); dump();
        if (in_fire) src_valid = false;
    }

    void idle(int n) { for (int i = 0; i < n; ++i) tick(); }

    void reset() {
        d->aresetn = 0; idle(4); d->aresetn = 1; idle(2);
    }

    // AXI-Lite write. Address and data are raised after independent random
    // delays (so either may come first), and the response is accepted after a
    // random delay. Address/data lines carry garbage while not valid.
    void lite_write(uint32_t addr, uint32_t data, uint32_t strb = 0xF) {
        int aw_dly = rng.next() % 3, w_dly = rng.next() % 3;
        bool aw_done = false, w_done = false;
        for (int guard = 0; guard < 200; ++guard) {
            d->s_axi_awvalid = !aw_done && aw_dly <= 0;
            d->s_axi_awaddr  = d->s_axi_awvalid ? addr : (rng.next() & 0x1F);
            d->s_axi_wvalid  = !w_done && w_dly <= 0;
            d->s_axi_wdata   = d->s_axi_wvalid ? data : rng.next();
            d->s_axi_wstrb   = d->s_axi_wvalid ? strb : (rng.next() & 0xF);
            d->s_axi_bready  = !rng.pct(30);
            const bool both_before = aw_done && w_done;
            tick();
            if (bvalid) check(both_before, "AXI-Lite: BVALID before address and data");
            if (d->s_axi_awvalid && awready) aw_done = true;
            if (d->s_axi_wvalid && wready)   w_done = true;
            if (d->s_axi_bready && bvalid) {
                d->s_axi_awvalid = 0; d->s_axi_wvalid = 0; d->s_axi_bready = 0;
                return;
            }
            --aw_dly; --w_dly;
        }
        check(false, "AXI-Lite: write never completed");
        d->s_axi_awvalid = 0; d->s_axi_wvalid = 0; d->s_axi_bready = 0;
    }

    uint32_t lite_read(uint32_t addr) {
        int ar_dly = rng.next() % 3;
        bool ar_done = false;
        for (int guard = 0; guard < 200; ++guard) {
            d->s_axi_arvalid = !ar_done && ar_dly <= 0;
            d->s_axi_araddr  = d->s_axi_arvalid ? addr : (rng.next() & 0x1F);
            d->s_axi_rready  = !rng.pct(30);
            const bool ar_before = ar_done;
            tick();
            if (rvalid) check(ar_before, "AXI-Lite: RVALID before the address");
            if (d->s_axi_arvalid && arready) ar_done = true;
            if (d->s_axi_rready && rvalid) {
                d->s_axi_arvalid = 0; d->s_axi_rready = 0;
                return rdata;
            }
            --ar_dly;
        }
        check(false, "AXI-Lite: read never completed");
        d->s_axi_arvalid = 0; d->s_axi_rready = 0;
        return 0xDEADBEEF;
    }
};

// -----------------------------------------------------------------------------
// One job
// -----------------------------------------------------------------------------
static uint64_t pack_row(const int* v) {
    uint64_t q = 0;
    for (int i = 0; i < N; ++i)
        q |= uint64_t(uint8_t(int8_t(v[i]))) << (DATA_W * i);
    return q;
}

// The input stream of one job: W rows bottom first, then A rows, TLAST last.
static std::vector<Beat> job_beats(const TestCase& c, int tlast_at = -1) {
    std::vector<Beat> v;
    for (int t = 0; t < N; ++t) v.push_back({pack_row(&c.W[(N - 1 - t) * N]), false});
    for (int m = 0; m < c.M; ++m) v.push_back({pack_row(&c.A[m * N]), false});
    v[tlast_at < 0 ? v.size() - 1 : size_t(tlast_at)].last = true;
    return v;
}

enum Mode { CLEAN = 0, IN_GAPS = 1, OUT_STALLS = 2, BOTH = 3 };
static const char* mode_name[] = {"clean", "in-gaps", "out-stalls", "both"};

struct JobOpts {
    Mode mode = CLEAN;
    bool preloaded = false;      // input beats already queued by the caller
    int  tlast_at = -1;          // misplace the input TLAST (-1 = correct)
    bool poke_while_busy = false;// write M and START during the job
};

static std::FILE* g_csv = nullptr;

static int run_job(Bench& h, const TestCase& c, const JobOpts& o) {
    const int before = g_fails;
    ++g_jobs;
    const std::string tag = "[" + c.name + " " + mode_name[o.mode] + "] ";

    h.in_gap_pct    = (o.mode == IN_GAPS || o.mode == BOTH) ? 35 : 0;
    h.out_stall_pct = (o.mode == OUT_STALLS || o.mode == BOTH) ? 40 : 0;
    if (!o.preloaded)
        for (const Beat& b : job_beats(c, o.tlast_at)) h.src.push_back(b);
    h.sink.clear(); h.sink_last.clear();

    h.lite_write(R_M, uint32_t(c.M));
    h.lite_write(R_CTRL, 1);

    if (o.poke_while_busy) {
        h.idle(N + 3);
        h.lite_write(R_M, 999);          // must be ignored
        h.lite_write(R_CTRL, 1);         // must be ignored
    }

    // Poll STATUS the way the board software will.
    const int limit = 40 * (3 * N + B * c.M) + 2000;
    uint32_t st = 0;
    int polls = 0;
    while (true) {
        st = h.lite_read(R_STATUS);
        if (st & 1u) break;
        if (++polls * 4 > limit) break;
        h.idle(int(h.rng.next() % 5));
    }
    check((st & 1u) == 1u, tag + "DONE never set (job hung)");
    check((st & 2u) == 0u, tag + "BUSY still set after DONE");
    check(bool(st & 4u) == (o.tlast_at >= 0), tag + "TLAST_ERR has the wrong value");

    // No further beats may appear after the job.
    const size_t n_beats = h.sink.size();
    h.idle(6);
    check(h.sink.size() == n_beats, tag + "output beats after the job ended");

    // ---- results: beats -> rows -> compare ----
    check(n_beats == size_t(c.M) * B, tag + "wrong number of output beats: " +
          std::to_string(n_beats) + " expected " + std::to_string(c.M * B));
    for (size_t k = 0; k < n_beats; ++k)
        if (h.sink_last[k] != (k + 1 == size_t(c.M) * B)) {
            check(false, tag + "TLAST on output beat " + std::to_string(k));
            break;
        }
    std::vector<int32_t> got(size_t(c.M) * N, 0);
    for (size_t k = 0; k < n_beats && k < size_t(c.M) * B; ++k)
        for (int w = 0; w < WPB; ++w)
            got[k * WPB + w] = int32_t(h.sink[k][w]);
    const std::vector<int32_t> ref = reference_matmul(c);
    int bad = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        ++g_checks;
        if (ref[i] != c.Y[i] || got[i] != c.Y[i]) {
            if (bad++ < 4)
                std::printf("  FAIL %sY[%zu][%zu] rtl %d numpy %d c++ %d\n", tag.c_str(),
                            i / N, i % N, got[i], c.Y[i], ref[i]);
            ++g_fails;
        }
    }

    // ---- counters ----
    const uint32_t total = h.lite_read(R_TOTAL), adv = h.lite_read(R_ADV);
    const uint32_t iw = h.lite_read(R_IN_WAIT), ow = h.lite_read(R_OUT_WAIT);
    const uint32_t M = uint32_t(c.M);
    check(adv == M + 2 * N - 2, tag + "CYC_ADV " + std::to_string(adv) +
          " predicted " + std::to_string(M + 2 * N - 2));
    check(total == N + adv + iw + ow + (B - 1) * M + 1,
          tag + "cycle accounting identity broken: total " + std::to_string(total));
    if (o.mode == CLEAN && !o.poke_while_busy) {
        check(total == 3 * N - 1 + B * M, tag + "CYC_TOTAL " + std::to_string(total) +
              " predicted " + std::to_string(3 * N - 1 + B * M));
        check(iw == 0 && ow == 0, tag + "wait counters non-zero in a clean job");
    }
    if (o.poke_while_busy)
        check(h.lite_read(R_M) == M, tag + "M register changed while busy");

    if (g_csv)
        std::fprintf(g_csv, "%s,%s,%d,%d,%u,%u,%u,%u,%d,%d\n", c.name.c_str(),
                     mode_name[o.mode], c.M, B, total, adv, iw, ow,
                     3 * N - 1 + B * c.M, c.M + 2 * N - 2);
    return g_fails - before;
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Verilated::randReset(2);          // un-reset registers start random
    Verilated::randSeed(20261216);

    std::printf("=== tb_systolic_axi: AXI wrapper, %dx%d array, OUT_W=%d (B=%d beats/row) ===\n",
                N, N, OUT_W, B);
    std::vector<TestCase> cases;
    const char* files[] = {"vectors/array_tests.txt", "vectors/axi_tests.txt"};
    for (const char* f : files)
        if (!load_cases(f, cases)) {
            std::printf("\nERROR: test vectors missing or invalid (run `make vectors`)\n");
            return 2;
        }

    Vsystolic_axi* dut = new Vsystolic_axi;
    Bench h(dut);
    Verilated::traceEverOn(true);
    h.tfp = new VerilatedVcdC;
    dut->trace(h.tfp, 99);
    const std::string vcd = "waves_systolic_axi_w" + std::to_string(OUT_W) + ".vcd";
    h.tfp->open(vcd.c_str());
    const std::string csv = "axi_cycles_w" + std::to_string(OUT_W) + ".csv";
    g_csv = std::fopen(csv.c_str(), "w");
    if (g_csv) std::fprintf(g_csv, "case,mode,M,B,cyc_total,cyc_adv,cyc_in_wait,"
                                   "cyc_out_wait,predicted_total_clean,predicted_adv\n");

    h.reset();                        // the ONLY reset

    // ---- identity register ----
    const uint32_t info = h.lite_read(R_INFO);
    check(info == ((uint32_t(OUT_W / 8) << 24) | (ACC_W << 16) | (DATA_W << 8) | N),
          "INFO register wrong");

    // ---- every case: clean, then with stalls; back to back, no reset ----
    std::vector<const TestCase*> usable;
    for (size_t i = 0; i < cases.size(); ++i) {
        const TestCase& c = cases[i];
        if (c.K != N || c.Ncol != N) { std::printf("  SKIP %s\n", c.name.c_str()); continue; }
        usable.push_back(&c);
        JobOpts o;
        h.tracing = (c.name.rfind("mnist_l1", 0) == 0);   // waveform: MNIST tile
        const int b1 = run_job(h, c, o);
        h.tracing = false;
        o.mode = Mode(1 + i % 3);
        const int b2 = run_job(h, c, o);
        std::printf("  %-22s M=%-5d clean %-4s %-10s %s\n", c.name.c_str(), c.M,
                    b1 ? "FAIL" : "ok", mode_name[o.mode], b2 ? "FAIL" : "ok");
    }

    // ---- control corner cases ----
    std::printf("  --- control corner cases ---\n");
    const TestCase& a = *usable[usable.size() / 2];
    const TestCase& b = *usable[usable.size() / 3];
    {
        // START with M = 0 must be ignored: nothing starts, nothing is consumed.
        const int before = g_fails;
        h.lite_write(R_M, 0);
        h.lite_write(R_CTRL, 1);
        h.idle(10);
        const uint32_t st = h.lite_read(R_STATUS);
        check((st & 2u) == 0u, "START with M=0 made the wrapper busy");
        std::printf("    START with M=0 ignored            %s\n", g_fails > before ? "FAIL" : "ok");
    }
    {
        // Byte strobes on the M register.
        const int before = g_fails;
        h.lite_write(R_M, 0x12345678u, 0x3);
        check(h.lite_read(R_M) == 0x5678u, "partial write to M (strobes 0b0011)");
        h.lite_write(R_M, 0xAB000000u, 0x8);
        check(h.lite_read(R_M) == 0xAB005678u, "partial write to M (strobes 0b1000)");
        std::printf("    byte strobes on M                  %s\n", g_fails > before ? "FAIL" : "ok");
    }
    {
        JobOpts o; o.mode = BOTH; o.poke_while_busy = true;
        const int bad = run_job(h, a, o);
        std::printf("    M and START written while busy     %s\n", bad ? "FAIL" : "ok");
    }
    {
        // TLAST after the last WEIGHT row (as if weights and activations were
        // sent as two DMA transfers): must be flagged, result still correct.
        JobOpts o; o.tlast_at = N - 1;
        int bad = run_job(h, a, o);
        o = JobOpts(); o.mode = IN_GAPS;                 // and START clears it
        bad += run_job(h, b, o);
        std::printf("    misplaced input TLAST flagged      %s\n", bad ? "FAIL" : "ok");
    }
    {
        // Two jobs queued in the input stream at once: the first job must take
        // exactly N + M beats and leave the second job's beats alone.
        int bad = 0;
        for (const Beat& x : job_beats(a)) h.src.push_back(x);
        for (const Beat& x : job_beats(b)) h.src.push_back(x);
        JobOpts o; o.mode = BOTH; o.preloaded = true;
        bad += run_job(h, a, o);
        const size_t left = h.src.size() + (h.src_valid ? 1 : 0);
        check(left == size_t(N + b.M), "first job consumed beats of the second job");
        bad += (left != size_t(N + b.M));
        bad += run_job(h, b, o);
        std::printf("    second job queued behind the first %s\n", bad ? "FAIL" : "ok");
    }

    h.tfp->close();
    if (g_csv) std::fclose(g_csv);
    delete dut;

    std::printf("-----------------------------------------------\n");
    if (g_jobs == 0 || g_checks == 0) {
        std::printf("FAIL: tb_systolic_axi -- nothing was actually checked\n");
        return 2;
    }
    std::printf("%s: tb_systolic_axi OUT_W=%d -- %d jobs, %d checks, %d failures\n",
                g_fails ? "FAIL" : "PASS", OUT_W, g_jobs, g_checks, g_fails);
    std::printf("waveform: tb/%s (the MNIST layer-1 tile, clean run)\n", vcd.c_str());
    std::printf("cycle table: tb/%s\n", csv.c_str());
    return g_fails ? 1 : 0;
}
