// =============================================================================
// tb_systolic_array.cpp -- Verilator testbench for rtl/systolic_array.v
// -----------------------------------------------------------------------------
// Phase 1, Track A, step 2: "Testbench the whole array bit-exact against a
// NumPy matrix-multiply on random int8 matrices."
//
// THIS IS THE PHASE 1 DEFINITION OF DONE.
//
// THREE-WAY AGREEMENT
// -------------------
// Every test case is checked three ways, and all three must produce identical
// integers:
//
//   NumPy   (python/golden_model.py, written into tb/vectors/array_tests.txt)
//     ==
//   C++     (reference_matmul() below, written independently in this file)
//     ==
//   Verilog (the actual DUT)
//
// Why not just NumPy vs Verilog? Because a silent bug in the *file parser*
// would corrupt the NumPy answer and the Verilog would then be compared against
// garbage. The independent C++ matmul re-derives the answer from the same
// parsed A and W, so if the parse is wrong the C++ and NumPy answers diverge and
// the testbench says so instead of reporting a false pass. A checker that can
// share a bug with the thing it is checking is not a checker.
//
// The parser is also strict: it honours NCASES, checks that every A/W/Y line
// has exactly the number of elements the dimensions demand, rejects empty
// cases, and fails if zero cases were run. A truncated or mangled vector file
// must be an ERROR, not a quiet "0 cases, 0 failures, PASS".
//
// THE DRIVE SEQUENCE
// ------------------
//   1. reset               (en = 0, w_en = 0)   [first case only, see below]
//   2. load weights        N cycles, w_en = 1, feeding row N-1 FIRST, because
//                          weights shift downward and the first value fed
//                          travels the furthest. Randomly interrupted by pause
//                          cycles to prove w_en really gates the shift chain.
//   3. stream activations  en = 1, row i fed one cycle later than row i-1:
//                             a_left[i] = A[c - i][i]  at cycle c
//   4. collect results     column j lags column 0 by j cycles:
//                             y_bottom[j] = Y[c - N - j][j]  at cycle c
//
// If step 3 or 4 is off by a single cycle the answers come out shifted, not
// wrong-looking, which is why the skew is derived on paper in
// rtl/systolic_array.v and cross-checked by SystolicModel in golden_model.py
// before the Verilog is ever blamed.
//
// BACK-TO-BACK TILES
// ------------------
// A dedicated test runs several matmuls with a weight reload between them and
// NO reset. That is exactly what the Phase 5 tiling controller will do, and
// without it a design that can only be loaded once per reset would pass
// everything. It works because p_bus[0][j] is a hard zero and the first legal
// read of column j is at cycle N+j, by which point every contribution has come
// from the new stream -- but "it works" is a claim that deserves a test.
// =============================================================================
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "Vsystolic_array.h"
#include "verilated.h"
#include "verilated_vcd_c.h"

static const int N      = 8;    // must match the RTL parameter
static const int DATA_W = 8;
static const int ACC_W  = 32;

static int g_fails = 0, g_checks = 0, g_cases = 0;

// -----------------------------------------------------------------------------
// One parsed test case from tb/vectors/array_tests.txt
// -----------------------------------------------------------------------------
struct TestCase {
    std::string          name;
    int                  M = 0, K = 0, Ncol = 0;
    std::vector<int>     A;   // M*K, row major
    std::vector<int>     W;   // K*N, row major
    std::vector<int32_t> Y;   // M*N, row major -- NumPy's answer
};

static std::vector<int> parse_ints(std::istringstream& is) {
    std::vector<int> v; int x;
    while (is >> x) v.push_back(x);
    return v;
}

// Validate one case. Returns false (and explains) if anything does not add up.
static bool validate(const TestCase& c) {
    auto bad = [&](const char* why) {
        std::printf("  VECTOR FILE ERROR in case '%s': %s\n",
                    c.name.c_str(), why);
        return false;
    };
    if (c.name.empty())                       return bad("missing name");
    if (c.M <= 0 || c.K <= 0 || c.Ncol <= 0)  return bad("non-positive M/K/N");
    if (c.A.size() != size_t(c.M) * c.K)      return bad("A has wrong element count");
    if (c.W.size() != size_t(c.K) * c.Ncol)   return bad("W has wrong element count");
    if (c.Y.size() != size_t(c.M) * c.Ncol)   return bad("Y has wrong element count");
    return true;
}

static bool load_cases(const char* path, std::vector<TestCase>& out) {
    std::ifstream f(path);
    if (!f) {
        std::printf("  VECTOR FILE ERROR: cannot open %s\n", path);
        return false;
    }
    std::string line;
    TestCase cur;
    bool open = false;
    long declared = -1;

    auto finish = [&]() -> bool {
        if (!open) return true;
        if (!validate(cur)) return false;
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
                std::printf("  VECTOR FILE ERROR: malformed dimension line: %s\n",
                            line.c_str());
                return false;
            }
        } else if (tag == "A" || tag == "W" || tag == "Y") {
            if (!open) {
                std::printf("  VECTOR FILE ERROR: '%s' line before any CASE\n",
                            tag.c_str());
                return false;
            }
            std::vector<int> v = parse_ints(is);
            if (tag == "A")      cur.A = v;
            else if (tag == "W") cur.W = v;
            else                 cur.Y.assign(v.begin(), v.end());
        } else {
            std::printf("  VECTOR FILE ERROR: unknown tag '%s'\n", tag.c_str());
            return false;
        }
    }
    if (!finish()) return false;

    // NCASES is a checksum, not decoration: a truncated file must be an error.
    if (declared < 0) {
        std::printf("  VECTOR FILE ERROR: no NCASES header\n");
        return false;
    }
    if (static_cast<size_t>(declared) != out.size()) {
        std::printf("  VECTOR FILE ERROR: header declares %ld cases, found %zu "
                    "(file truncated or corrupt)\n", declared, out.size());
        return false;
    }
    return true;
}

// -----------------------------------------------------------------------------
// Independent C++ reference. Deliberately the dumbest possible triple loop:
// obviously correct beats clever in a checker.
// -----------------------------------------------------------------------------
static std::vector<int32_t> reference_matmul(const TestCase& c) {
    std::vector<int32_t> Y(static_cast<size_t>(c.M) * c.Ncol, 0);
    for (int m = 0; m < c.M; ++m)
        for (int j = 0; j < c.Ncol; ++j) {
            int64_t acc = 0;
            for (int i = 0; i < c.K; ++i)
                acc += static_cast<int64_t>(c.A[m * c.K + i]) *
                       static_cast<int64_t>(c.W[i * c.Ncol + j]);
            Y[m * c.Ncol + j] = static_cast<int32_t>(acc);
        }
    return Y;
}

// -----------------------------------------------------------------------------
// Clock/IO harness
// -----------------------------------------------------------------------------
struct Harness {
    Vsystolic_array* dut;
    VerilatedVcdC*   tfp = nullptr;
    uint64_t         time_ns = 0;
    bool             tracing = false;

    int32_t y[N] = {0};   // y_bottom as seen DURING the current cycle

    explicit Harness(Vsystolic_array* d) : dut(d) {}

    void dump() { if (tfp && tracing) tfp->dump(time_ns); time_ns += 5; }

    // Pack N signed int8 values into the flat N*DATA_W bus.
    static uint64_t pack(const int* v) {
        uint64_t q = 0;
        for (int i = 0; i < N; ++i)
            q |= static_cast<uint64_t>(static_cast<uint8_t>(
                     static_cast<int8_t>(v[i]))) << (DATA_W * i);
        return q;
    }

    void cycle(const int* a_left, const int* w_top, bool en, bool w_en,
               bool clr = false) {
        dut->a_left = pack(a_left);
        dut->w_top  = pack(w_top);
        dut->en     = en;
        dut->w_en   = w_en;
        dut->clr    = clr;

        dut->clk = 0; dut->eval(); dump();
        // y_bottom is N*32 bits wide, so Verilator gives it as an array of
        // 32-bit words. Because ACC_W is exactly 32, word j IS column j -- no
        // shifting or masking. (Static assert below keeps that honest.)
        for (int j = 0; j < N; ++j)
            y[j] = static_cast<int32_t>(dut->y_bottom[j]);

        dut->clk = 1; dut->eval(); dump();
    }

    void reset(int cycles = 4) {
        int z[N] = {0};
        dut->rst_n = 0;
        for (int i = 0; i < cycles; ++i) cycle(z, z, false, false);
        dut->rst_n = 1;
    }
};

// Deterministic LCG, reseeded PER CASE so that adding, removing or reordering
// cases cannot silently reshuffle every later case's stall pattern.
struct Rng {
    uint32_t s;
    explicit Rng(uint32_t seed) : s(seed ? seed : 1u) {}
    uint32_t next() { s = s * 1664525u + 1013904223u; return s; }
};

static uint32_t seed_for(const std::string& name) {
    uint32_t h = 2166136261u;                       // FNV-1a
    for (char ch : name) { h ^= uint8_t(ch); h *= 16777619u; }
    return h;
}

static void fail(const TestCase& c, int m, int j, int32_t got, int32_t exp,
                 const char* who) {
    if (g_fails < 12)
        std::printf("  FAIL [%s] %s: Y[%d][%d] got %d, expected %d\n",
                    c.name.c_str(), who, m, j, got, exp);
    ++g_fails;
}

// -----------------------------------------------------------------------------
// Drive one matmul through the DUT. Does NOT reset unless asked -- the
// back-to-back test relies on that.
// -----------------------------------------------------------------------------
static std::vector<int32_t> drive(Harness& h, const TestCase& c, bool stall,
                                  bool reset_first, std::vector<char>& seen) {
    Rng rng(seed_for(c.name));
    int zeros[N] = {0};

    if (reset_first) h.reset();

    // ---- 2. weight load: N cycles, BOTTOM ROW FIRST ----
    for (int t = 0; t < N; ++t) {
        // Optional pause. w_en low must freeze the shift chain completely, even
        // with garbage on w_top. The Phase 5 controller will pause mid-load.
        if (stall && (rng.next() >> 13 & 3u) == 0u) {
            int junk[N];
            const uint32_t r = rng.next();
            for (int i = 0; i < N; ++i)
                junk[i] = static_cast<int8_t>((r >> (i * 3)) & 0xFF);
            h.cycle(junk, junk, /*en=*/false, /*w_en=*/false);
        }
        int w_top[N];
        const int src_row = N - 1 - t;             // N-1, N-2, ... 0
        for (int j = 0; j < N; ++j) w_top[j] = c.W[src_row * c.Ncol + j];
        h.cycle(zeros, w_top, /*en=*/false, /*w_en=*/true);
    }

    // ---- 3+4. stream activations, collect results ----
    std::vector<int32_t> got(static_cast<size_t>(c.M) * c.Ncol, 0);
    seen.assign(static_cast<size_t>(c.M) * c.Ncol, 0);
    const int total = c.M + 2 * N - 1;             // fill + work + drain

    // `cyc` counts LOGICAL cycles (steps the array actually takes). When
    // stalling is enabled, roughly a quarter of the wall-clock cycles have
    // en = 0 and `cyc` does not advance: the array must freeze completely and
    // resume exactly where it left off.
    //
    // During a stall the testbench deliberately drives GARBAGE on a_left and
    // w_top. If `en` and `w_en` really gate the registers, that garbage is
    // invisible; if they do not, the results are destroyed.
    int cyc = 0;
    const int guard_limit = total * 8 + 64;
    for (int guard = 0; cyc < total && guard < guard_limit; ++guard) {
        const uint32_t r = rng.next();
        if (stall && ((r >> 13) & 3u) == 0u) {
            int junk[N];
            for (int i = 0; i < N; ++i)
                junk[i] = static_cast<int8_t>((r >> (i * 3)) & 0xFF);
            h.cycle(junk, junk, /*en=*/false, /*w_en=*/false);
            continue;                              // cyc does NOT advance
        }
        int a_left[N];
        for (int i = 0; i < N; ++i) {
            const int m = cyc - i;                 // the skew
            a_left[i] = (m >= 0 && m < c.M) ? c.A[m * c.K + i] : 0;
        }
        h.cycle(a_left, zeros, /*en=*/true, /*w_en=*/false);
        for (int j = 0; j < c.Ncol; ++j) {
            const int m = cyc - N - j;             // column j lags by j
            if (m >= 0 && m < c.M) {
                got[m * c.Ncol + j] = h.y[j];
                seen[m * c.Ncol + j] = 1;
            }
        }
        ++cyc;
    }
    return got;
}

static int compare(const TestCase& c, const std::vector<int32_t>& got,
                   const std::vector<char>& seen, const char* who) {
    const int before = g_fails;
    for (int m = 0; m < c.M; ++m)
        for (int j = 0; j < c.Ncol; ++j) {
            const size_t k = static_cast<size_t>(m) * c.Ncol + j;
            ++g_checks;
            if (!seen[k]) { fail(c, m, j, 0, c.Y[k], "never produced"); continue; }
            if (got[k] != c.Y[k]) fail(c, m, j, got[k], c.Y[k], who);
        }
    return g_fails - before;
}

// Full check of one case: NumPy vs C++ first, then RTL vs both.
static int run_case(Harness& h, const TestCase& c, bool trace, bool stall) {
    h.tracing = trace;
    ++g_cases;
    const int before = g_fails;

    std::vector<int32_t> ref = reference_matmul(c);
    for (size_t i = 0; i < ref.size(); ++i) {
        ++g_checks;
        if (ref[i] != c.Y[i])
            fail(c, static_cast<int>(i / c.Ncol), static_cast<int>(i % c.Ncol),
                 ref[i], c.Y[i], "C++ vs NumPy");
    }

    std::vector<char> seen;
    std::vector<int32_t> got = drive(h, c, stall, /*reset_first=*/true, seen);
    compare(c, got, seen, "RTL vs NumPy");

    h.tracing = false;
    return g_fails - before;
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    static_assert(ACC_W == 32, "y_bottom unpacking assumes ACC_W == 32");

    const char* vec_path = (argc > 1 && argv[1][0] != '+')
                           ? argv[1] : "vectors/array_tests.txt";

    std::printf("=== tb_systolic_array: %dx%d weight-stationary int8 array ===\n",
                N, N);
    std::printf("vectors: %s\n", vec_path);

    std::vector<TestCase> cases;
    if (!load_cases(vec_path, cases) || cases.empty()) {
        std::printf("\nERROR: test vectors missing or invalid.\n"
                    "Regenerate them:\n"
                    "    cd ../python && python3 golden_model.py --emit\n"
                    "(or just run `make test` from tb/)\n");
        return 2;
    }

    Vsystolic_array* dut = new Vsystolic_array;
    Harness h(dut);
    Verilated::traceEverOn(true);
    h.tfp = new VerilatedVcdC;
    dut->trace(h.tfp, 8);
    h.tfp->open("waves_systolic_array.vcd");

    std::vector<const TestCase*> square;   // usable for the back-to-back test
    for (size_t i = 0; i < cases.size(); ++i) {
        const TestCase& c = cases[i];
        if (c.K != N || c.Ncol != N) {
            std::printf("  SKIP %s (K=%d N=%d, array is %dx%d)\n",
                        c.name.c_str(), c.K, c.Ncol, N, N);
            continue;
        }
        if (c.M == N) square.push_back(&c);
        // Run every third case with random stalls injected.
        const bool stall = (i % 3 == 2);
        const int  bad   = run_case(h, c, /*trace=*/i < 2, stall);
        std::printf("  %-22s M=%-3d %-9s %s\n", c.name.c_str(), c.M,
                    stall ? "(stalled)" : "", bad ? "FAILED" : "ok");
    }

    // -------------------------------------------------------------------------
    // Back-to-back tiles: ONE reset, then several matmuls with a weight reload
    // between each. This is the Phase 5 tiling pattern.
    // -------------------------------------------------------------------------
    if (square.size() >= 4) {
        std::printf("  --- back-to-back tiles (one reset, %d matmuls, "
                    "weights reloaded between) ---\n", 4);
        h.reset();
        int bad = 0;
        for (int k = 0; k < 4; ++k) {
            const TestCase& c = *square[square.size() - 4 + k];
            ++g_cases;
            std::vector<char> seen;
            std::vector<int32_t> got =
                drive(h, c, /*stall=*/k % 2 == 1, /*reset_first=*/false, seen);
            const int b = compare(c, got, seen, "RTL vs NumPy (back-to-back)");
            bad += b;
            std::printf("    reload #%d  %-18s %s\n", k, c.name.c_str(),
                        b ? "FAILED" : "ok");
        }
        if (!bad)
            std::printf("    weights reload correctly with no reset in between\n");
    }

    h.tfp->close();
    delete dut;

    std::printf("-----------------------------------------------\n");
    if (g_cases == 0 || g_checks == 0) {
        std::printf("FAIL: tb_systolic_array -- nothing was actually checked\n");
        return 2;
    }
    std::printf("%s: tb_systolic_array -- %d cases, %d checks, %d failures\n",
                g_fails ? "FAIL" : "PASS", g_cases, g_checks, g_fails);
    std::printf("waveform: tb/waves_systolic_array.vcd (first 2 cases)\n");
    return g_fails ? 1 : 0;
}
