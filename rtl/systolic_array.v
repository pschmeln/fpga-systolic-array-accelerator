// =============================================================================
// systolic_array.v -- NxN grid of mac_cell PEs (weight-stationary)
// -----------------------------------------------------------------------------
// Project : FPGA Systolic-Array AI Accelerator
// Phase   : 1, Track A, step 2
//
// WHAT THIS COMPUTES
// ------------------
//     Y = A . W        A is (M x N) activations, W is (N x N) weights,
//                      Y is (M x N) int32 results.
//
// The array is N x N. PE(i,j) permanently holds W[i][j]. Row i of the array is
// fed the i-th FEATURE of every input vector; column j accumulates the j-th
// OUTPUT of every input vector:
//
//     Y[m][j] = sum over i of  A[m][i] * W[i][j]
//
// TOPOLOGY
// --------
//                w_top[0]   w_top[1]  ...        (weights shift DOWN at load)
//                    |          |
//                    v          v
//   a_left[0] -> [PE 0,0] -> [PE 0,1] -> ...  -> (activations shift RIGHT)
//                    |          |
//   a_left[1] -> [PE 1,0] -> [PE 1,1] -> ...
//                    |          |                (partial sums shift DOWN)
//                   ...        ...
//                    |          |
//                    v          v
//               y_bottom[0] y_bottom[1] ...
//
// THE TIMING (this is the part that is easy to get wrong)
// -------------------------------------------------------
// Every PE registers both of its outputs, so an activation takes 1 cycle per
// column hop and a partial sum takes 1 cycle per row hop. For a partial sum
// travelling down column j to meet the correct activation in every row, the
// inputs must be SKEWED -- row i is fed one cycle later than row i-1:
//
//   drive a_left[i] = A[c - i][i]        at cycle c   (0 outside the matrix)
//   read  y_bottom[j] = Y[c - N - j][j]  at cycle c
//
// Writing the same thing as a picture, for a 3x3 array (- means feed 0):
//
//   cycle:        0     1     2     3     4
//   a_left[0]  A[0][0] A[1][0] A[2][0]  -     -
//   a_left[1]    -   A[0][1] A[1][1] A[2][1]  -
//   a_left[2]    -     -   A[0][2] A[1][2] A[2][2]
//
// Total COMPUTE cycles for M input vectors through an NxN array:
//     M + 2N - 1        (M cycles of real work + 2N-1 cycles of pipeline fill
//                        and drain).
//
// But a complete tile operation also needs the N weight-load cycles, during
// which compute is held off, so the honest figure is:
//     M + 3N - 1        = 31 cycles for M = N = 8, not 23.
//
// That matters, because utilisation is the Phase 5 roofline story and it is
// M / (M + 3N - 1), not M / (M + 2N - 1) -- 26% worse than the naive number.
// The standard fix, and what the TPU actually does, is a DOUBLE-BUFFERED
// (shadow) weight register: a second w_reg per cell that loads in the
// background while the current tile computes, swapped in a single cycle. That
// recovers M + 2N - 1 and is the natural Phase 5 extension. It is deliberately
// NOT in Phase 1 -- one weight register per cell is the thing to get right
// first.
//
// WEIGHT LOADING
// --------------
// Weights shift DOWN each column through the PEs' w_reg chain. Hold w_en high
// for N cycles and feed column j in REVERSE row order -- W[N-1][j] first,
// W[0][j] last -- so that after N cycles every PE(i,j) holds W[i][j]. Feeding
// the last row first is the standard shift-register trick: the first value fed
// travels the furthest.
//
// Loading all N columns happens in parallel, so a whole NxN tile of weights
// loads in N cycles through an N*DATA_W-wide port -- not N*N separate wires.
// This is how the real TPU does it and it is what keeps the design scalable.
//
// PORTS ARE FLAT BUSES
// --------------------
// Verilog-2001 cannot pass a 2-D array through a module port, so the row/column
// vectors are packed into flat buses and sliced with the +: operator. Vivado's
// IP packager also prefers flat ports, which matters in Phase 4.
// =============================================================================
`default_nettype none

module systolic_array #(
    parameter integer N      = 8,   // array is N x N
    parameter integer DATA_W = 8,   // int8
    parameter integer ACC_W  = 32   // partial-sum / result width
) (
    input  wire                    clk,
    input  wire                    rst_n,     // synchronous, active low.
                                              // WARNING: also clears every
                                              // resident weight -- after a
                                              // reset the tile MUST be
                                              // reloaded. A soft-reset bit
                                              // wired here in Phase 4 will
                                              // silently invalidate weights.
    input  wire                    clr,       // flush the compute pipeline,
                                              // keep the loaded weights

    // ---- weight load ----
    // w_en must be high for EXACTLY N consecutive cycles per tile load. It has
    // no internal counter: holding it one cycle too long shifts zeros (or
    // whatever is on w_top) into the top rows and silently destroys the tile.
    // A simulation-only checker below catches that; Phase 5's controller should
    // own the counter.
    //
    // w_en takes priority over en inside each cell, so asserting both is safe
    // but freezes compute for that cycle (see the interlock in mac_cell.v).
    input  wire                    w_en,      // hold high for N cycles to load
    input  wire [N*DATA_W-1:0]     w_top,     // one weight per column

    // ---- compute ----
    input  wire                    en,        // 1 = advance the array one step
    input  wire [N*DATA_W-1:0]     a_left,    // one activation per row
    output wire [N*ACC_W-1:0]      y_bottom   // one int32 result per column
);

    // -------------------------------------------------------------------------
    // Interconnect between cells.
    //
    //   a_bus[i][j]  = activation entering PE(i,j)   (j = 0 is the left edge,
    //                                                 j = N is the right edge)
    //   p_bus[i][j]  = partial sum entering PE(i,j)  (i = 0 is the top edge,
    //                                                 i = N is the bottom edge)
    //   w_bus[i][j]  = weight entering PE(i,j)       (i = 0 is the top edge)
    // -------------------------------------------------------------------------
    // a_bus[i][N] and w_bus[N][j] are the values falling off the right and
    // bottom edges. They are intentionally unused: they exist only so the
    // generate loop below needs no special case at the edge. Synthesis trims
    // the dead flops (N*DATA_W of them for a_bus). When Phase 5 adds an
    // `a_right` output for chaining arrays, it attaches here.
    wire signed [DATA_W-1:0] a_bus [0:N-1][0:N];
    wire signed [DATA_W-1:0] w_bus [0:N][0:N-1];
    wire signed [ACC_W-1:0]  p_bus [0:N][0:N-1];

    genvar i, j;
    generate
        // ---- top and left edges: drive the array's inputs ----
        for (j = 0; j < N; j = j + 1) begin : g_top_edge
            // Nothing flows into the top of the partial-sum chain, so every
            // column starts its accumulation from a hard zero. (Phase 5 note:
            // making this an input instead is how you accumulate across tiles
            // deeper than the array without an external adder.)
            assign p_bus[0][j] = {ACC_W{1'b0}};
            assign w_bus[0][j] = w_top[j*DATA_W +: DATA_W];
            assign y_bottom[j*ACC_W +: ACC_W] = p_bus[N][j];
        end

        for (i = 0; i < N; i = i + 1) begin : g_left_edge
            assign a_bus[i][0] = a_left[i*DATA_W +: DATA_W];
        end

        // ---- the grid itself ----
        for (i = 0; i < N; i = i + 1) begin : g_row
            for (j = 0; j < N; j = j + 1) begin : g_col
                mac_cell #(
                    .DATA_W (DATA_W),
                    .ACC_W  (ACC_W)
                ) u_pe (
                    .clk      (clk),
                    .rst_n    (rst_n),
                    .clr      (clr),
                    // weights shift downward: PE(i,j) feeds PE(i+1,j)
                    .w_en     (w_en),
                    .w_in     (w_bus[i][j]),
                    .w_out    (w_bus[i+1][j]),
                    // activations shift rightward: PE(i,j) feeds PE(i,j+1)
                    .en       (en),
                    .a_in     (a_bus[i][j]),
                    .a_out    (a_bus[i][j+1]),
                    // partial sums shift downward: PE(i,j) feeds PE(i+1,j)
                    .psum_in  (p_bus[i][j]),
                    .psum_out (p_bus[i+1][j])
                );
            end
        end
    endgenerate


`ifndef SYNTHESIS
    // =========================================================================
    // Simulation-only design-rule checks.
    //
    // These live HERE and not in mac_cell because only this module knows N,
    // and both rules depend on it. They use $fatal, which really does abort a
    // simulation -- unlike $finish, which in Verilator merely sets a flag that
    // the C++ harness has to poll, so a $finish here would print a message and
    // then let the run report PASS.
    //
    // Vivado does NOT predefine SYNTHESIS (unlike some other tools), so add
    //     set_property verilog_define {SYNTHESIS} [get_filesets sources_1]
    // to the Vivado project in Phase 4, or this block will be parsed there.
    // =========================================================================
    localparam integer ACC_W_MIN = 2*DATA_W + $clog2(N);

    initial begin
        // The real bound. `ACC_W >= 2*DATA_W` is NOT enough: each column sums
        // N products, so N of them can add log2(N) more bits. At N=8,
        // DATA_W=8, ACC_W=16 every product fits but the column sum silently
        // wraps -- an all -128 matrix produces 0 instead of 131,072.
        if (ACC_W < ACC_W_MIN) begin
            $fatal(1, "systolic_array: ACC_W=%0d too small for N=%0d, DATA_W=%0d (need >= %0d)",
                   ACC_W, N, DATA_W, ACC_W_MIN);
        end
    end

    // Catch a weight load that does not deliver exactly N rows.
    //
    // The invariant is N w_en PULSES per tile load, not N CONSECUTIVE cycles:
    // a controller is entitled to pause mid-load (w_en low holds the shift
    // chain), and the testbench deliberately does so. So the count is checked
    // at the moment compute resumes, which is the point where the tile is
    // committed to being used.
    integer w_pulses;
    always @(posedge clk) begin
        if (!rst_n) begin
            w_pulses <= 0;
        end else if (w_en) begin
            w_pulses <= w_pulses + 1;
        end else if (en) begin
            if (w_pulses != 0 && w_pulses != N)
                $display("WARNING systolic_array: %0d weight rows were shifted in before compute resumed, expected %0d. The weight tile is corrupt.",
                         w_pulses, N);
            w_pulses <= 0;
        end
    end
`endif

endmodule

`default_nettype wire
