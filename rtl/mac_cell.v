// =============================================================================
// mac_cell.v -- one Processing Element (PE) of the systolic array
// -----------------------------------------------------------------------------
// Project : FPGA Systolic-Array AI Accelerator
// Phase   : 1, Track A, step 1
//
// WHAT THIS IS
// ------------
// One cell of the grid. It holds a single int8 weight and, every clock tick,
// does exactly one multiply-accumulate:
//
//        psum_out = psum_in + (a_in * w_reg)
//
// and simultaneously hands its activation to the neighbour on its right:
//
//        a_out    = a_in
//
// That is the whole cell. The speed of the accelerator comes from having 64 of
// these (8x8) all doing it on the same clock edge.
//
// DATAFLOW: "WEIGHT STATIONARY"
// -----------------------------
// The weight is loaded once and never moves again. Activations flow LEFT->RIGHT,
// partial sums flow TOP->BOTTOM. Because the weight stays put, each weight is
// read from memory exactly once per tile instead of once per multiply -- that
// memory-traffic saving is the real reason this beats a CPU, more so than the
// raw parallelism.
//
//                       w_in (from PE above, during load)
//                            |
//                psum_in ----v----
//                    |   [ w_reg ]  |
//       a_in  ------>|    (x)(+)    |------> a_out   (registered, 1 cycle)
//                    |______________|
//                            |
//                       psum_out  (registered, 1 cycle)
//
// TWO SEPARATE PATHS THROUGH THE CELL
// -----------------------------------
//  1. Weight path  (w_in -> w_reg -> w_out): a vertical SHIFT REGISTER used only
//     while loading. Column j is filled from the top; see systolic_array.v for
//     the ordering (bottom row first).
//  2. Compute path (a_in/psum_in -> a_out/psum_out): runs every cycle that
//     `en` is high.
//
// WHY BOTH OUTPUTS ARE REGISTERED
// -------------------------------
// Registering a_out and psum_out is what makes this a *systolic* array rather
// than one enormous combinational adder tree. Each hop costs a clock cycle, but
// the longest DATAPATH combinational path in the design is just
// "one 8x8 multiply + one 32-bit add" -- constant, no matter how big the array
// grows. Growing the array adds latency (cycles), not datapath critical path.
//
// Two honest caveats to that story:
//   * That constant path is itself the fmax limiter. There is no register
//     between the multiplier and the adder, so this infers a DSP48E1 with only
//     the output register used (PREG=1, AREG=BREG=MREG=0). Expect roughly
//     150-200 MHz on a -1 speed grade, not the ~460 MHz a fully pipelined
//     DSP48E1 can reach. Adding an internal multiplier register would buy the
//     clock rate at the cost of one more cycle of skew per hop.
//   * `en`, `w_en` and `rst_n` fan out to all N*N cells (64 at N=8, 256 at
//     N=16). At larger N the control-net fanout, not the multiply, may set the
//     clock.
//
// WHY SYNCHRONOUS RESET (and not async like rtl/counter.v)
// --------------------------------------------------------
// On Xilinx 7-series, the DSP48E1 hard multiplier-accumulator block has only
// SYNCHRONOUS reset inputs on its internal pipeline registers. If this code used
// an asynchronous reset, Vivado could not pack these registers into the DSP and
// would build them out of fabric LUTs/FFs instead -- burning logic and hurting
// fmax. Synchronous reset here is a deliberate choice to let this cell infer as
// a single DSP48 slice.
//
// PARAMETERS
//   DATA_W : width of activations and weights (8 = int8)
//   ACC_W  : width of the partial-sum path.
//            Required: ACC_W >= 2*DATA_W + clog2(N), where N is the array
//            height. This bound is CHECKED IN systolic_array.v, not here -- a
//            single cell cannot see N, so it cannot check its own contract.
//            Inside an 8x8 array the accumulator only ever sums 8 products, so
//            the worst case is 8 * 16384 = 131,072 -> 18 bits. (The 784-deep
//            MNIST layer needs 25 bits, but that sum is accumulated ACROSS
//            tiles, outside this array -- see systolic_array.v.) ACC_W = 32
//            covers both with room to spare, so no saturation logic is needed
//            anywhere in the datapath.
// =============================================================================
`default_nettype none

// (* use_dsp = "yes" *) asks Vivado to map the multiply-add onto a DSP48E1
// slice rather than building it from LUTs. An 8x8 multiply is small enough that
// synthesis may otherwise choose fabric; on a Zynq-7020 there are 220 DSPs and
// an 8x8 array needs only 64, so spending them is the right call. Verify
// against the synthesis report rather than trusting this attribute.
(* use_dsp = "yes" *)
module mac_cell #(
    parameter integer DATA_W = 8,
    parameter integer ACC_W  = 32
) (
    input  wire                     clk,
    input  wire                     rst_n,    // synchronous, active low.
                                              // NOTE: this also clears the
                                              // resident WEIGHT, so a reset
                                              // means the tile must be
                                              // reloaded. Use `clr` to flush
                                              // the pipeline and keep weights.
    input  wire                     clr,      // synchronous: clear the compute
                                              // pipeline only, weight survives

    // ---- weight load path (vertical shift register) ----
    input  wire                     w_en,     // 1 = shift one weight down
    input  wire signed [DATA_W-1:0] w_in,     // from the PE above
    output wire signed [DATA_W-1:0] w_out,    // to the PE below

    // ---- compute path ----
    input  wire                     en,       // 1 = advance one MAC step
    input  wire signed [DATA_W-1:0] a_in,     // activation from the left
    output reg  signed [DATA_W-1:0] a_out,    // activation to the right
    input  wire signed [ACC_W-1:0]  psum_in,  // partial sum from above
    output reg  signed [ACC_W-1:0]  psum_out  // partial sum to below
);

    // The resident weight. Also acts as one stage of the load shift register.
    reg signed [DATA_W-1:0] w_reg;

    // -------------------------------------------------------------------------
    // The multiply.
    //
    // Both operands are declared `signed`, so this is a SIGNED multiply: Verilog
    // sign-extends each operand to the 2*DATA_W context width before
    // multiplying. Getting this wrong is the classic int8 bug -- an unsigned
    // multiply would turn -1 (0xFF) into +255 and every negative weight would
    // silently produce the wrong answer.
    //
    // 2*DATA_W is exactly wide enough and never overflows:
    //   most positive product: -128 * -128 = +16384  (fits in 16-bit signed)
    //   most negative product: -128 * +127 = -16256
    // -------------------------------------------------------------------------
    wire signed [2*DATA_W-1:0] product;
    assign product = a_in * w_reg;

    // Widen the product to the accumulator width by EXPLICIT SIGN EXTENSION:
    // replicate the product's sign bit (its MSB) into all the new upper bits.
    // Verilog would sign-extend this automatically because both sides are
    // declared `signed`, but writing it out means the intent survives a copy
    // into a tool or a module that forgets the `signed` keyword -- and lint
    // tools (correctly) flag the implicit version as a width mismatch.
    //
    //   product = 16'hFFFF (-1)  ->  product_ext = 32'hFFFFFFFF (-1)   <- right
    //   zero-extension would give 32'h0000FFFF (+65535)                <- wrong
    wire signed [ACC_W-1:0] product_ext;
    assign product_ext = {{(ACC_W-2*DATA_W){product[2*DATA_W-1]}}, product};

    assign w_out = w_reg;

    // -------------------------------------------------------------------------
    // CONTROL INTERLOCK: weight load always wins over compute.
    //
    // Without this, asserting w_en and en together lets the cell shift in a new
    // weight AND multiply with the OLD one in the same cycle. That is not an X
    // and not a crash -- it is a deterministic wrong answer, which is the worst
    // kind, because simulation shows nothing unusual. A single stray w_en cycle
    // during a stream corrupts essentially the whole output tile.
    //
    // Since w_en and en will eventually come from a tiling FSM (Phase 5) and
    // ultimately from AXI register writes (Phase 4), the safe thing is to make
    // the illegal combination structurally impossible rather than to document
    // it and hope. The cost is one AND gate per cell.
    // -------------------------------------------------------------------------
    wire step = en & ~w_en;

    // ---- weight shift register ----
    always @(posedge clk) begin
        if (!rst_n)
            w_reg <= {DATA_W{1'b0}};
        else if (w_en)
            w_reg <= w_in;
        // else: hold. This "hold" is what makes the dataflow weight-stationary.
    end

    // ---- compute pipeline ----
    always @(posedge clk) begin
        if (!rst_n || clr) begin
            a_out    <= {DATA_W{1'b0}};
            psum_out <= {ACC_W{1'b0}};
        end else if (step) begin
            a_out    <= a_in;
            psum_out <= psum_in + product_ext;
        end
        // else: hold both. `en` low stalls the whole array in place, which the
        // Phase 5 tiling controller will use to pause while a new weight tile
        // is shifted in. Priority is rst_n > clr > step.
    end


endmodule

`default_nettype wire
