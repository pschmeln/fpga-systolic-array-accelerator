// =============================================================================
// systolic_axi.v -- AXI wrapper around the NxN systolic array
// -----------------------------------------------------------------------------
// Project : FPGA Systolic-Array AI Accelerator
// Step    : E3a (AXI wrapper, verified in Verilator before any board work)
//           X1b (k-tile accumulation in the fabric: KT passes per job, see
//                "K-TILE ACCUMULATION" below; KT = 1 is exactly the E3a job)
//
// WHAT THIS ADDS TO systolic_array.v
// ----------------------------------
// The bare array needs a very particular drive pattern: weights fed bottom row
// first, activations skewed one cycle per row, results read with a matching
// skew per column. This wrapper does all of that in hardware, so the processor
// only has to send plain row-major bytes through a DMA and read plain
// row-major int32 results back.
//
//   AXI-Lite slave  (s_axi_*)  control and status registers, see the map below
//   AXI-Stream in   (s_axis_*) N weight rows, then M activation rows
//   AXI-Stream out  (m_axis_*) M result rows, each N int32 values
//
// One "job" (one START) computes  Y = A . W  for one N x N weight tile W and
// M activation rows A (M x N int8). Y is M x N int32.
//
// INPUT STREAM (one beat = one row of N int8 values, N*DATA_W bits)
// -----------------------------------------------------------------
//   beats 0 .. N-1      weight rows in REVERSE order: W[N-1], W[N-2], ... W[0]
//                       (they shift down the array, so the first one fed ends
//                       up in the bottom row; the host sends np.flipud(W))
//   beats N .. N+M-1    activation rows A[0], A[1], ... A[M-1]
//   Element k of a row sits in bits [k*DATA_W +: DATA_W], which is exactly the
//   byte order of a row-major int8 NumPy array in little-endian memory.
//   TLAST is expected on the final beat only (one DMA transfer per job). A
//   TLAST anywhere else, or a missing one, sets STATUS.TLAST_ERR; it does not
//   change what the wrapper computes, because the wrapper counts beats.
//
// OUTPUT STREAM (one result row = N*ACC_W bits, sent as B beats of OUT_W bits)
// ----------------------------------------------------------------------------
//   B = N*ACC_W / OUT_W. Defaults: N=8, ACC_W=32, OUT_W=64, so B = 4.
//   Row m goes out as beats in order of increasing bit position, so the bytes
//   land in memory as a row-major int32 array: Y[0][0], Y[0][1], ...
//   TLAST is set on the very last beat of the job, which is what the AXI DMA
//   receive channel (S2MM) needs to finish its transfer.
//
// REGISTER MAP (32-bit registers, byte offsets)
// ---------------------------------------------
//   0x00 CTRL       W  bit 0 START: write 1 to start a job. Ignored while BUSY
//                      or while M = 0. Reads as 0.
//   0x04 STATUS     R  bit 0 DONE      (set at the end of a job, cleared by START)
//                      bit 1 BUSY
//                      bit 2 TLAST_ERR (input TLAST not on the final beat;
//                                       cleared by START)
//   0x08 M          RW number of activation rows for the next job (>= 1).
//                      Writes are ignored while BUSY.
//   0x0C CYC_TOTAL  R  clock cycles the last job was BUSY
//   0x10 CYC_ADV    R  cycles in which the array advanced (always M + 2N - 2)
//   0x14 CYC_IN_WAIT  R  cycles the wrapper was ready for an input beat that
//                        was not there (the DMA was late)
//   0x18 CYC_OUT_WAIT R  cycles an output beat was offered and not taken (the
//                        DMA was not ready)
//   0x1C INFO       R  {OUT_W/8, ACC_W, DATA_W, N}, one byte each (N in the
//                      low byte). Lets software check which design is loaded.
//                      (Unchanged by X1b, so the E3d/X1a drivers still load.)
//   0x20 KT         RW number of k-tile passes per job (X1b), bits [15:0].
//                      Resets to 1. Writes are ignored while BUSY. START is
//                      ignored if KT = 0, or if KT > 1 and M > M_MAX.
//   0x24 MMAX       R  M_MAX: the largest M allowed when KT > 1 (the depth of
//                      the on-chip accumulator). Software uses it to tell an
//                      X1b design from an E3b one (the E3b design has a 5-bit
//                      address, so there 0x24 reads STATUS: 0..7, never 1024).
//
//   Counters are cleared by START. Every busy cycle is accounted for:
//     CYC_TOTAL = KT*N + CYC_ADV + CYC_IN_WAIT + CYC_OUT_WAIT + (B-1)*M + KT
//   (KT*N weight beats, array steps, waits, the output beats that do not
//   coincide with an array step, and one closing cycle per pass). With KT = 1
//   this is the E3a identity N + ADV + waits + (B-1)*M + 1. The testbench
//   checks it on every job.
//
// K-TILE ACCUMULATION (X1b)
// -------------------------
// A layer with K inputs needs KT = K/N weight tiles per output column block.
// Before X1b the A9 ran one job per tile and added the KT int32 results
// itself. Now one job runs KT "passes" back to back, all in one input stream:
//
//   pass k (k = 0 .. KT-1):  N weight rows of tile k (reversed, as above),
//                            then the M activation rows for columns kN..kN+N-1
//
//   passes 0 .. KT-2   each finished result row r is added into row r of an
//                      on-chip buffer acc_mem (M_MAX rows of N int32). Pass 0
//                      adds zero (the buffer is never cleared, it is simply
//                      overwritten). No output beats: these passes run at one
//                      row per cycle, because the 64-bit output link is idle.
//   pass KT-1          row r goes out as acc_mem[r] + its own result, B beats
//                      per row as before. Nothing is written back.
//
// The adds are 32-bit two's-complement, the same arithmetic as the array's
// own accumulators, so the result equals the int32 sum of the KT tile
// products, i.e. golden_model.matmul_int8 over the full K. Cycles, no waits:
//   CYC_ADV   = KT*(M + 2N - 2)
//   CYC_TOTAL = (KT-1)*(M + 3N - 1) + 3N - 1 + B*M
// Input TLAST is expected on the final beat of the final pass only.
//
// TIMING, PREDICTED (no waits on either stream)
// ---------------------------------------------
//   CYC_ADV   = M + 2N - 2
//   CYC_TOTAL = 3N - 1 + B*M
//   (for one pass, KT = 1; for KT > 1 see K-TILE ACCUMULATION)
//   With B = 1 (OUT_W = N*ACC_W) that is M + 3N - 1, the Phase 1 number for a
//   full tile operation. With B = 4 (64-bit output) the array finishes a row
//   every cycle but the output link needs 4 cycles to send it, so the job takes
//   3N - 1 + 4M cycles: the output link, not the array, sets the speed. That is
//   a property of int32 results on a 64-bit link, not of this wrapper.
//
// HOW THE SKEW IS DONE
// --------------------
// One "advance" (array en = 1) consumes one input row (or a row of zeros once
// all M rows are in) and moves every value in the array one step.
//   Input:  lane i of a_left is the input row delayed by i advances, through a
//           chain of i registers. Lane 0 is wired straight through.
//   Output: column j of y_bottom is delayed by N-1-j more advances, through
//           N-1-j registers, so all N columns of one row line up.
// After k advances, the aligned output holds row Y[k - (2N-1)], so the first
// row is ready after 2N-1 advances and the last after M + 2N - 2.
//
// The aligned output row is held in place while it is being sent, simply by
// not advancing the array: the array and every skew register only move when
// `adv` is high. No separate output buffer is needed.
//
// The skew registers have no reset. Whatever they hold at the start of a job
// only reaches "rows" before row 0, which are never sent. The testbench starts
// from randomised register contents to check that claim.
// =============================================================================
`default_nettype none

module systolic_axi #(
    parameter integer N      = 8,    // array is N x N
    parameter integer DATA_W = 8,    // int8 inputs
    parameter integer ACC_W  = 32,   // int32 results
    parameter integer OUT_W  = 64,   // output stream width; must divide N*ACC_W
    parameter integer M_MAX  = 1024  // rows of the k-accumulation buffer (X1b)
) (
    input  wire                   aclk,
    input  wire                   aresetn,     // synchronous, active low

    // ---- AXI-Lite slave: control and status ----
    input  wire [5:0]             s_axi_awaddr,
    input  wire                   s_axi_awvalid,
    output wire                   s_axi_awready,
    input  wire [31:0]            s_axi_wdata,
    input  wire [3:0]             s_axi_wstrb,
    input  wire                   s_axi_wvalid,
    output wire                   s_axi_wready,
    output wire [1:0]             s_axi_bresp,
    output wire                   s_axi_bvalid,
    input  wire                   s_axi_bready,
    /* verilator lint_off UNUSEDSIGNAL */      // bits [1:0]: byte offset
    input  wire [5:0]             s_axi_araddr,
    /* verilator lint_on UNUSEDSIGNAL */
    input  wire                   s_axi_arvalid,
    output wire                   s_axi_arready,
    output wire [31:0]            s_axi_rdata,
    output wire [1:0]             s_axi_rresp,
    output wire                   s_axi_rvalid,
    input  wire                   s_axi_rready,

    // ---- AXI-Stream in: weight rows, then activation rows ----
    input  wire [N*DATA_W-1:0]    s_axis_tdata,
    input  wire                   s_axis_tvalid,
    output wire                   s_axis_tready,
    input  wire                   s_axis_tlast,

    // ---- AXI-Stream out: result rows ----
    output wire [OUT_W-1:0]       m_axis_tdata,
    output wire [OUT_W/8-1:0]     m_axis_tkeep,
    output wire                   m_axis_tvalid,
    input  wire                   m_axis_tready,
    output wire                   m_axis_tlast
);

    localparam integer ROW_W  = N * ACC_W;            // one result row, in bits
    localparam integer B      = ROW_W / OUT_W;        // output beats per row
    localparam integer BEAT_W = (B > 1) ? $clog2(B) : 1;
    localparam integer ROW_AW = (M_MAX > 1) ? $clog2(M_MAX) : 1;  // acc_mem address

    localparam [1:0] S_IDLE = 2'd0,
                     S_LOAD = 2'd1,                   // taking weight rows
                     S_RUN  = 2'd2;                   // streaming activations

    // =========================================================================
    // AXI-Lite write channel. Address and data may arrive in either order or
    // together; each is held until the other has arrived, then the write is
    // applied in one cycle (wr_commit) and the response is raised.
    // =========================================================================
    reg        aw_held, w_held, bvalid_q;
    reg [5:0]  aw_addr_q;
    reg [31:0] w_data_q;
    reg [3:0]  w_strb_q;

    assign s_axi_awready = !aw_held && !bvalid_q;
    assign s_axi_wready  = !w_held  && !bvalid_q;
    assign s_axi_bvalid  = bvalid_q;
    assign s_axi_bresp   = 2'b00;                     // OKAY

    wire        aw_fire = s_axi_awvalid && s_axi_awready;
    wire        w_fire  = s_axi_wvalid  && s_axi_wready;
    /* verilator lint_off UNUSEDSIGNAL */     // bits [1:0]: byte offset
    wire [5:0]  wr_addr = aw_held ? aw_addr_q : s_axi_awaddr;
    /* verilator lint_on UNUSEDSIGNAL */
    wire [31:0] wr_data = w_held  ? w_data_q  : s_axi_wdata;
    wire [3:0]  wr_strb = w_held  ? w_strb_q  : s_axi_wstrb;
    wire        wr_commit = (aw_held || aw_fire) && (w_held || w_fire) && !bvalid_q;

    always @(posedge aclk) begin
        if (!aresetn) begin
            aw_held  <= 1'b0;
            w_held   <= 1'b0;
            bvalid_q <= 1'b0;
        end else begin
            if (wr_commit) begin
                aw_held  <= 1'b0;
                w_held   <= 1'b0;
                bvalid_q <= 1'b1;
            end else begin
                if (aw_fire) aw_held <= 1'b1;
                if (w_fire)  w_held  <= 1'b1;
                if (bvalid_q && s_axi_bready) bvalid_q <= 1'b0;
            end
        end
    end

    always @(posedge aclk) begin
        if (aw_fire) aw_addr_q <= s_axi_awaddr;
        if (w_fire) begin
            w_data_q <= s_axi_wdata;
            w_strb_q <= s_axi_wstrb;
        end
    end

    // =========================================================================
    // Control state
    // =========================================================================
    reg [1:0]  state;
    reg [31:0] m_rows;          // M register
    reg [31:0] cnt;             // LOAD: weight rows taken; RUN: advances so far
    reg        out_pending;     // an aligned result row is waiting to be sent
    reg [BEAT_W-1:0] beat;      // which beat of that row is on the bus
    reg        done_q, tlast_err_q;
    reg [31:0] cyc_total, cyc_adv, cyc_in_wait, cyc_out_wait;
    reg [31:0] adv_end_q;       // m_rows + 2N - 2, registered (see below)
    reg [15:0] kt_total;        // KT register: passes per job
    reg [15:0] passes_left;     // passes still to run after the current one
    reg        final_q;         // the current pass is the last one (KT-1)
    reg        first_q;         // the current pass is pass 0 (nothing to add)

    wire busy = (state != S_IDLE);

    wire start = wr_commit && (wr_addr[5:2] == 4'd0) && wr_strb[0] && wr_data[0];
    wire start_ok = start && !busy && (m_rows != 32'd0) && (kt_total != 16'd0) &&
                    ((kt_total == 16'd1) || (m_rows <= M_MAX));

    // Advances in one pass, M + 2N - 2. Registered: M cannot change while
    // BUSY, and an M write and the next START are at least two cycles apart
    // (each AXI-Lite write needs its own response), so adv_end_q is always
    // current when a job runs. This takes the 32-bit adder off the path to
    // the array enable, which was E3b's critical path (WNS +0.602 ns).
    always @(posedge aclk) adv_end_q <= m_rows + 2*N - 2;

    wire        need_in   = (cnt < m_rows);          // still taking A rows
    wire        more_adv  = (cnt < adv_end_q);

    // ---- output side ----
    // Only the final pass sends rows; earlier passes write them to acc_mem.
    wire wr_fire   = out_pending && !final_q;        // row -> acc_mem, 1 cycle
    wire out_fire  = out_pending && final_q && m_axis_tready;
    wire beat_last = ({{(32-BEAT_W){1'b0}}, beat} == B - 1);
    wire last_fire = out_fire && beat_last;
    wire row_done  = wr_fire || last_fire;           // pending row fully handled
    wire out_free  = !out_pending || row_done;       // row slot free this cycle

    // ---- one array step ----
    wire run_ok = (state == S_RUN) && more_adv && out_free;
    wire adv    = run_ok && (!need_in || s_axis_tvalid);

    assign s_axis_tready = (state == S_LOAD) || (run_ok && need_in);
    wire   in_fire       = s_axis_tvalid && s_axis_tready;
    wire   in_final      = (state == S_RUN) && final_q && (cnt == m_rows - 1);

    wire   pass_end = (state == S_RUN) && !more_adv && row_done;
    wire   job_end  = pass_end && final_q;

    always @(posedge aclk) begin
        if (!aresetn) begin
            state        <= S_IDLE;
            m_rows       <= 32'd0;
            cnt          <= 32'd0;
            out_pending  <= 1'b0;
            beat         <= {BEAT_W{1'b0}};
            done_q       <= 1'b0;
            tlast_err_q  <= 1'b0;
            cyc_total    <= 32'd0;
            cyc_adv      <= 32'd0;
            cyc_in_wait  <= 32'd0;
            cyc_out_wait <= 32'd0;
            kt_total     <= 16'd1;
            passes_left  <= 16'd0;
            final_q      <= 1'b1;
            first_q      <= 1'b1;
        end else begin
            // KT register: frozen while a job runs
            if (wr_commit && (wr_addr[5:2] == 4'd8) && !busy) begin
                if (wr_strb[0]) kt_total[ 7:0] <= wr_data[ 7:0];
                if (wr_strb[1]) kt_total[15:8] <= wr_data[15:8];
            end
            // M register: byte-enable aware, frozen while a job runs
            if (wr_commit && (wr_addr[5:2] == 4'd2) && !busy) begin
                if (wr_strb[0]) m_rows[ 7: 0] <= wr_data[ 7: 0];
                if (wr_strb[1]) m_rows[15: 8] <= wr_data[15: 8];
                if (wr_strb[2]) m_rows[23:16] <= wr_data[23:16];
                if (wr_strb[3]) m_rows[31:24] <= wr_data[31:24];
            end

            if (start_ok) begin
                state        <= S_LOAD;
                cnt          <= 32'd0;
                passes_left  <= kt_total - 16'd1;
                final_q      <= (kt_total == 16'd1);
                first_q      <= 1'b1;
                done_q       <= 1'b0;
                tlast_err_q  <= 1'b0;
                cyc_total    <= 32'd0;
                cyc_adv      <= 32'd0;
                cyc_in_wait  <= 32'd0;
                cyc_out_wait <= 32'd0;
            end else begin
                // ---- performance counters ----
                if (busy) cyc_total <= cyc_total + 1;
                if (adv)  cyc_adv   <= cyc_adv + 1;
                if (((state == S_LOAD) || (run_ok && need_in)) && !s_axis_tvalid)
                    cyc_in_wait <= cyc_in_wait + 1;
                if (m_axis_tvalid && !m_axis_tready)
                    cyc_out_wait <= cyc_out_wait + 1;

                // ---- input TLAST check (informational) ----
                if (in_fire && (s_axis_tlast != in_final))
                    tlast_err_q <= 1'b1;

                // ---- state machine ----
                case (state)
                    S_LOAD: if (in_fire) begin
                                if (cnt == N - 1) begin
                                    state <= S_RUN;
                                    cnt   <= 32'd0;
                                end else begin
                                    cnt   <= cnt + 1;
                                end
                            end
                    S_RUN:  begin
                                if (adv) cnt <= cnt + 1;
                                if (job_end) begin
                                    state  <= S_IDLE;
                                    done_q <= 1'b1;
                                end else if (pass_end) begin
                                    // next pass: load the next weight tile
                                    state       <= S_LOAD;
                                    cnt         <= 32'd0;
                                    passes_left <= passes_left - 16'd1;
                                    final_q     <= (passes_left == 16'd1);
                                    first_q     <= 1'b0;
                                end
                            end
                    default: ;
                endcase

                // ---- output row slot ----
                if (adv && (cnt >= 2*N - 2))
                    out_pending <= 1'b1;              // a new aligned row
                else if (row_done)
                    out_pending <= 1'b0;

                if (out_fire)
                    beat <= beat_last ? {BEAT_W{1'b0}} : beat + 1'b1;
            end
        end
    end

    // =========================================================================
    // AXI-Lite read channel
    // =========================================================================
    reg        rvalid_q;
    reg [31:0] rdata_q;
    assign s_axi_arready = !rvalid_q;
    assign s_axi_rvalid  = rvalid_q;
    assign s_axi_rdata   = rdata_q;
    assign s_axi_rresp   = 2'b00;

    localparam integer INFO = ((OUT_W / 8) << 24) | (ACC_W << 16) |
                              (DATA_W << 8) | N;

    reg [31:0] rd_mux;
    always @(*) begin
        case (s_axi_araddr[5:2])
            4'd0: rd_mux = 32'd0;
            4'd1: rd_mux = {29'd0, tlast_err_q, busy, done_q};
            4'd2: rd_mux = m_rows;
            4'd3: rd_mux = cyc_total;
            4'd4: rd_mux = cyc_adv;
            4'd5: rd_mux = cyc_in_wait;
            4'd6: rd_mux = cyc_out_wait;
            4'd7: rd_mux = INFO[31:0];
            4'd8: rd_mux = {16'd0, kt_total};
            4'd9: rd_mux = M_MAX;
            default: rd_mux = 32'd0;
        endcase
    end

    always @(posedge aclk) begin
        if (!aresetn) begin
            rvalid_q <= 1'b0;
        end else if (s_axi_arvalid && s_axi_arready) begin
            rvalid_q <= 1'b1;
        end else if (rvalid_q && s_axi_rready) begin
            rvalid_q <= 1'b0;
        end
    end

    always @(posedge aclk) begin
        if (s_axi_arvalid && s_axi_arready) rdata_q <= rd_mux;
    end

    // =========================================================================
    // Datapath: input skew -> array -> output de-skew
    // =========================================================================
    wire [N*DATA_W-1:0] row_in = need_in ? s_axis_tdata : {N*DATA_W{1'b0}};
    wire [N*DATA_W-1:0] a_left;
    wire [N*ACC_W-1:0]  y_bottom;
    wire [ROW_W-1:0]    y_row;              // one aligned result row

    genvar i, j;
    generate
        // lane i is delayed by i advances
        for (i = 0; i < N; i = i + 1) begin : g_skew
            if (i == 0) begin : g_direct
                assign a_left[0 +: DATA_W] = row_in[0 +: DATA_W];
            end else begin : g_delay
                reg [DATA_W-1:0] d [0:i-1];
                integer k;
                always @(posedge aclk) begin
                    if (adv) begin
                        d[0] <= row_in[i*DATA_W +: DATA_W];
                        for (k = 1; k < i; k = k + 1)
                            d[k] <= d[k-1];
                    end
                end
                assign a_left[i*DATA_W +: DATA_W] = d[i-1];
            end
        end

        // column j is delayed by N-1-j more advances
        for (j = 0; j < N; j = j + 1) begin : g_deskew
            if (j == N - 1) begin : g_direct
                assign y_row[j*ACC_W +: ACC_W] = y_bottom[j*ACC_W +: ACC_W];
            end else begin : g_delay
                reg [ACC_W-1:0] q [0:N-2-j];
                integer k;
                always @(posedge aclk) begin
                    if (adv) begin
                        q[0] <= y_bottom[j*ACC_W +: ACC_W];
                        for (k = 1; k < N - 1 - j; k = k + 1)
                            q[k] <= q[k-1];
                    end
                end
                assign y_row[j*ACC_W +: ACC_W] = q[N-2-j];
            end
        end
    endgenerate

    systolic_array #(
        .N      (N),
        .DATA_W (DATA_W),
        .ACC_W  (ACC_W)
    ) u_array (
        .clk      (aclk),
        .rst_n    (aresetn),
        .clr      (1'b0),
        .w_en     ((state == S_LOAD) && s_axis_tvalid),
        .w_top    (s_axis_tdata),
        .en       (adv),
        .a_left   (a_left),
        .y_bottom (y_bottom)
    );

    // =========================================================================
    // K-tile accumulation buffer (X1b): one row of N int32 per activation row.
    // A row is read on the same clock edge that makes it pending (the edge
    // that also moves it into y_row), so while row r is pending, acc_q holds
    // acc_mem[r]. Each row is read once and written once per pass, in order,
    // so a read and a write in the same cycle are always to different rows.
    // Vivado infers a simple dual-port block RAM, M_MAX x N*ACC_W bits.
    // =========================================================================
    reg  [ROW_W-1:0]  acc_mem [0:M_MAX-1];
    reg  [ROW_W-1:0]  acc_q;                 // acc_mem[r] for the pending row r
    reg  [ROW_AW-1:0] rd_row, wr_row;
    wire              new_row = adv && (cnt >= 2*N - 2);
    wire [ROW_W-1:0]  sum_row;              // y_row + acc_q, lane by lane

    always @(posedge aclk) begin
        if (start_ok || pass_end)
            rd_row <= {ROW_AW{1'b0}};
        else if (new_row)
            rd_row <= rd_row + 1'b1;
        if (new_row) begin
            acc_q  <= acc_mem[rd_row];
            wr_row <= rd_row;
        end
        if (wr_fire)
            acc_mem[wr_row] <= sum_row;
    end

    generate
        for (j = 0; j < N; j = j + 1) begin : g_sum
            assign sum_row[j*ACC_W +: ACC_W] = y_row[j*ACC_W +: ACC_W] +
                (first_q ? {ACC_W{1'b0}} : acc_q[j*ACC_W +: ACC_W]);
        end
    endgenerate

    assign m_axis_tvalid = out_pending && final_q;
    assign m_axis_tdata  = sum_row[beat*OUT_W +: OUT_W];
    assign m_axis_tkeep  = {(OUT_W/8){1'b1}};
    assign m_axis_tlast  = out_pending && final_q && beat_last && !more_adv;

`ifndef SYNTHESIS
    initial begin
        if (ROW_W % OUT_W != 0 || OUT_W % 8 != 0)
            $fatal(1, "systolic_axi: OUT_W=%0d must be a multiple of 8 and divide N*ACC_W=%0d",
                   OUT_W, ROW_W);
        if (M_MAX < 2 || (M_MAX & (M_MAX - 1)) != 0)
            $fatal(1, "systolic_axi: M_MAX=%0d must be a power of two >= 2", M_MAX);
    end
`endif

endmodule

`default_nettype wire
