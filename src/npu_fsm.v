`timescale 1ns / 1ps

// npu_fsm.v - the controller: runs one job after START
//
// A job = 4 outputs for B vectors over KB K-blocks (KB = K / 4 = register DIM_K). Input stream, per K-block:
//   4 weight beats (array row k = 3, 2, 1, 0 - bottom row first), then B activation beats.
//   TLAST is on the very last beat of the job. Total beats = KB x (4 + B).
//
// States:
//   IDLE  wait for START. B = 0, B > MAX_B or KB = 0 -> CFG_ERR + done, nothing is read.
//   LOAD  take 4 weight beats; each one shifts into the array (w_load for one clock).
//   ROOM  (before the last K-block of a job that outputs) wait until the output FIFO has room
//         for all B results: out_count + B <= DEPTH.
//   FEED  take B activation beats; each goes to the array with index b, acc_clear (first block,
//         if CTRL.ACC_CLEAR) and acc_last (last block, if CTRL.ACC_LAST).
//   DRAIN wait DRAIN clocks so the last activation has left every PE before new weights come.
//         (needed: >= 5; the full-system test fails with 4. DRAIN = 6 keeps one clock spare)
//   FLUSH after the last block, wait FLUSH clocks until the last result is in the output FIFO
//         (array + skews 7, accumulator 2, PPU 5, FIFO 1 = 15), then pulse done.
// A TLAST in the wrong place pulses in_err_p; the job still runs.

module npu_fsm #(
    parameter MAX_B = 64,
    parameter DEPTH = 64,                // output FIFO size
    parameter DRAIN = 6,
    parameter FLUSH = 16
)(
    input  wire          clk,
    input  wire          rst_n,
    // settings
    input  wire          start,
    input  wire [6:0]    cfg_b,
    input  wire [15:0]   cfg_kb,
    input  wire          cfg_clear,
    input  wire          cfg_last,
    // input stream (from npu_stream_in)
    input  wire          in_valid,
    output wire          in_ready,
    input  wire [31:0]   in_data,
    input  wire          in_last,
    // output FIFO fill level
    input  wire [6:0]    out_count,
    // to the array
    output reg           w_load,
    output reg  [31:0]   w_data,
    // to the input skew and the control delay line
    output reg           a_valid,
    output reg  [31:0]   a_data,
    output reg  [5:0]    a_idx,
    output reg           a_clear,
    output reg           a_last,
    // B of the running job (marks the job's last result for TLAST)
    output wire [6:0]    job_b,
    // status
    output wire          busy,
    output reg           done_p,
    output reg           in_err_p,
    output reg           cfg_err_p
);

    localparam IDLE = 3'd0, LOAD = 3'd1, ROOM = 3'd2, FEED = 3'd3, DRAIN_S = 3'd4, FLUSH_S = 3'd5;

    reg [2:0]  state;
    reg [6:0]  b;                        // settings latched at START
    reg [15:0] kb_total;
    reg        do_clear, do_last;
    reg [15:0] kb;                       // current K-block
    reg [6:0]  beat;                     // beat number inside LOAD (0..3) or FEED (0..B-1)
    reg [4:0]  wait_cnt;

    wire last_block    = (kb == kb_total - 16'd1);
    wire take          = in_valid && in_ready;
    wire tlast_wanted  = (state == FEED) && last_block && (beat == b - 7'd1);

    assign in_ready = (state == LOAD) || (state == FEED);
    assign busy     = (state != IDLE);
    assign job_b    = b;

    always @(posedge clk) begin
        if (!rst_n) begin
            state  <= IDLE;
            b      <= 7'd0;   kb_total <= 16'd0;  do_clear <= 1'b0;  do_last <= 1'b0;
            kb     <= 16'd0;  beat <= 7'd0;       wait_cnt <= 5'd0;
            w_load <= 1'b0;   w_data <= 32'd0;
            a_valid <= 1'b0;  a_data <= 32'd0;  a_idx <= 6'd0;  a_clear <= 1'b0;  a_last <= 1'b0;
            done_p <= 1'b0;   in_err_p <= 1'b0; cfg_err_p <= 1'b0;
        end else begin
            // one-clock outputs are 0 unless set below; zeros between vectors add nothing
            w_load  <= 1'b0;
            a_valid <= 1'b0;  a_data <= 32'd0;  a_clear <= 1'b0;  a_last <= 1'b0;
            done_p  <= 1'b0;  in_err_p <= 1'b0; cfg_err_p <= 1'b0;

            if (take && (in_last != tlast_wanted)) in_err_p <= 1'b1;

            case (state)
                IDLE: if (start) begin
                    if (cfg_b == 7'd0 || cfg_b > MAX_B || cfg_kb == 16'd0) begin
                        cfg_err_p <= 1'b1;
                        done_p    <= 1'b1;
                    end else begin
                        b <= cfg_b;  kb_total <= cfg_kb;  do_clear <= cfg_clear;  do_last <= cfg_last;
                        kb <= 16'd0;  beat <= 7'd0;
                        state <= LOAD;
                    end
                end

                LOAD: if (take) begin
                    w_load <= 1'b1;
                    w_data <= in_data;
                    if (beat == 7'd3) begin
                        beat  <= 7'd0;
                        state <= (last_block && do_last) ? ROOM : FEED;
                    end else begin
                        beat <= beat + 7'd1;
                    end
                end

                ROOM: if ({1'b0, out_count} + {1'b0, b} <= DEPTH) state <= FEED;

                FEED: if (take) begin
                    a_valid  <= 1'b1;
                    a_data   <= in_data;
                    a_idx    <= beat[5:0];
                    a_clear  <= do_clear && (kb == 16'd0);
                    a_last   <= do_last && last_block;
                    wait_cnt <= 5'd0;
                    if (beat == b - 7'd1) begin
                        beat <= 7'd0;
                        if (last_block) state <= FLUSH_S;
                        else begin kb <= kb + 16'd1; state <= DRAIN_S; end
                    end else begin
                        beat <= beat + 7'd1;
                    end
                end

                DRAIN_S: if (wait_cnt == DRAIN - 1) state <= LOAD;
                         else                       wait_cnt <= wait_cnt + 5'd1;

                FLUSH_S: if (wait_cnt == FLUSH - 1) begin
                             done_p <= 1'b1;
                             state  <= IDLE;
                         end else begin
                             wait_cnt <= wait_cnt + 5'd1;
                         end

                default: state <= IDLE;
            endcase
        end
    end

endmodule
