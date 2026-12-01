`timescale 1ns / 1ps

// npu_accum.v - running sums of partial results, one row per batch vector
//
// How it works (a layer with K inputs is done in K/4 blocks; each block gives one partial sum
// per vector and lane):
//   acc_clear = 1 (first block):  row[idx] = in_data            start a new sum
//   otherwise:                    row[idx] = row[idx] + in_data add this block
//   acc_last  = 1 (last block):   also send the finished sum to out_data
// Two clocks, so the memory can be a block RAM (it needs a registered read):
//   edge 1: register the input and read row[idx]
//   edge 2: add, write the row back, output it if acc_last
// If the same row was written on the edge before, the memory read is one write too old, so the
// sum just written is used instead ("forwarding"). This keeps batch size 1 correct.

module npu_accum #(
    parameter N     = 4,                 // lanes
    parameter MAX_B = 64,                // rows (largest batch)
    parameter AW    = 6                  // row address bits
)(
    input  wire              clk,
    input  wire              rst_n,
    input  wire              in_valid,
    input  wire [AW-1:0]     in_idx,     // batch index = row
    input  wire [N*32-1:0]   in_data,    // N partial sums
    input  wire              acc_clear,
    input  wire              acc_last,
    output reg               out_valid,
    output reg  [AW-1:0]     out_idx,
    output reg  [N*32-1:0]   out_data    // N finished sums
);

    reg [N*32-1:0] mem [0:MAX_B-1];

    // stage 1: the input, one clock later, and the row read from memory
    reg            s1_valid, s1_clear, s1_last;
    reg [AW-1:0]   s1_idx;
    reg [N*32-1:0] s1_data;
    reg [N*32-1:0] mem_rd;

    // the write of the previous clock (for forwarding)
    reg            wr_valid;
    reg [AW-1:0]   wr_idx;
    reg [N*32-1:0] wr_data;

    // stage 2: choose what to add to, then add (per lane, 32-bit wrap-around like INT32)
    wire           fwd  = wr_valid && (wr_idx == s1_idx);
    wire [N*32-1:0] base = s1_clear ? {N*32{1'b0}} : (fwd ? wr_data : mem_rd);
    wire [N*32-1:0] sum;

    genvar i;
    generate
        for (i = 0; i < N; i = i + 1) begin : lane
            assign sum[i*32 +: 32] = base[i*32 +: 32] + s1_data[i*32 +: 32];
        end
    endgenerate

    // memory (no reset, so it maps to block RAM)
    always @(posedge clk) begin
        mem_rd <= mem[in_idx];
        if (s1_valid) mem[s1_idx] <= sum;
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            s1_valid  <= 1'b0;  s1_clear <= 1'b0;  s1_last <= 1'b0;
            s1_idx    <= {AW{1'b0}};
            s1_data   <= {N*32{1'b0}};
            wr_valid  <= 1'b0;
            wr_idx    <= {AW{1'b0}};
            wr_data   <= {N*32{1'b0}};
            out_valid <= 1'b0;
            out_idx   <= {AW{1'b0}};
            out_data  <= {N*32{1'b0}};
        end else begin
            s1_valid  <= in_valid;  s1_clear <= acc_clear;  s1_last <= acc_last;
            s1_idx    <= in_idx;
            s1_data   <= in_data;

            wr_valid  <= s1_valid;
            wr_idx    <= s1_idx;
            wr_data   <= sum;

            out_valid <= s1_valid && s1_last;
            out_idx   <= s1_idx;
            out_data  <= sum;
        end
    end

endmodule
