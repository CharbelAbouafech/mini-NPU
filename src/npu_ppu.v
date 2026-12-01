`timescale 1ns / 1ps

// npu_ppu.v - post-processing unit: finished INT32 sums -> INT8 results
//
// How it works, per lane (exactly the rule of the numpy golden model):
//   stage 1: s = acc + bias                          (33 bits, cannot overflow)
//   stage 2: p = s * M                               (M = QUANT_SCALE, unsigned; uses DSP slices)
//   stage 3: p = p + 2^(S-1)   if S > 0              (S = QUANT_SHIFT; rounding: half up)
//   stage 4: r = p >>> S                             (arithmetic shift keeps the sign)
//   stage 5: ReLU (if relu_en, negative -> 0), then clamp to -128..127
// One small step per clock so it meets 100 MHz; latency 5. The index and the settings
// S and ReLU travel through the stages next to their data.
// S above 50 is used as 50: |s * M| < 2^48, so every S >= 50 rounds to exactly 0, the same as S = 50,
// and with S = 50 the rounding constant 2^(S-1) still fits in the 52-bit registers.

module npu_ppu #(
    parameter N  = 4,
    parameter AW = 6
)(
    input  wire              clk,
    input  wire              rst_n,
    input  wire              in_valid,
    input  wire [AW-1:0]     in_idx,
    input  wire [N*32-1:0]   in_data,    // N finished sums (INT32)
    input  wire [N*32-1:0]   bias,       // N biases (INT32)
    input  wire [15:0]       qscale,     // M
    input  wire [5:0]        qshift,     // S
    input  wire              relu_en,
    output reg               out_valid,
    output reg  [AW-1:0]     out_idx,
    output reg  [N*8-1:0]    out_data    // N results (INT8)
);

    // control, one entry per stage 1..4
    reg [4:1]    valid;
    reg [AW-1:0] idx   [1:4];
    reg [5:0]    shift [1:4];
    reg          relu  [1:4];
    reg [15:0]   m1;                     // M, registered with stage 1

    // data per lane (|p| < 2^48; p + 2^49 (S = 50) still fits in 52 signed bits)
    reg signed [32:0] s1_sum     [0:N-1];
    reg signed [51:0] s2_prod    [0:N-1];
    reg signed [51:0] s3_rounded [0:N-1];
    reg signed [51:0] s4_shifted [0:N-1];

    integer i;

    always @(posedge clk) begin
        if (!rst_n) begin
            valid     <= 4'b0;
            m1        <= 16'd0;
            out_valid <= 1'b0;
            out_idx   <= {AW{1'b0}};
            out_data  <= {N*8{1'b0}};
            for (i = 1; i <= 4; i = i + 1) begin
                idx[i] <= {AW{1'b0}};  shift[i] <= 6'd0;  relu[i] <= 1'b0;
            end
            for (i = 0; i < N; i = i + 1) begin
                s1_sum[i] <= 33'sd0;  s2_prod[i] <= 52'sd0;  s3_rounded[i] <= 52'sd0;  s4_shifted[i] <= 52'sd0;
            end
        end else begin
            // control moves one stage per clock
            valid <= {valid[3:1], in_valid};
            idx[1]   <= in_idx;   idx[2]   <= idx[1];   idx[3]   <= idx[2];   idx[4]   <= idx[3];
            shift[1] <= (qshift > 6'd50) ? 6'd50 : qshift;
            shift[2] <= shift[1]; shift[3] <= shift[2]; shift[4] <= shift[3];
            relu[1]  <= relu_en;  relu[2]  <= relu[1];  relu[3]  <= relu[2];  relu[4]  <= relu[3];
            m1       <= qscale;

            for (i = 0; i < N; i = i + 1) begin
                // stage 1: add the bias
                s1_sum[i]  <= $signed(in_data[i*32 +: 32]) + $signed(bias[i*32 +: 32]);
                // stage 2: scale by M
                s2_prod[i] <= s1_sum[i] * $signed({1'b0, m1});
                // stage 3: add the rounding constant
                if (shift[2] == 6'd0) s3_rounded[i] <= s2_prod[i];
                else                  s3_rounded[i] <= s2_prod[i] + (52'sd1 <<< (shift[2] - 1));
                // stage 4: shift right
                s4_shifted[i] <= s3_rounded[i] >>> shift[3];
            end

            // stage 5: ReLU, then clamp to INT8
            out_valid <= valid[4];
            out_idx   <= idx[4];
            for (i = 0; i < N; i = i + 1) begin
                if (relu[4] && s4_shifted[i] < 0) out_data[i*8 +: 8] <= 8'sd0;
                else if (s4_shifted[i] > 127)     out_data[i*8 +: 8] <= 8'sd127;
                else if (s4_shifted[i] < -128)    out_data[i*8 +: 8] <= 8'h80;   // -128
                else                              out_data[i*8 +: 8] <= s4_shifted[i][7:0];
            end
        end
    end

endmodule
