`timescale 1ns / 1ps

// npu_skew.v - one delay line per lane, to make (or undo) the systolic staircase
//
// How it works: lane i is delayed by D clocks, using a shift register of length D.
//   REVERSE = 0 (input skew):     D = i       -> row 0 now, row 1 one clock later, ...
//   REVERSE = 1 (output de-skew): D = N-1-i   -> column 0 waits longest, column N-1 not at all
// The array outputs column c one clock after column c-1, so the de-skew lines all columns
// of one vector up again. A lane with D = 0 is just a wire.

module npu_skew #(
    parameter N       = 4,      // lanes
    parameter W       = 8,      // bits per lane
    parameter REVERSE = 0
)(
    input  wire           clk,
    input  wire           rst_n,
    input  wire [N*W-1:0] in,
    output wire [N*W-1:0] out
);

    genvar i;
    generate
        for (i = 0; i < N; i = i + 1) begin : lane
            localparam integer D = REVERSE ? (N - 1 - i) : i;

            if (D == 0) begin : no_delay
                assign out[i*W +: W] = in[i*W +: W];
            end else begin : delay
                reg [W-1:0] stage [1:D];      // stage[k] = input from k clocks ago
                integer k;
                always @(posedge clk) begin
                    if (!rst_n) begin
                        for (k = 1; k <= D; k = k + 1) stage[k] <= {W{1'b0}};
                    end else begin
                        stage[1] <= in[i*W +: W];
                        for (k = 2; k <= D; k = k + 1) stage[k] <= stage[k-1];
                    end
                end
                assign out[i*W +: W] = stage[D];
            end
        end
    endgenerate

endmodule
