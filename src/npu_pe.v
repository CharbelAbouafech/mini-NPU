`timescale 1ns / 1ps

// npu_pe.v - one processing element (PE): a multiply-add cell of the systolic array
//
// How it works (every clock):
//   - while load_w = 1, take a new weight from above (w_in); otherwise keep the old one
//   - pass the weight down on w_out (a wire, so the weight chain moves one PE per clock)
//   - pass the activation to the right:   a_out    <= a_in
//   - add this PE's product to the sum:   psum_out <= psum_in + a_in * weight
// The multiply always uses the weight from BEFORE this clock edge.

module npu_pe (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               load_w,
    input  wire signed [7:0]  w_in,
    output wire signed [7:0]  w_out,
    input  wire signed [7:0]  a_in,
    output reg  signed [7:0]  a_out,
    input  wire signed [31:0] psum_in,
    output reg  signed [31:0] psum_out
);

    reg signed [7:0] weight;
    assign w_out = weight;

    always @(posedge clk) begin
        if (!rst_n) begin
            weight   <= 8'sd0;
            a_out    <= 8'sd0;
            psum_out <= 32'sd0;
        end else begin
            if (load_w) weight <= w_in;
            a_out    <= a_in;
            psum_out <= psum_in + a_in * weight;
        end
    end

endmodule
