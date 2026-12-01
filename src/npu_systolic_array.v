`timescale 1ns / 1ps

// npu_systolic_array.v - N x N grid of PEs (weight-stationary)
//
// How it works:
//   - activations enter on the left (one per row) and move right one PE per clock
//   - partial sums start at 0 on top and move down one PE per clock, each PE adding a*w
//   - weights enter on top (one per column) and shift down while load_w = 1
//   - the sum leaving the bottom of column c is sum over rows k of a[k] * W[k][c]
// Timing: row k of vector v enters at edge v + k (the input skew does this), and the
// result of column c for vector v leaves the bottom after edge v + c + 3.

module npu_systolic_array #(
    parameter N = 4
)(
    input  wire              clk,
    input  wire              rst_n,
    input  wire              load_w,
    input  wire [N*8-1:0]    w_in,       // one weight per column, enters at the top
    input  wire [N*8-1:0]    a_in,       // one activation per row, enters at the left
    output wire [N*32-1:0]   psum_out    // one sum per column, leaves at the bottom
);

    // wires between the PEs:
    //   a_right[r][c]   activation going into PE (r, c) from the left
    //   psum_down[r][c] partial sum going into PE (r, c) from above   ([N][c] = bottom = result)
    //   w_down[r][c]    weight going into PE (r, c) from above
    wire signed [7:0]  a_right   [0:N-1][0:N];
    wire signed [31:0] psum_down [0:N][0:N-1];
    wire signed [7:0]  w_down    [0:N][0:N-1];

    genvar r, c;
    generate
        // edges of the grid
        for (r = 0; r < N; r = r + 1) begin : edge_left
            assign a_right[r][0] = a_in[r*8 +: 8];
        end
        for (c = 0; c < N; c = c + 1) begin : edge_top_bottom
            assign w_down[0][c]         = w_in[c*8 +: 8];
            assign psum_down[0][c]      = 32'sd0;
            assign psum_out[c*32 +: 32] = psum_down[N][c];
        end

        // the PEs; each one's outputs are its neighbours' inputs
        for (r = 0; r < N; r = r + 1) begin : row
            for (c = 0; c < N; c = c + 1) begin : col
                npu_pe pe (
                    .clk(clk), .rst_n(rst_n), .load_w(load_w),
                    .w_in   (w_down[r][c]),    .w_out   (w_down[r+1][c]),
                    .a_in   (a_right[r][c]),   .a_out   (a_right[r][c+1]),
                    .psum_in(psum_down[r][c]), .psum_out(psum_down[r+1][c])
                );
            end
        end
    endgenerate

endmodule
