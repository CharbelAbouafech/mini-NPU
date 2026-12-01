`timescale 1ns / 1ps

// tb_npu_systolic_array.v - testbench for the 4x4 systolic array
// The array computes y[n] = sum_k x[k] * W[k][n].
// Timing: x[k] of vector v enters row k at edge v + k; y[c] of vector v leaves column c after edge v + c + 3.
// Test 1: hand-picked W and 3 vectors, expected results written out by hand.
//         Catches: wrong weight order when loading, rows/columns swapped, sums not starting at 0.
// Test 2: 20 random W x 8 vectors (full INT8 range), checked against a reference model.
//         Catches: sign / overflow mistakes, weights not replaced when a new matrix is loaded.

module tb_npu_systolic_array;

    reg              clk = 0, rst_n = 0, load_w = 0;
    reg  [31:0]      w_in = 0, a_in = 0;
    wire [127:0]     psum_out;

    npu_systolic_array #(.N(4)) dut (.clk(clk), .rst_n(rst_n), .load_w(load_w),
                                     .w_in(w_in), .a_in(a_in), .psum_out(psum_out));

    always #5 clk = ~clk;

    integer errors = 0, checks = 0, f;
    integer r, c, k, v, e, set, seed = 520;
    reg signed [7:0] W [0:3][0:3];       // W[k][n]
    reg signed [7:0] X [0:7][0:3];       // X[v][k]
    integer          Y [0:7][0:3];       // expected y

    // load W: bottom row first (weights shift down)
    task load_weights;
        begin
            for (r = 3; r >= 0; r = r - 1) begin
                load_w = 1;
                for (c = 0; c < 4; c = c + 1) w_in[c*8 +: 8] = W[r][c];
                @(posedge clk); #1;
            end
            load_w = 0;
        end
    endtask

    // reference model
    task compute_y(input integer nvec);
        begin
            for (v = 0; v < nvec; v = v + 1)
                for (c = 0; c < 4; c = c + 1) begin
                    Y[v][c] = 0;
                    for (k = 0; k < 4; k = k + 1) Y[v][c] = Y[v][c] + X[v][k] * W[k][c];
                end
        end
    endtask

    // feed nvec vectors with the skew, check every output at its edge
    task run(input integer nvec, input integer show);
        begin
            for (e = 0; e <= nvec + 5; e = e + 1) begin
                for (k = 0; k < 4; k = k + 1) begin
                    v = e - k;
                    a_in[k*8 +: 8] = (v >= 0 && v < nvec) ? X[v][k] : 8'd0;
                end
                @(posedge clk); #1;
                for (c = 0; c < 4; c = c + 1) begin
                    v = e - c - 3;
                    if (v >= 0 && v < nvec) begin
                        checks = checks + 1;
                        if ($signed(psum_out[c*32 +: 32]) !== Y[v][c]) begin
                            $display("FAIL  set %0d vector %0d column %0d: got %0d, expected %0d",
                                     set, v, c, $signed(psum_out[c*32 +: 32]), Y[v][c]);
                            errors = errors + 1;
                        end else if (show) $display("PASS  vector %0d column %0d = %0d", v, c, Y[v][c]);
                    end
                end
            end
        end
    endtask

    initial begin
        repeat (2) @(posedge clk); #1 rst_n = 1;

        $display("--- Test 1: hand-picked ---");
        set = 0;
        W[0][0] =  1; W[0][1] =  2; W[0][2] =  3; W[0][3] = 4;
        W[1][0] = -1; W[1][1] =  0; W[1][2] =  1; W[1][3] = 2;
        W[2][0] =  2; W[2][1] = -3; W[2][2] =  1; W[2][3] = 0;
        W[3][0] =  0; W[3][1] =  1; W[3][2] = -2; W[3][3] = 5;
        X[0][0] =   1; X[0][1] =    2; X[0][2] =   3; X[0][3] =    4;
        X[1][0] =  -5; X[1][1] =   10; X[1][2] = -20; X[1][3] =    7;
        X[2][0] = 127; X[2][1] = -128; X[2][2] = 127; X[2][3] = -128;
        // worked out by hand
        Y[0][0] =   5; Y[0][1] =   -3; Y[0][2] =   0; Y[0][3] =   28;
        Y[1][0] = -55; Y[1][1] =   57; Y[1][2] = -39; Y[1][3] =   35;
        Y[2][0] = 509; Y[2][1] = -255; Y[2][2] = 636; Y[2][3] = -388;
        load_weights;
        run(3, 1);

        $display("--- Test 2: 20 random matrices x 8 vectors ---");
        for (set = 1; set <= 20; set = set + 1) begin
            for (k = 0; k < 4; k = k + 1) for (c = 0; c < 4; c = c + 1) W[k][c] = $random(seed);
            for (v = 0; v < 8; v = v + 1) for (k = 0; k < 4; k = k + 1) X[v][k] = $random(seed);
            compute_y(8);
            load_weights;
            run(8, 0);
        end

        if (errors == 0) $display("ALL TESTS PASSED (%0d checks)", checks);
        else             $display("%0d TEST(S) FAILED", errors);
        f = $fopen("results_tb_npu_systolic_array.txt", "w");
        if (errors == 0) $fdisplay(f, "PASS (%0d checks)", checks);
        else             $fdisplay(f, "FAIL (%0d of %0d checks)", errors, checks);
        $fclose(f);
        $finish;
    end

    initial begin #1000000; $display("TIMEOUT"); f = $fopen("results_tb_npu_systolic_array.txt", "w");
                  $fdisplay(f, "FAIL (timeout)"); $fclose(f); $finish; end

endmodule
