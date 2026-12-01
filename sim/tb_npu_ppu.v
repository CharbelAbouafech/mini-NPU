`timescale 1ns / 1ps

// tb_npu_ppu.v - testbench for npu_ppu (INT32 sum -> INT8 result)
// Rule (same as the numpy golden model):
//   y = clamp( relu?( ((acc + bias) * M + 2^(S-1)) >>> S ), -128, 127 )
// Test 1: hand-picked, expected values in the names. Each catches one bug:
//   clamp missing / wrong; bias not added; bias added after scaling; rounding missing (truncates)
//   or rounding toward zero (-2.5 must give -2); ReLU missing; index not carried with the data;
//   rounding constant 2^(S-1) overflowing for a large shift S (S = 52..63 must still give 0);
//   acc + bias wrapping around in 32 bits (0x7FFFFFFF + 1 must be +2^31, not -2^31).
// Test 2: 2000 random vectors vs. a reference model (random M, S = 0..63, ReLU, sums, biases).

module tb_npu_ppu;

    reg          clk = 0, rst_n = 0, in_valid = 0, relu_en = 0;
    reg  [5:0]   in_idx = 0, qshift = 0;
    reg  [127:0] in_data = 0, bias = 0;
    reg  [15:0]  qscale = 1;
    wire         out_valid;
    wire [5:0]   out_idx;
    wire [31:0]  out_data;

    npu_ppu #(.N(4), .AW(6)) dut (
        .clk(clk), .rst_n(rst_n), .in_valid(in_valid), .in_idx(in_idx), .in_data(in_data),
        .bias(bias), .qscale(qscale), .qshift(qshift), .relu_en(relu_en),
        .out_valid(out_valid), .out_idx(out_idx), .out_data(out_data));

    always #5 clk = ~clk;

    integer errors = 0, checks = 0, f, show = 1;
    integer i, n, seed = 4242;
    reg [31:0]     q_data [0:4095];      // expected outputs, in order
    reg [5:0]      q_idx  [0:4095];
    reg [8*40-1:0] q_name [0:4095];
    integer        q_head = 0, q_tail = 0;

    // reference model for one lane
    function signed [7:0] ref_ppu(input signed [31:0] acc, input signed [31:0] b,
                                  input [15:0] m, input [5:0] s, input relu);
        reg signed [63:0] r;
        begin
            r = (acc + $signed({{32{b[31]}}, b})) * $signed({48'd0, m});
            if (s != 0) r = (r + (64'sd1 <<< (s - 1))) >>> s;
            if (relu && r < 0) r = 0;
            ref_ppu = (r > 127) ? 127 : (r < -128) ? -128 : r[7:0];
        end
    endfunction

    // send 4 sums + 4 biases; the expected result is given by hand (Test 1) or the model (Test 2)
    task send(input [8*40-1:0] name, input signed [31:0] a0, input signed [31:0] a1,
              input signed [31:0] a2, input signed [31:0] a3, input [127:0] b,
              input use_model, input [31:0] expected);
        begin
            in_data = {a3, a2, a1, a0}; bias = b; in_valid = 1;
            if (use_model)
                for (i = 0; i < 4; i = i + 1)
                    q_data[q_tail][i*8 +: 8] = ref_ppu(in_data[i*32 +: 32], bias[i*32 +: 32], qscale, qshift, relu_en);
            else
                q_data[q_tail] = expected;
            q_idx[q_tail] = in_idx; q_name[q_tail] = name; q_tail = q_tail + 1;
            @(posedge clk); #1;
            in_valid = 0; in_idx = in_idx + 1;
        end
    endtask

    function [31:0] y4(input signed [7:0] y0, input signed [7:0] y1, input signed [7:0] y2, input signed [7:0] y3);
        y4 = {y3, y2, y1, y0};
    endfunction

    // checker (also checks the index travels with the data)
    always @(posedge clk) begin
        #2;
        if (out_valid) begin
            checks = checks + 1;
            if (q_head >= q_tail || out_data !== q_data[q_head] || out_idx !== q_idx[q_head]) begin
                $display("FAIL  %0s: got %0d %0d %0d %0d (idx %0d)", q_name[q_head], $signed(out_data[7:0]),
                         $signed(out_data[15:8]), $signed(out_data[23:16]), $signed(out_data[31:24]), out_idx);
                errors = errors + 1;
            end else if (show)
                $display("PASS  %0s", q_name[q_head]);
            q_head = q_head + 1;
        end
    end

    initial begin
        repeat (2) @(posedge clk); #1 rst_n = 1;

        $display("--- Test 1: hand-picked ---");
        qscale = 1; qshift = 0; relu_en = 0;
        send("clamp: 5 -7 127 -128",           5, -7, 300, -300, 0, 0, y4(5, -7, 127, -128));
        send("bias (5,-5,3,0): 15 5 -7 0",     10, 10, -10, 0, {32'd0, 32'd3, -32'd5, 32'd5}, 0, y4(15, 5, -7, 0));
        qscale = 1; qshift = 1;                                      // (acc + bias) / 2
        send("bias before scale: (9+1)/2 = 5",  9, 0, 0, 0, {32'd0, 32'd0, 32'd0, 32'd1}, 0, y4(5, 0, 0, 0));
        qscale = 3; qshift = 2;                                      // x 3/4
        send("scale 3/4: 6 -6 75 1",           8, -8, 100, 1, 0, 0, y4(6, -6, 75, 1));
        qscale = 1; qshift = 1;                                      // / 2: 2.5 -2.5 3.5 -3.5
        send("round half up: 3 -2 4 -3",       5, -5, 7, -7, 0, 0, y4(3, -2, 4, -3));
        qscale = 1; qshift = 0; relu_en = 1;
        send("relu: 0 5 0 127",                -5, 5, -1000, 1000, 0, 0, y4(0, 5, 0, 127));
        qscale = 1; qshift = 1;                                      // -0.5 -> 0 (round first), -1.5 -> -1 -> 0
        send("relu after rounding: 0 0 2 1",   -1, -3, 3, 1, 0, 0, y4(0, 0, 2, 1));
        qscale = 23170; qshift = 24; relu_en = 0;                    // typical layer, x 0.00138, no ReLU
        send("typical layer: 64 -64 127 0",    46341, -46341, 92682, 0, 0, 0, y4(64, -64, 127, 0));
        qscale = 1; qshift = 26;                                     // / 2^26; a 32-bit wrap flips the signs
        send("no 32-bit wrap: 32 -32 64 -64",  32'h7FFFFFFF, 32'h80000000, 32'h7FFFFFFF, 32'h80000000,
             {32'h80000000, 32'h7FFFFFFF, -32'd1, 32'd1}, 0, y4(32, -32, 64, -64));
        qscale = 16'hFFFF; qshift = 52;                             // |sum x M| < 2^48, so S >= 50 always gives 0
        send("huge shift S = 52: 0 0 0 0",     32'h7FFFFFFF, 32'h80000000, 1000, -1000, 0, 0, y4(0, 0, 0, 0));
        qshift = 63;
        send("huge shift S = 63: 0 0 0 0",     32'h7FFFFFFF, 32'h80000000, 1000, -1000, 0, 0, y4(0, 0, 0, 0));
        repeat (6) @(posedge clk); #1;

        $display("--- Test 2: 2000 random vectors (random M, S, ReLU, sums, biases) ---");
        show = 0;
        for (n = 0; n < 2000; n = n + 1) begin
            qscale = $random(seed); qshift = {$random(seed)} % 64; relu_en = $random(seed);
            send("random", $random(seed) >>> 8, $random(seed) >>> 8, $random(seed), $random(seed) >>> 16,
                 {$random(seed) >>> 12, $random(seed) >>> 12, $random(seed) >>> 12, $random(seed) >>> 12}, 1, 0);
        end
        repeat (8) @(posedge clk);

        checks = checks + 1;
        if (q_head != q_tail) begin $display("FAIL  %0d outputs missing", q_tail - q_head); errors = errors + 1; end

        if (errors == 0) $display("ALL TESTS PASSED (%0d checks)", checks);
        else             $display("%0d TEST(S) FAILED", errors);
        f = $fopen("results_tb_npu_ppu.txt", "w");
        if (errors == 0) $fdisplay(f, "PASS (%0d checks)", checks);
        else             $fdisplay(f, "FAIL (%0d of %0d checks)", errors, checks);
        $fclose(f);
        $finish;
    end

    initial begin #1000000; $display("TIMEOUT"); f = $fopen("results_tb_npu_ppu.txt", "w");
                  $fdisplay(f, "FAIL (timeout)"); $fclose(f); $finish; end

endmodule
