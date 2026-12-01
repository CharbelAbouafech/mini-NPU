`timescale 1ns / 1ps

// tb_npu_skew.v - testbench for npu_skew (delay lines)
//   skew   (REVERSE = 0): lane i delayed by i clocks
//   deskew (REVERSE = 1): lane i delayed by 3 - i clocks
// Test 1: one value on one lane must appear after exactly the right number of clocks.
//         Catches: delay off by one, lanes swapped, REVERSE ignored.
// Test 2: 100 clocks of random values, every lane compared with the input D clocks earlier.
//         Catches: a stage dropped or repeated in the middle of a delay line.
// Test 3: reset clears the delay lines.

module tb_npu_skew;

    reg         clk = 0, rst_n = 0;
    reg  [31:0] in = 0;
    wire [31:0] out_skew, out_deskew;

    npu_skew #(.N(4), .W(8), .REVERSE(0)) dut_skew   (.clk(clk), .rst_n(rst_n), .in(in), .out(out_skew));
    npu_skew #(.N(4), .W(8), .REVERSE(1)) dut_deskew (.clk(clk), .rst_n(rst_n), .in(in), .out(out_deskew));

    always #5 clk = ~clk;

    integer errors = 0, checks = 0, f;
    integer e, i, t, seed = 2026;
    reg [31:0] hist [0:99];              // input before each clock

    // prints only failures (841 checks); each test prints a PASS line when it had none
    task check(input [8*16-1:0] name, input integer lane, input integer clk_no, input [7:0] got, input [7:0] exp);
        begin
            checks = checks + 1;
            if (got !== exp) begin
                $display("FAIL  %0s lane %0d clock %0d: got %h, expected %h", name, lane, clk_no, got, exp);
                errors = errors + 1;
            end
        end
    endtask

    initial begin
        repeat (2) @(posedge clk); #1 rst_n = 1;

        $display("--- Test 1: 0xAA on lane i, check when it comes out ---");
        for (i = 0; i < 4; i = i + 1) begin
            for (t = 0; t < 5; t = t + 1) begin         // t = clocks since the value went in
                in = 0;
                if (t == 0) in[i*8 +: 8] = 8'hAA;
                #1;
                check("skew",   i, t, out_skew[i*8 +: 8],   (t == i)     ? 8'hAA : 8'h00);
                check("deskew", i, t, out_deskew[i*8 +: 8], (t == 3 - i) ? 8'hAA : 8'h00);
                @(posedge clk); #1;
            end
            $display("      lane %0d: skew delay %0d, deskew delay %0d", i, i, 3 - i);
        end
        in = 0; repeat (4) @(posedge clk); #1;

        if (errors == 0) $display("PASS  every lane delayed by the right number of clocks");
        $display("--- Test 2: 100 clocks of random input ---");
        for (e = 0; e < 100; e = e + 1) begin
            hist[e] = $random(seed);
            in = hist[e];
            #1;
            for (i = 0; i < 4; i = i + 1) begin
                check("skew",   i, e, out_skew[i*8 +: 8],   (e - i >= 0)       ? hist[e - i][i*8 +: 8]       : 8'd0);
                check("deskew", i, e, out_deskew[i*8 +: 8], (e - (3 - i) >= 0) ? hist[e - (3 - i)][i*8 +: 8] : 8'd0);
            end
            @(posedge clk); #1;
        end

        if (errors == 0) $display("PASS  100 random clocks, all lanes match the input history");
        $display("--- Test 3: reset ---");
        rst_n = 0; @(posedge clk); #1;
        checks = checks + 1;                            // lanes with delay 0 are wires: skip them
        if (out_skew[31:8] !== 0 || out_deskew[23:0] !== 0) begin
            $display("FAIL  reset did not clear the delay lines"); errors = errors + 1;
        end else $display("PASS  reset clears the delay lines");

        if (errors == 0) $display("ALL TESTS PASSED (%0d checks)", checks);
        else             $display("%0d TEST(S) FAILED", errors);
        f = $fopen("results_tb_npu_skew.txt", "w");
        if (errors == 0) $fdisplay(f, "PASS (%0d checks)", checks);
        else             $fdisplay(f, "FAIL (%0d of %0d checks)", errors, checks);
        $fclose(f);
        $finish;
    end

    initial begin #1000000; $display("TIMEOUT"); f = $fopen("results_tb_npu_skew.txt", "w");
                  $fdisplay(f, "FAIL (timeout)"); $fclose(f); $finish; end

endmodule
