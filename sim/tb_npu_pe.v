`timescale 1ns / 1ps

// tb_npu_pe.v - testbench for npu_pe (one multiply-add cell)
// Each step: set inputs -> one clock -> check. Every check says which bug it would catch.
// Expected values are worked out by hand.

module tb_npu_pe;

    reg                clk = 0, rst_n = 0, load_w = 0;
    reg  signed [7:0]  w_in = 0, a_in = 0;
    reg  signed [31:0] psum_in = 0;
    wire signed [7:0]  w_out, a_out;
    wire signed [31:0] psum_out;

    npu_pe dut (.clk(clk), .rst_n(rst_n), .load_w(load_w), .w_in(w_in), .w_out(w_out),
                .a_in(a_in), .a_out(a_out), .psum_in(psum_in), .psum_out(psum_out));

    always #5 clk = ~clk;

    integer errors = 0, checks = 0, f;

    task check(input [8*48-1:0] name, input signed [31:0] got, input signed [31:0] exp);
        begin
            checks = checks + 1;
            if (got === exp) $display("PASS  %0s = %0d", name, got);
            else begin $display("FAIL  %0s = %0d, expected %0d", name, got, exp); errors = errors + 1; end
        end
    endtask

    // one clock with these inputs
    task step(input ld, input signed [7:0] w, input signed [7:0] a, input signed [31:0] p);
        begin
            load_w = ld; w_in = w; a_in = a; psum_in = p;
            @(posedge clk); #1;
            load_w = 0;
        end
    endtask

    initial begin
        // reset must clear the weight, activation and sum
        repeat (2) @(posedge clk); #1;
        check("reset: w_out", w_out, 0);
        check("reset: a_out", a_out, 0);
        check("reset: psum_out", psum_out, 0);
        rst_n = 1;

        // weight is taken only while load_w = 1, and shows on w_out right after that clock
        step(1, 3, 0, 0);          check("load 3 -> w_out", w_out, 3);
        step(0, 99, 0, 0);         check("load_w = 0 keeps the weight (w_in = 99 ignored)", w_out, 3);

        // multiply uses the STORED weight (3), not w_in (here 50)
        step(0, 50, 5, 10);        check("10 + 5 x 3 (stored weight)", psum_out, 25);
        // activation passes to the right one clock later
                                   check("a_out = a_in of last clock", a_out, 5);

        // signed math
        step(0, 0, -2, 7);         check("7 + (-2) x 3", psum_out, 1);
        step(1, -128, 0, 0);
        step(0, 0, -128, 0);       check("(-128) x (-128)", psum_out, 16384);
        step(0, 0, 127, 1000000);  check("1000000 + 127 x (-128)", psum_out, 983744);

        // reset in the middle clears everything again (a_out was 127, psum_out 983744)
        rst_n = 0; @(posedge clk); #1;
        check("reset clears weight", w_out, 0);
        check("reset clears a_out", a_out, 0);
        check("reset clears psum_out", psum_out, 0);

        if (errors == 0) $display("ALL TESTS PASSED (%0d checks)", checks);
        else             $display("%0d TEST(S) FAILED", errors);
        f = $fopen("results_tb_npu_pe.txt", "w");
        if (errors == 0) $fdisplay(f, "PASS (%0d checks)", checks);
        else             $fdisplay(f, "FAIL (%0d of %0d checks)", errors, checks);
        $fclose(f);
        $finish;
    end

    initial begin #1000000; $display("TIMEOUT"); f = $fopen("results_tb_npu_pe.txt", "w");
                  $fdisplay(f, "FAIL (timeout)"); $fclose(f); $finish; end

endmodule
