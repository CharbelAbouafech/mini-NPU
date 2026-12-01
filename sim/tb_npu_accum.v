`timescale 1ns / 1ps

// tb_npu_accum.v - testbench for npu_accum (running sums over K-blocks)
// acc_clear = first block (start new sums), acc_last = last block (sums come out).
// Test 1: B = 2, K = 3 by hand.            Catches: wrong add, wrong row, output on the wrong block.
// Test 2: same row every clock.            Catches: missing forwarding (reads the old sum from memory).
// Test 3: clear on a row that holds a sum. Catches: acc_clear ignored (old sum added in).
// Test 4: 50 random jobs vs. the testbench's own sums; nothing missing or extra at the end.

module tb_npu_accum;

    reg          clk = 0, rst_n = 0;
    reg          in_valid = 0, acc_clear = 0, acc_last = 0;
    reg  [5:0]   in_idx = 0;
    reg  [127:0] in_data = 0;
    wire         out_valid;
    wire [5:0]   out_idx;
    wire [127:0] out_data;

    npu_accum #(.N(4), .MAX_B(64), .AW(6)) dut (
        .clk(clk), .rst_n(rst_n), .in_valid(in_valid), .in_idx(in_idx), .in_data(in_data),
        .acc_clear(acc_clear), .acc_last(acc_last),
        .out_valid(out_valid), .out_idx(out_idx), .out_data(out_data));

    always #5 clk = ~clk;

    integer errors = 0, checks = 0, f, show = 1;
    integer i, b, k, job, nb, nk, seed = 77;
    reg signed [31:0] acc [0:63][0:3];   // reference sums
    reg [127:0] q_data [0:1023];         // expected outputs, in order
    reg [5:0]   q_idx  [0:1023];
    integer     q_head = 0, q_tail = 0;

    // send one vector for row bi and update the reference
    task send(input integer bi, input [127:0] d, input clr, input lst);
        begin
            in_valid = 1; in_idx = bi; in_data = d; acc_clear = clr; acc_last = lst;
            for (i = 0; i < 4; i = i + 1) begin
                acc[bi][i] = (clr ? 0 : acc[bi][i]) + $signed(d[i*32 +: 32]);
                q_data[q_tail][i*32 +: 32] = acc[bi][i];
            end
            if (lst) begin q_idx[q_tail] = bi; q_tail = q_tail + 1; end
            @(posedge clk); #1;
            in_valid = 0; acc_clear = 0; acc_last = 0;
        end
    endtask

    // checker: each output must be the next expected one
    always @(posedge clk) begin
        #2;
        if (out_valid) begin
            checks = checks + 1;
            if (q_head >= q_tail || out_idx !== q_idx[q_head] || out_data !== q_data[q_head]) begin
                $display("FAIL  output %0d (row %0d): got %0d %0d %0d %0d", q_head, out_idx,
                         $signed(out_data[31:0]), $signed(out_data[63:32]), $signed(out_data[95:64]), $signed(out_data[127:96]));
                errors = errors + 1;
            end else if (show)
                $display("PASS  row %0d: %0d %0d %0d %0d", out_idx,
                         $signed(out_data[31:0]), $signed(out_data[63:32]), $signed(out_data[95:64]), $signed(out_data[127:96]));
            q_head = q_head + 1;
        end
    end

    initial begin
        repeat (2) @(posedge clk); #1 rst_n = 1;

        $display("--- Test 1: B = 2, K = 3  (expected row 0: 6 17 28 39, row 1: -99 1 0 1008) ---");
        send(0, {32'd4, 32'd3, 32'd2, 32'd1},         1, 0);
        send(1, {32'd7, -32'd1, 32'd0, 32'd100},      1, 0);
        send(0, {32'd40, 32'd30, 32'd20, 32'd10},     0, 0);
        send(1, {32'd1, 32'd1, 32'd1, 32'd1},         0, 0);
        send(0, {-32'd5, -32'd5, -32'd5, -32'd5},     0, 1);
        send(1, {32'd1000, 32'd0, 32'd0, -32'd200},   0, 1);
        repeat (4) @(posedge clk); #1;

        $display("--- Test 2: row 5 updated every clock, 1+2+3+4 (expected 10 10 10 10) ---");
        send(5, {4{32'd1}}, 1, 0);
        send(5, {4{32'd2}}, 0, 0);
        send(5, {4{32'd3}}, 0, 0);
        send(5, {4{32'd4}}, 0, 1);
        repeat (4) @(posedge clk); #1;

        $display("--- Test 3: row 0 still holds 6 17 28 39; clear + 7 + 1 (expected 8 8 8 8) ---");
        send(0, {4{32'd7}}, 1, 0);
        send(0, {4{32'd1}}, 0, 1);
        repeat (4) @(posedge clk); #1;

        $display("--- Test 4: 50 random jobs (K 1..4, B 1..8) ---");
        show = 0;
        for (job = 0; job < 50; job = job + 1) begin
            nk = 1 + {$random(seed)} % 4;
            nb = 1 + {$random(seed)} % 8;
            for (k = 0; k < nk; k = k + 1)
                for (b = 0; b < nb; b = b + 1) begin
                    for (i = 0; i < 4; i = i + 1) in_data[i*32 +: 32] = $random(seed) >>> 8;
                    send(b, in_data, k == 0, k == nk - 1);
                end
        end
        repeat (4) @(posedge clk);

        checks = checks + 1;
        if (q_head != q_tail) begin $display("FAIL  %0d outputs missing", q_tail - q_head); errors = errors + 1; end

        if (errors == 0) $display("ALL TESTS PASSED (%0d checks)", checks);
        else             $display("%0d TEST(S) FAILED", errors);
        f = $fopen("results_tb_npu_accum.txt", "w");
        if (errors == 0) $fdisplay(f, "PASS (%0d checks)", checks);
        else             $fdisplay(f, "FAIL (%0d of %0d checks)", errors, checks);
        $fclose(f);
        $finish;
    end

    initial begin #1000000; $display("TIMEOUT"); f = $fopen("results_tb_npu_accum.txt", "w");
                  $fdisplay(f, "FAIL (timeout)"); $fclose(f); $finish; end

endmodule
