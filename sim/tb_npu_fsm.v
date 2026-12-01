`timescale 1ns / 1ps

// tb_npu_fsm.v - testbench for npu_fsm (the job controller)
// A job's input stream = for each K-block: 4 weight beats, then B activation beats (TLAST on the last).
// The FSM must send the weights to w_load and the activations to a_valid (index 0..B-1,
// acc_clear only in the first block, acc_last only in the last block), in order, then pulse done,
// and wait >= 7 clocks between the last activation and the next weights (6 is the least that gives
// right results - the last activation must leave PE row 3 first; DRAIN = 6 keeps one clock spare).
// Test 1: B = 3, KB = 2 (printed).        Catches: wrong order, wrong index, clear / last on the wrong block.
// Test 2: B = 0, B = 65, B = 127, KB = 0.  Catches: bad settings not rejected (job would hang or overrun).
// Test 3: TLAST missing / too early.      Catches: TLAST not checked.
// Test 4: output FIFO has no room.        Catches: last block fed without room (results would be lost).
// Test 5: 50 random jobs, random source.  Catches: beats lost or taken twice, too-short drain.

module tb_npu_fsm;

    reg          clk = 0, rst_n = 0, start = 0, cfg_clear = 1, cfg_last = 1;
    reg  [6:0]   cfg_b = 1, out_count = 0;
    reg  [15:0]  cfg_kb = 1;
    reg          in_valid = 0, in_last = 0;
    reg  [31:0]  in_data = 0;
    wire         in_ready, w_load, a_valid, a_clear, a_last, busy, done_p, in_err_p, cfg_err_p;
    wire [31:0]  w_data, a_data;
    wire [5:0]   a_idx;
    wire [6:0]   job_b;

    npu_fsm dut (.clk(clk), .rst_n(rst_n),
        .start(start), .cfg_b(cfg_b), .cfg_kb(cfg_kb), .cfg_clear(cfg_clear), .cfg_last(cfg_last),
        .in_valid(in_valid), .in_ready(in_ready), .in_data(in_data), .in_last(in_last),
        .out_count(out_count), .w_load(w_load), .w_data(w_data),
        .a_valid(a_valid), .a_data(a_data), .a_idx(a_idx), .a_clear(a_clear), .a_last(a_last),
        .job_b(job_b), .busy(busy), .done_p(done_p), .in_err_p(in_err_p), .cfg_err_p(cfg_err_p));

    always #5 clk = ~clk;

    integer errors = 0, checks = 0, f, show = 1, seed = 31, p_valid = 100;
    integer n, cyc = 0, last_a = -100, n_done = 0, n_inerr = 0, n_cfgerr = 0;
    reg [32:0] src [0:8191];  integer s_head = 0, s_tail = 0;   // {tlast, data} to send
    reg [31:0] ew  [0:8191];  integer w_head = 0, w_tail = 0;   // expected weights
    reg [39:0] ea  [0:8191];  integer a_head = 0, a_tail = 0;   // expected {clear, last, idx, data}
    reg        stalled;

    // ---- source model (plays npu_stream_in) ----
    always @(posedge clk) begin
        stalled = in_valid && !in_ready;
        #1;
        if (!stalled) begin
            in_valid = (s_head < s_tail) && ({$random(seed)} % 100 < p_valid);
            if (in_valid) begin {in_last, in_data} = src[s_head]; s_head = s_head + 1; end
        end
    end

    // ---- checker ----
    always @(posedge clk) begin
        cyc = cyc + 1;
        if (w_load) begin
            checks = checks + 1;
            if (w_head >= w_tail || w_data !== ew[w_head]) begin
                $display("FAIL  weight %0d: got %h", w_head, w_data); errors = errors + 1;
            end else if (show) $display("PASS  w_load  %h", w_data);
            if (cyc - last_a < 7) begin
                $display("FAIL  new weights only %0d clocks after the last activation", cyc - last_a); errors = errors + 1;
            end
            w_head = w_head + 1;
        end
        if (a_valid) begin
            checks = checks + 1;
            if (a_head >= a_tail || {a_clear, a_last, a_idx, a_data} !== ea[a_head]) begin
                $display("FAIL  activation %0d: got %h idx %0d clear %0d last %0d", a_head, a_data, a_idx, a_clear, a_last);
                errors = errors + 1;
            end else if (show) $display("PASS  a_valid %h  idx %0d  clear %0d  last %0d", a_data, a_idx, a_clear, a_last);
            a_head = a_head + 1; last_a = cyc;
        end
        if (done_p)    n_done   = n_done + 1;
        if (in_err_p)  n_inerr  = n_inerr + 1;
        if (cfg_err_p) n_cfgerr = n_cfgerr + 1;
    end

    // queue a job's input stream and the expected FSM outputs; START it; wait for done
    // tl: 0 = TLAST right, 1 = TLAST missing, 2 = TLAST also on the first weight beat (too early)
    task run_job(input integer b, input integer kb, input integer tl);
        integer k, i, d0;
        reg [31:0] d;
        begin
            for (k = 0; k < kb; k = k + 1) begin
                for (i = 0; i < 4; i = i + 1) begin
                    d = show ? {8'hA0 + k[7:0], 8'h00 + i[7:0], 16'h0} : $random(seed);
                    src[s_tail] = {tl == 2 && k == 0 && i == 0, d}; s_tail = s_tail + 1;
                    ew[w_tail] = d;                                 w_tail = w_tail + 1;
                end
                for (i = 0; i < b; i = i + 1) begin
                    d = show ? {8'hB0 + k[7:0], 8'h00 + i[7:0], 16'h0} : $random(seed);
                    src[s_tail] = {tl != 1 && k == kb - 1 && i == b - 1, d}; s_tail = s_tail + 1;
                    ea[a_tail] = {cfg_clear && k == 0, cfg_last && k == kb - 1, i[5:0], d}; a_tail = a_tail + 1;
                end
            end
            d0 = n_done;
            cfg_b = b; cfg_kb = kb;
            start = 1; @(posedge clk); #1 start = 0;
            while (n_done == d0) begin @(posedge clk); #1; end
            checks = checks + 1;
            if (w_head != w_tail || a_head != a_tail || s_head != s_tail || busy) begin
                $display("FAIL  job B=%0d KB=%0d did not use exactly its beats", b, kb); errors = errors + 1;
            end
        end
    endtask

    task check(input ok, input [8*48-1:0] name);
        begin
            checks = checks + 1;
            if (ok) $display("PASS  %0s", name);
            else begin $display("FAIL  %0s", name); errors = errors + 1; end
        end
    endtask

    initial begin
        repeat (2) @(posedge clk); #1 rst_n = 1;

        $display("--- Test 1: B = 3, KB = 2 (weights A<k><i>, activations B<k><b>) ---");
        run_job(3, 2, 0);
        show = 0;

        $display("--- Test 2: bad settings ---");
        cfg_b = 0; start = 1; @(posedge clk); #1 start = 0;
        repeat (3) @(posedge clk); #1;
        check(n_cfgerr == 1 && n_done == 2 && !busy, "B = 0 -> CFG_ERR + done, job skipped");
        cfg_b = 65; start = 1; @(posedge clk); #1 start = 0;
        repeat (3) @(posedge clk); #1;
        check(n_cfgerr == 2 && n_done == 3 && !busy, "B = 65 (> 64) -> CFG_ERR + done, job skipped");
        cfg_b = 127; start = 1; @(posedge clk); #1 start = 0;
        repeat (3) @(posedge clk); #1;
        check(n_cfgerr == 3 && n_done == 4 && !busy, "B = 127 -> CFG_ERR + done, job skipped");
        cfg_b = 4; cfg_kb = 0; start = 1; @(posedge clk); #1 start = 0;
        repeat (3) @(posedge clk); #1;
        check(n_cfgerr == 4 && n_done == 5 && !busy, "KB = 0 -> CFG_ERR + done, job skipped");

        $display("--- Test 3: TLAST missing, then TLAST too early ---");
        run_job(5, 2, 1);
        check(n_inerr == 1, "TLAST missing -> IN_ERR, job still completes");
        run_job(5, 2, 2);
        check(n_inerr == 2, "TLAST too early -> IN_ERR, job still completes");

        $display("--- Test 4: output FIFO has room for 9, the job needs 10 ---");
        out_count = 64 - 9;
        fork
            run_job(10, 2, 0);
            begin
                repeat (200) @(posedge clk); #2;
                check(busy && a_head == a_tail - 10, "FSM waits before the last K-block");
                out_count = 64 - 10;
            end
        join
        check(!busy, "job finished once there was room");
        out_count = 0;

        $display("--- Test 5: 50 random jobs, random source speed ---");
        for (n = 0; n < 50; n = n + 1) begin
            p_valid = 40 + {$random(seed)} % 61;
            cfg_clear = $random(seed); cfg_last = $random(seed);
            run_job(1 + {$random(seed)} % 64, 1 + {$random(seed)} % 4, 0);
        end
        check(n_inerr == 2 && n_cfgerr == 4, "no extra error pulses");

        if (errors == 0) $display("ALL TESTS PASSED (%0d checks)", checks);
        else             $display("%0d TEST(S) FAILED", errors);
        f = $fopen("results_tb_npu_fsm.txt", "w");
        if (errors == 0) $fdisplay(f, "PASS (%0d checks)", checks);
        else             $fdisplay(f, "FAIL (%0d of %0d checks)", errors, checks);
        $fclose(f);
        $finish;
    end

    initial begin #5000000; $display("TIMEOUT"); f = $fopen("results_tb_npu_fsm.txt", "w");
                  $fdisplay(f, "FAIL (timeout)"); $fclose(f); $finish; end

endmodule
