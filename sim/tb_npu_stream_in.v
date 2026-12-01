`timescale 1ns / 1ps

// tb_npu_stream_in.v - testbench for npu_stream_in (AXI4-Stream input, skid buffer)
// A DMA model sends beats with random TVALID (and holds a beat until TREADY); the inside of the
// NPU takes them with random out_ready. Every beat must come out once, unchanged, in order.
// Test 1: 4 beats at full speed (lanes printed).      Catches: bytes in the wrong lanes, TLAST lost.
// Test 2: inside not ready -> only 2 beats accepted.  Catches: TREADY not dropping (beats lost).
// Test 3: 500 random beats, random valid / ready.     Catches: lost / repeated / reordered beats.
// Every clock: while out_valid = 1 and out_ready = 0, out_data / out_last must not change (AXI rule).

module tb_npu_stream_in;

    reg         clk = 0, rst_n = 0;
    reg  [31:0] s_axis_tdata = 0;
    reg         s_axis_tvalid = 0, s_axis_tlast = 0, out_ready = 0;
    wire        s_axis_tready, out_valid, out_last;
    wire [31:0] out_data;

    npu_stream_in dut (.clk(clk), .rst_n(rst_n),
        .s_axis_tdata(s_axis_tdata), .s_axis_tvalid(s_axis_tvalid),
        .s_axis_tready(s_axis_tready), .s_axis_tlast(s_axis_tlast),
        .out_valid(out_valid), .out_ready(out_ready), .out_data(out_data), .out_last(out_last));

    always #5 clk = ~clk;

    integer errors = 0, checks = 0, f, show = 1, seed = 1234;
    integer to_send = 0, p_valid = 100, p_ready = 100, sent = 0;
    reg [32:0] q [0:1023];               // {last, data} of every beat that went in
    integer    q_head = 0, q_tail = 0;
    reg        stalled, held = 0;
    reg [32:0] held_beat;

    // ---- DMA model: new beat only when the last one was taken ----
    always @(posedge clk) begin
        stalled = s_axis_tvalid && !s_axis_tready;
        #1;
        if (!stalled) begin
            s_axis_tvalid = (to_send > 0) && ({$random(seed)} % 100 < p_valid);
            if (s_axis_tvalid) begin
                s_axis_tdata = show ? {8'd4*sent[7:0]+8'd3, 8'd4*sent[7:0]+8'd2, 8'd4*sent[7:0]+8'd1, 8'd4*sent[7:0]}
                                    : $random(seed);
                s_axis_tlast = (to_send == 1);
                to_send = to_send - 1; sent = sent + 1;
            end
        end
        out_ready = {$random(seed)} % 100 < p_ready;
    end

    // ---- checker ----
    always @(posedge clk) begin
        if (held) begin                                      // AXI rule: hold while not taken
            checks = checks + 1;
            if (!out_valid || {out_last, out_data} !== held_beat) begin
                $display("FAIL  output changed while out_ready = 0"); errors = errors + 1;
            end
        end
        held = out_valid && !out_ready;
        held_beat = {out_last, out_data};

        if (out_valid && out_ready) begin                    // a beat leaves
            checks = checks + 1;
            if (q_head >= q_tail || {out_last, out_data} !== q[q_head]) begin
                $display("FAIL  beat %0d: got %h last %0d", q_head, out_data, out_last); errors = errors + 1;
            end else if (show)
                $display("PASS  beat %0d: lanes %0d %0d %0d %0d last %0d", q_head,
                         out_data[7:0], out_data[15:8], out_data[23:16], out_data[31:24], out_last);
            q_head = q_head + 1;
        end
        if (s_axis_tvalid && s_axis_tready) begin            // a beat enters
            q[q_tail] = {s_axis_tlast, s_axis_tdata}; q_tail = q_tail + 1;
        end
    end

    task check(input ok, input [8*48-1:0] name);
        begin
            checks = checks + 1;
            if (ok) $display("PASS  %0s", name);
            else begin $display("FAIL  %0s", name); errors = errors + 1; end
        end
    endtask

    task wait_empty;
        begin
            @(posedge clk); #2;
            while (to_send > 0 || s_axis_tvalid || q_head != q_tail) begin @(posedge clk); #2; end
        end
    endtask

    initial begin
        repeat (2) @(posedge clk); #1 rst_n = 1;

        $display("--- Test 1: 4 beats at full speed (expected lanes 0 1 2 3, 4 5 6 7, ...) ---");
        to_send = 4;
        wait_empty;
        show = 0;

        $display("--- Test 2: inside not ready for 10 clocks ---");
        p_ready = 0; to_send = 6;
        repeat (10) @(posedge clk); #2;
        check(q_tail - q_head == 2 && !s_axis_tready, "only 2 beats accepted, then tready = 0");
        p_ready = 100;
        wait_empty;
        check(s_axis_tready, "all 6 beats came out, tready = 1 again");

        $display("--- Test 3: 500 random beats, random valid / ready ---");
        p_valid = 60; p_ready = 50; to_send = 500;
        wait_empty;
        $display("      %0d beats in, %0d out", q_tail, q_head);

        if (errors == 0) $display("ALL TESTS PASSED (%0d checks)", checks);
        else             $display("%0d TEST(S) FAILED", errors);
        f = $fopen("results_tb_npu_stream_in.txt", "w");
        if (errors == 0) $fdisplay(f, "PASS (%0d checks)", checks);
        else             $fdisplay(f, "FAIL (%0d of %0d checks)", errors, checks);
        $fclose(f);
        $finish;
    end

    initial begin #200000; $display("TIMEOUT - beats lost"); f = $fopen("results_tb_npu_stream_in.txt", "w");
                  $fdisplay(f, "FAIL (timeout)"); $fclose(f); $finish; end

endmodule
