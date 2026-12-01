`timescale 1ns / 1ps

// tb_npu_stream_out.v - testbench for npu_stream_out (64-beat FIFO + AXI4-Stream output)
// The producer (PPU) pushes beats with in_last on each packet's last beat; a DMA model reads with
// random TREADY. Every beat must come out once, unchanged, in order, with its own TLAST.
// Test 1: packets of 4 (printed).                       Catches: TLAST lost or on the wrong beat.
// Test 2: fill to 64, push one more, then drain.        Catches: full / count wrong, a push into a full
//                                                       FIFO overwriting data, overflow flag not set.
// Test 3: 500 random beats, random packets and TREADY.  Catches: lost / reordered beats, pointer wrap.

module tb_npu_stream_out;

    reg         clk = 0, rst_n = 0, in_valid = 0, in_last = 0, m_axis_tready = 0;
    reg  [31:0] in_data = 0;
    wire        in_ready, overflow, m_axis_tvalid, m_axis_tlast;
    wire [6:0]  count;
    wire [31:0] m_axis_tdata;

    npu_stream_out #(.DEPTH(64), .AW(6)) dut (.clk(clk), .rst_n(rst_n),
        .in_valid(in_valid), .in_data(in_data), .in_last(in_last), .in_ready(in_ready),
        .count(count), .overflow(overflow),
        .m_axis_tdata(m_axis_tdata), .m_axis_tvalid(m_axis_tvalid),
        .m_axis_tready(m_axis_tready), .m_axis_tlast(m_axis_tlast));

    always #5 clk = ~clk;

    integer errors = 0, checks = 0, f, show = 1, seed = 2024, i, n, pkt;
    integer p_ready = 100;
    reg [32:0] q [0:1023];               // {last, data} of every beat pushed
    integer    q_head = 0, q_tail = 0;

    // ---- DMA model ----
    always @(posedge clk) begin #1; m_axis_tready = {$random(seed)} % 100 < p_ready; end

    // ---- checker: a beat leaves ----
    always @(posedge clk) begin
        if (m_axis_tvalid && m_axis_tready) begin
            checks = checks + 1;
            if (q_head >= q_tail || {m_axis_tlast, m_axis_tdata} !== q[q_head]) begin
                $display("FAIL  beat %0d: got %h last %0d", q_head, m_axis_tdata, m_axis_tlast); errors = errors + 1;
            end else if (show)
                $display("PASS  beat %0d: %h last %0d", q_head, m_axis_tdata, m_axis_tlast);
            q_head = q_head + 1;
        end
    end

    // push one beat (the PPU side); a beat pushed while full must be dropped
    task push(input [31:0] d, input last);
        begin
            in_valid = 1; in_data = d; in_last = last;
            if (in_ready) begin q[q_tail] = {last, d}; q_tail = q_tail + 1; end
            @(posedge clk); #1;
            in_valid = 0;
        end
    endtask

    task check(input ok, input [8*48-1:0] name);
        begin
            checks = checks + 1;
            if (ok) $display("PASS  %0s", name);
            else begin $display("FAIL  %0s", name); errors = errors + 1; end
        end
    endtask

    task wait_empty;
        begin while (q_head != q_tail) begin @(posedge clk); #1; end end
    endtask

    initial begin
        repeat (2) @(posedge clk); #1 rst_n = 1;

        $display("--- Test 1: 8 beats, packets of 4 (TLAST on beats 3 and 7) ---");
        for (i = 0; i < 8; i = i + 1) push(32'hA0 + i, i % 4 == 3);
        wait_empty;
        show = 0;

        $display("--- Test 2: DMA not ready -> fill to 64, push one more ---");
        p_ready = 0; @(posedge clk); #1;                     // TREADY is 0 from now on
        for (i = 0; i < 64; i = i + 1) push($random(seed), i == 63);
        check(count == 64 && !in_ready && !overflow, "full: count = 64, in_ready = 0, no overflow");
        push(32'hDEAD, 1);                                   // FIFO full: dropped
        check(overflow && count == 64, "65th beat dropped, overflow = 1");
        p_ready = 100;
        wait_empty;
        check(count == 0, "all 64 drained in order");

        $display("--- Test 3: 500 random beats, random packet lengths and TREADY ---");
        rst_n = 0; @(posedge clk); #1 rst_n = 1;             // clear the overflow flag
        p_ready = 40; pkt = 0;
        for (n = 0; n < 500; n = n + 1) begin
            if (pkt == 0) pkt = 1 + {$random(seed)} % 20;    // new packet length
            while (!in_ready) begin @(posedge clk); #1; end  // like the FSM: never push into a full FIFO
            push($random(seed), pkt == 1);
            pkt = pkt - 1;
        end
        wait_empty;
        check(!overflow, "no overflow when in_ready is respected");

        if (errors == 0) $display("ALL TESTS PASSED (%0d checks)", checks);
        else             $display("%0d TEST(S) FAILED", errors);
        f = $fopen("results_tb_npu_stream_out.txt", "w");
        if (errors == 0) $fdisplay(f, "PASS (%0d checks)", checks);
        else             $fdisplay(f, "FAIL (%0d of %0d checks)", errors, checks);
        $fclose(f);
        $finish;
    end

    initial begin #200000; $display("TIMEOUT - beats lost"); f = $fopen("results_tb_npu_stream_out.txt", "w");
                  $fdisplay(f, "FAIL (timeout)"); $fclose(f); $finish; end

endmodule
