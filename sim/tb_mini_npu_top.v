`timescale 1ns / 1ps

// tb_mini_npu_top.v - full-system testbench for mini_npu_top
// Uses only the real interfaces, like the Zynq:
//   axi_wr / axi_rd   : Linux writing and reading the registers
//   DMA MM2S model    : sends weights + activations (random gaps)
//   DMA S2MM model    : reads the results (random TREADY)
// A reference model computes every expected result with the same integer rule as the numpy golden
// model; every result beat (data + TLAST) must match, in order.
//
// Tests:
//   1 ID register and idle STATUS
//   2 identity weights -> output = input (printed)
//   3 weights x2 + bias + ReLU (printed)
//   4 20 random jobs: B 1..64, K-blocks 1..8, random weights / bias / scale / ReLU / DMA speed
//   5 one sum split over two STARTs (ACC_CLEAR first, ACC_LAST second)
//   6 DMA stops reading: results wait in the FIFO, the next job waits for room
//   7 performance: B = 64, 16 K-blocks at full speed, CYCLES must be 1195
//   8 IRQ: stays low while IRQ_EN = 0 even with DONE = 1; with IRQ_EN high when DONE, low after
//     writing 1 to STATUS.DONE
//   9 real layer size: K = 784 (196 K-blocks), catches a too-small K-block counter
//  10 SOFT_RESET in the middle of a job (with CFG_ERR set): NPU idle again, flags cleared, FIFO empty,
//     next job bit-exact

module tb_mini_npu_top;

    // ---------------- DUT ----------------
    reg         clk = 0, rst_n = 0;
    reg  [5:0]  awaddr = 0, araddr = 0;
    reg  [31:0] wdata = 0;
    reg         awvalid = 0, wvalid = 0, bready = 0, arvalid = 0, rready = 0;
    wire        awready, wready, bvalid, arready, rvalid;
    wire [1:0]  bresp, rresp;
    wire [31:0] rdata;
    reg  [31:0] s_axis_tdata = 0;
    reg         s_axis_tvalid = 0, s_axis_tlast = 0, m_axis_tready = 0;
    wire        s_axis_tready, m_axis_tvalid, m_axis_tlast, irq;
    wire [31:0] m_axis_tdata;

    mini_npu_top dut (.clk(clk), .rst_n(rst_n),
        .s_axi_awaddr(awaddr), .s_axi_awprot(3'd0), .s_axi_awvalid(awvalid), .s_axi_awready(awready),
        .s_axi_wdata(wdata), .s_axi_wstrb(4'hF), .s_axi_wvalid(wvalid), .s_axi_wready(wready),
        .s_axi_bresp(bresp), .s_axi_bvalid(bvalid), .s_axi_bready(bready),
        .s_axi_araddr(araddr), .s_axi_arprot(3'd0), .s_axi_arvalid(arvalid), .s_axi_arready(arready),
        .s_axi_rdata(rdata), .s_axi_rresp(rresp), .s_axi_rvalid(rvalid), .s_axi_rready(rready),
        .s_axis_tdata(s_axis_tdata), .s_axis_tvalid(s_axis_tvalid),
        .s_axis_tready(s_axis_tready), .s_axis_tlast(s_axis_tlast),
        .m_axis_tdata(m_axis_tdata), .m_axis_tvalid(m_axis_tvalid),
        .m_axis_tready(m_axis_tready), .m_axis_tlast(m_axis_tlast), .irq(irq));

    always #5 clk = ~clk;

    integer errors = 0, checks = 0, f, show = 0, seed = 2026;
    integer p_valid = 100, p_ready = 100;
    integer i, k, b, c, n, t, e0, nb, nk;
    reg [31:0] rd;

    // ---------------- job data + reference model ----------------
    reg signed [7:0]  W   [0:195][0:3][0:3];     // W[kb][k][c]: weight of input 4kb+k for output c
    reg signed [7:0]  X   [0:195][0:63][0:3];    // X[kb][b][k]: input 4kb+k of vector b
    reg signed [31:0] BIAS [0:3];
    reg signed [31:0] acc [0:63][0:3];           // reference running sums

    function signed [7:0] ref_ppu(input signed [31:0] s, input signed [31:0] bs,
                                  input [15:0] m, input [5:0] sh, input relu);
        reg signed [63:0] r;
        begin
            r = (s + $signed({{32{bs[31]}}, bs})) * $signed({48'd0, m});
            if (sh != 0) r = (r + (64'sd1 <<< (sh - 1))) >>> sh;
            if (relu && r < 0) r = 0;
            ref_ppu = (r > 127) ? 127 : (r < -128) ? -128 : r[7:0];
        end
    endfunction

    // ---------------- DMA MM2S model (sends the input stream) ----------------
    reg [32:0] src [0:16383];  integer s_head = 0, s_tail = 0;     // {tlast, data}
    reg        stalled, src_kill = 0;                                 // src_kill = DMA reset
    always @(posedge clk) begin
        stalled = s_axis_tvalid && !s_axis_tready;
        #1;
        if (src_kill) s_axis_tvalid = 0;
        else if (!stalled) begin
            s_axis_tvalid = (s_head < s_tail) && ({$random(seed)} % 100 < p_valid);
            if (s_axis_tvalid) begin {s_axis_tlast, s_axis_tdata} = src[s_head]; s_head = s_head + 1; end
        end
    end

    // ---------------- DMA S2MM model + checker (receives the results) ----------------
    reg [32:0] exp_q [0:16383];  integer e_head = 0, e_tail = 0;     // expected {tlast, data}
    always @(posedge clk) begin
        if (m_axis_tvalid && m_axis_tready) begin
            checks = checks + 1;
            if (e_head >= e_tail || {m_axis_tlast, m_axis_tdata} !== exp_q[e_head]) begin
                $display("FAIL  result %0d: got %0d %0d %0d %0d last %0d, expected %0d %0d %0d %0d last %0d", e_head,
                         $signed(m_axis_tdata[7:0]), $signed(m_axis_tdata[15:8]), $signed(m_axis_tdata[23:16]),
                         $signed(m_axis_tdata[31:24]), m_axis_tlast,
                         $signed(exp_q[e_head][7:0]), $signed(exp_q[e_head][15:8]), $signed(exp_q[e_head][23:16]),
                         $signed(exp_q[e_head][31:24]), exp_q[e_head][32]);
                errors = errors + 1;
            end else if (show)
                $display("PASS  result: %4d %4d %4d %4d  last %0d", $signed(m_axis_tdata[7:0]), $signed(m_axis_tdata[15:8]),
                         $signed(m_axis_tdata[23:16]), $signed(m_axis_tdata[31:24]), m_axis_tlast);
            e_head = e_head + 1;
        end
        #1 m_axis_tready = {$random(seed)} % 100 < p_ready;
    end

    // ---------------- AXI4-Lite master (Linux) ----------------
    task axi_wr(input [5:0] a, input [31:0] d);
        begin
            @(posedge clk); #1;
            awaddr = a; awvalid = 1; wdata = d; wvalid = 1; bready = 1;
            @(posedge clk); while (!(awready && wready)) @(posedge clk);
            #1 awvalid = 0; wvalid = 0;
            while (!bvalid) begin @(posedge clk); #1; end
            @(posedge clk); #1 bready = 0;
        end
    endtask

    task axi_rd(input [5:0] a, output [31:0] d);
        begin
            @(posedge clk); #1;
            araddr = a; arvalid = 1; rready = 1;
            @(posedge clk); while (!arready) @(posedge clk);
            #1 arvalid = 0;
            while (!rvalid) begin @(posedge clk); #1; end
            d = rdata;
            @(posedge clk); #1 rready = 0;
        end
    endtask

    // ---------------- job tasks ----------------
    task random_data(input integer nb, input integer nkb);
        begin
            for (k = 0; k < nkb; k = k + 1)
                for (i = 0; i < 4; i = i + 1) begin
                    for (c = 0; c < 4; c = c + 1) W[k][i][c] = $random(seed);
                    for (b = 0; b < nb; b = b + 1) X[k][b][i] = $random(seed);
                end
        end
    endtask

    // queue the input stream + expected results, write the registers, START (does not wait)
    task start_job(input integer nb, input integer nkb, input clr, input lst,
                   input [15:0] m, input [5:0] sh, input relu);
        begin
            for (k = 0; k < nkb; k = k + 1) begin                 // stream: 4 weight beats (row 3 first), B inputs
                for (i = 3; i >= 0; i = i - 1) begin
                    src[s_tail] = {1'b0, W[k][i][3], W[k][i][2], W[k][i][1], W[k][i][0]}; s_tail = s_tail + 1;
                end
                for (b = 0; b < nb; b = b + 1) begin
                    src[s_tail] = {k == nkb - 1 && b == nb - 1, X[k][b][3], X[k][b][2], X[k][b][1], X[k][b][0]};
                    s_tail = s_tail + 1;
                end
            end
            for (b = 0; b < nb; b = b + 1)                        // reference sums
                for (c = 0; c < 4; c = c + 1) begin
                    if (clr) acc[b][c] = 0;
                    for (k = 0; k < nkb; k = k + 1)
                        for (i = 0; i < 4; i = i + 1) acc[b][c] = acc[b][c] + X[k][b][i] * W[k][i][c];
                end
            if (lst)                                              // expected results
                for (b = 0; b < nb; b = b + 1) begin
                    for (c = 0; c < 4; c = c + 1) exp_q[e_tail][c*8 +: 8] = ref_ppu(acc[b][c], BIAS[c], m, sh, relu);
                    exp_q[e_tail][32] = (b == nb - 1);
                    e_tail = e_tail + 1;
                end
            axi_wr(6'h08, nb);   axi_wr(6'h0C, nkb);
            axi_wr(6'h10, m);    axi_wr(6'h14, sh);
            for (c = 0; c < 4; c = c + 1) axi_wr(6'h20 + 4 * c, BIAS[c]);
            axi_wr(6'h00, {relu, lst, clr, 1'b1});                // CTRL: START
        end
    endtask

    // poll STATUS until DONE, wait for all results, clear DONE
    task finish_job;
        begin
            rd = 0; t = 0;
            while (!rd[1] && t < 100000) begin axi_rd(6'h04, rd); t = t + 1; end
            checks = checks + 1;
            if (rd[4:0] !== 5'b00010) begin $display("FAIL  STATUS = %h after the job", rd); errors = errors + 1; end
            t = 0;
            while (e_head != e_tail && t < 100000) begin @(posedge clk); t = t + 1; end
            checks = checks + 1;
            if (e_head != e_tail) begin $display("FAIL  %0d results missing", e_tail - e_head); errors = errors + 1; end
            axi_wr(6'h04, 32'h2);                                 // clear DONE
        end
    endtask

    task run_job(input integer nb, input integer nkb, input [15:0] m, input [5:0] sh, input relu);
        begin
            start_job(nb, nkb, 1, 1, m, sh, relu);
            finish_job;
        end
    endtask

    task check(input ok, input [8*56-1:0] name);
        begin
            checks = checks + 1;
            if (ok) $display("PASS  %0s", name);
            else begin $display("FAIL  %0s", name); errors = errors + 1; end
        end
    endtask

    // ---------------- the tests ----------------
    initial begin
        for (c = 0; c < 4; c = c + 1) BIAS[c] = 0;
        repeat (4) @(posedge clk); #1 rst_n = 1;

        $display("--- Test 1: ID and STATUS ---");
        axi_rd(6'h30, rd); check(rd == 32'h4E505501, "ID = 0x4E505501 (right bitstream)");
        axi_rd(6'h04, rd); check(rd == 0, "STATUS = 0 (idle)");

        $display("--- Test 2: identity weights -> output = input (expected 1 2 3 4 / -5 6 -7 127) ---");
        show = 1;
        for (i = 0; i < 4; i = i + 1) for (c = 0; c < 4; c = c + 1) W[0][i][c] = (i == c);
        X[0][0][0] = 1;  X[0][0][1] = 2; X[0][0][2] = 3;  X[0][0][3] = 4;
        X[0][1][0] = -5; X[0][1][1] = 6; X[0][1][2] = -7; X[0][1][3] = 127;
        run_job(2, 1, 1, 0, 0);

        $display("--- Test 3: weights x2, bias (10 0 0 -100), ReLU (expected 12 4 6 0 / 0 12 0 127) ---");
        for (i = 0; i < 4; i = i + 1) for (c = 0; c < 4; c = c + 1) W[0][i][c] = 2 * (i == c);
        BIAS[0] = 10; BIAS[3] = -100;
        run_job(2, 1, 1, 0, 1);
        show = 0;

        $display("--- Test 4: 20 random jobs ---");
        e0 = errors;
        for (n = 0; n < 20; n = n + 1) begin
            p_valid = 30 + {$random(seed)} % 71;
            p_ready = 30 + {$random(seed)} % 71;
            for (c = 0; c < 4; c = c + 1) BIAS[c] = $random(seed) >>> 16;
            nb = 1 + {$random(seed)} % 64;
            nk = 1 + {$random(seed)} % 8;
            random_data(nb, nk);
            run_job(nb, nk, $random(seed), 8 + {$random(seed)} % 16, $random(seed));
        end
        check(errors == e0, "20 random jobs bit-exact");
        p_valid = 100; p_ready = 100;

        $display("--- Test 5: one sum over two STARTs (3 + 2 K-blocks) ---");
        e0 = errors;
        random_data(10, 3); start_job(10, 3, 1, 0, 300, 12, 1); finish_job;   // clear, no results yet
        check(e_head == e_tail && !m_axis_tvalid, "no results after the first START");
        random_data(10, 2); start_job(10, 2, 0, 1, 300, 12, 1); finish_job;   // add, then results
        check(errors == e0, "10 results = sum of all 5 K-blocks");

        $display("--- Test 6: DMA stops reading ---");
        e0 = errors;
        p_ready = 0;
        random_data(64, 2); start_job(64, 2, 1, 1, 500, 13, 1);
        repeat (300) @(posedge clk);
        axi_rd(6'h04, rd); check(rd[1] && rd[14:8] == 64, "job done, all 64 results wait in the FIFO");
        axi_wr(6'h04, 32'h2);
        random_data(40, 2); start_job(40, 2, 1, 1, 77, 9, 0);
        repeat (300) @(posedge clk);
        axi_rd(6'h04, rd); check(rd[0] && !rd[2], "next job waits for room (BUSY, no overflow)");
        p_ready = 100;
        finish_job;
        check(errors == e0, "all 104 results right, TLAST after 64 and after 40");

        $display("--- Test 7: performance, B = 64, 16 K-blocks ---");
        random_data(64, 16);
        run_job(64, 16, 100, 14, 0);
        axi_rd(6'h1C, rd);
        $display("      CYCLES = %0d for %0d MACs -> %0d.%02d MACs per clock (peak 16)",
                 rd, 64 * 16 * 16, (64 * 16 * 16) / rd, ((64 * 16 * 16 * 100) / rd) % 100);
        // 16 x (4 load + 64 feed) + 15 x 6 drain + 1 room + 16 flush = 1195
        check(rd == 1195, "CYCLES = 1195 as calculated");

        $display("--- Test 8: IRQ ---");
        random_data(4, 2); start_job(4, 2, 1, 1, 200, 10, 1);   // IRQ_EN is still 0 (reset value)
        rd = 0; t = 0;
        while (!rd[1] && t < 1000) begin axi_rd(6'h04, rd); t = t + 1; end
        check(rd[1] && irq == 0, "DONE = 1 but IRQ_EN = 0 -> IRQ stays low");
        finish_job;
        axi_wr(6'h18, 1);                                        // IRQ_EN = 1
        random_data(4, 2); start_job(4, 2, 1, 1, 200, 10, 1);
        check(irq == 0, "IRQ low while the job is still running");
        t = 0; while (!irq && t < 10000) begin @(posedge clk); t = t + 1; end
        check(irq == 1, "IRQ goes high when the job is done");
        finish_job;                                              // reads DONE, writes 1 to clear it
        check(irq == 0, "IRQ low after clearing DONE");
        axi_wr(6'h18, 0);

        $display("--- Test 9: K = 784 (196 K-blocks), B = 2 ---");
        e0 = errors;
        random_data(2, 196);
        run_job(2, 196, 23170, 24, 1);
        check(errors == e0, "784-input layer bit-exact");

        $display("--- Test 10: SOFT_RESET in the middle of a job ---");
        e0 = errors;
        n = e_tail;                                              // results from here on will be thrown away
        p_ready = 0;                                             // first: 8 results left waiting in the FIFO
        random_data(8, 1); start_job(8, 1, 1, 1, 1, 6, 0);
        t = 0; rd = 0;
        while (!rd[1] && t < 1000) begin axi_rd(6'h04, rd); t = t + 1; end
        check(rd[14:8] == 8, "8 results waiting in the FIFO");
        axi_wr(6'h04, 32'h2);
        axi_wr(6'h08, 0); axi_wr(6'h00, 32'h1);                 // a bad START (B = 0) sets CFG_ERR
        p_valid = 0;                                             // then: a job that gets only 40 of its 80 beats
        random_data(16, 4); start_job(16, 4, 1, 1, 1, 6, 0);
        s_tail = s_tail - 40;
        p_valid = 100;
        e_tail = n;
        repeat (200) @(posedge clk);
        axi_rd(6'h04, rd); check(rd[0] == 1 && rd[4] == 1, "job stuck waiting for data (BUSY), CFG_ERR set");
        src_kill = 1; s_head = s_tail;                           // the DMA is reset too
        axi_wr(6'h00, 32'h10);                                   // SOFT_RESET
        repeat (2) @(posedge clk);
        src_kill = 0; p_ready = 100;
        axi_rd(6'h04, rd); check(rd[4:0] == 0 && rd[14:8] == 0, "after SOFT_RESET: idle, no flags, FIFO empty");
        random_data(16, 4);
        run_job(16, 4, 9000, 15, 1);
        check(errors == e0, "next job after SOFT_RESET bit-exact");

        if (errors == 0) $display("ALL TESTS PASSED (%0d checks, %0d results)", checks, e_head);
        else             $display("%0d TEST(S) FAILED", errors);
        f = $fopen("results_tb_mini_npu_top.txt", "w");
        if (errors == 0) $fdisplay(f, "PASS (%0d checks)", checks);
        else             $fdisplay(f, "FAIL (%0d of %0d checks)", errors, checks);
        $fclose(f);
        $finish;
    end

    initial begin #50000000; $display("TIMEOUT"); f = $fopen("results_tb_mini_npu_top.txt", "w");
                  $fdisplay(f, "FAIL (timeout)"); $fclose(f); $finish; end

endmodule
