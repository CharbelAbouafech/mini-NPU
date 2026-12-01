`timescale 1ns / 1ps

// tb_npu_regs.v - testbench for npu_regs (AXI4-Lite registers)
// axi_write / axi_read act like the ARM. Each test catches:
//   1 ID / reset values wrong                       5 DONE not set / IRQ wrong / write-1-to-clear broken
//   2 a register not stored, wrong width, ID writable  6 CYCLES not counting, STATUS inputs not shown
//   3 START not a 1-clock pulse                      7 byte strobes ignored (200 random BIAS writes)
//   4 settings or START accepted while BUSY          8 address and data on different clocks (Zynq may do this)
//   5 also: IRQ_EN ignored (IRQ without IRQ_EN)      9 IN_ERR / CFG_ERR not set or not cleared, SOFT_RESET not
//                                                      a pulse or not clearing the flags
//  10 unused address (0x34..0x3C) not reading 0, or a write there changing a register / pulsing START
//  every transfer: BRESP / RRESP not OKAY (Linux would see a bus error)

module tb_npu_regs;

    reg         clk = 0, rst_n = 0;
    reg  [5:0]  awaddr = 0, araddr = 0;
    reg  [31:0] wdata = 0;
    reg  [3:0]  wstrb = 4'hF;
    reg         awvalid = 0, wvalid = 0, bready = 0, arvalid = 0, rready = 0;
    wire        awready, wready, bvalid, arready, rvalid;
    wire [1:0]  bresp, rresp;
    wire [31:0] rdata;
    wire        start, soft_rst, acc_clear, acc_last, relu_en, irq;
    wire [6:0]  dim_b;
    wire [15:0] dim_k, qscale;
    wire [5:0]  qshift;
    wire [127:0] bias;
    reg         busy = 0, done_p = 0, in_err_p = 0, cfg_err_p = 0, overflow = 0;
    reg  [6:0]  out_count = 0;

    npu_regs dut (.clk(clk), .rst_n(rst_n),
        .s_axi_awaddr(awaddr), .s_axi_awprot(3'd0), .s_axi_awvalid(awvalid), .s_axi_awready(awready),
        .s_axi_wdata(wdata), .s_axi_wstrb(wstrb), .s_axi_wvalid(wvalid), .s_axi_wready(wready),
        .s_axi_bresp(bresp), .s_axi_bvalid(bvalid), .s_axi_bready(bready),
        .s_axi_araddr(araddr), .s_axi_arprot(3'd0), .s_axi_arvalid(arvalid), .s_axi_arready(arready),
        .s_axi_rdata(rdata), .s_axi_rresp(rresp), .s_axi_rvalid(rvalid), .s_axi_rready(rready),
        .start(start), .soft_rst(soft_rst), .acc_clear(acc_clear), .acc_last(acc_last), .relu_en(relu_en),
        .dim_b(dim_b), .dim_k(dim_k), .qscale(qscale), .qshift(qshift), .bias(bias), .irq(irq),
        .busy(busy), .done_p(done_p), .in_err_p(in_err_p), .cfg_err_p(cfg_err_p),
        .overflow(overflow), .out_count(out_count));

    always #5 clk = ~clk;

    integer errors = 0, checks = 0, f, n, seed = 99, n_start = 0, n_soft = 0;
    reg [31:0] rd, mdl [0:3], d, s32;
    reg [175:0] snap;                    // all setting outputs: 3 + 7 + 16 + 16 + 6 + 128 bits
    integer    e;
    reg [3:0]  s;
    reg [1:0]  a;

    always @(posedge clk) if (start) n_start = n_start + 1;   // count START pulses
    always @(posedge clk) if (soft_rst) n_soft = n_soft + 1;  // count SOFT_RESET pulses
    integer n_bad_resp = 0;                                    // responses that were not OKAY
    always @(posedge clk) if ((bvalid && bresp !== 2'b00) || (rvalid && rresp !== 2'b00)) n_bad_resp = n_bad_resp + 1;

    // ---- AXI4-Lite write: order 0 = address and data together, 1 = address first, 2 = data first ----
    task axi_write_order(input [5:0] addr, input [31:0] data, input [3:0] strb, input integer order);
        begin
            @(posedge clk); #1;
            bready = 1;
            fork
                begin
                    if (order == 2) repeat (3) @(posedge clk);
                    #1 awaddr = addr; awvalid = 1;
                    @(posedge clk); while (!awready) @(posedge clk);
                    #1 awvalid = 0;
                end
                begin
                    if (order == 1) repeat (3) @(posedge clk);
                    #1 wdata = data; wstrb = strb; wvalid = 1;
                    @(posedge clk); while (!wready) @(posedge clk);
                    #1 wvalid = 0;
                end
            join
            while (!bvalid) begin @(posedge clk); #1; end
            @(posedge clk); #1 bready = 0;
        end
    endtask

    task axi_write(input [5:0] addr, input [31:0] data, input [3:0] strb);
        axi_write_order(addr, data, strb, 0);
    endtask

    task axi_read(input [5:0] addr, output [31:0] data);
        begin
            @(posedge clk); #1;
            araddr = addr; arvalid = 1; rready = 1;
            @(posedge clk); while (!arready) @(posedge clk);
            #1 arvalid = 0;
            while (!rvalid) begin @(posedge clk); #1; end
            data = rdata;
            @(posedge clk); #1 rready = 0;
        end
    endtask

    task check(input ok, input [8*48-1:0] name);
        begin
            checks = checks + 1;
            if (ok) $display("PASS  %0s", name);
            else begin $display("FAIL  %0s", name); errors = errors + 1; end
        end
    endtask

    task finish_test;
        begin
            if (errors == 0) $display("ALL TESTS PASSED (%0d checks)", checks);
            else             $display("%0d TEST(S) FAILED", errors);
            f = $fopen("results_tb_npu_regs.txt", "w");
            if (errors == 0) $fdisplay(f, "PASS (%0d checks)", checks);
            else             $fdisplay(f, "FAIL (%0d of %0d checks)", errors, checks);
            $fclose(f);
            $finish;
        end
    endtask

    initial begin #200000; $display("TIMEOUT - an AXI transfer never finished"); errors = errors + 1; finish_test; end

    initial begin
        repeat (2) @(posedge clk); #1 rst_n = 1;

        $display("--- Test 1: ID and reset values ---");
        axi_read(6'h30, rd); check(rd == 32'h4E505501, "ID = 0x4E505501");
        axi_read(6'h04, rd); check(rd == 0, "STATUS = 0");
        axi_read(6'h08, rd); check(rd == 1, "DIM_B = 1");
        axi_read(6'h00, rd); check(rd == 0, "CTRL = 0 (ACC_CLEAR / ACC_LAST / RELU off)");
        axi_read(6'h0C, rd); check(rd == 1, "DIM_K = 1");
        axi_read(6'h10, rd); check(rd == 1, "QUANT_SCALE = 1");
        axi_read(6'h14, rd); check(rd == 0, "QUANT_SHIFT = 0");
        axi_read(6'h18, rd); check(rd == 0, "IRQ_EN = 0");
        axi_read(6'h1C, rd); check(rd == 0, "CYCLES = 0");
        d = 0; for (n = 0; n < 4; n = n + 1) begin axi_read(6'h20 + 4 * n, rd); d = d | rd; end
        check(d == 0, "BIAS0..3 = 0");

        $display("--- Test 2: write and read back ---");
        axi_write(6'h08, 64, 4'hF);          axi_read(6'h08, rd); check(rd == 64 && dim_b == 64, "DIM_B = 64");
        axi_write(6'h0C, 196, 4'hF);         axi_read(6'h0C, rd); check(rd == 196 && dim_k == 196, "DIM_K = 196");
        axi_write(6'h10, 23170, 4'hF);       axi_read(6'h10, rd); check(rd == 23170 && qscale == 23170, "QUANT_SCALE = 23170");
        axi_write(6'h14, 24, 4'hF);          axi_read(6'h14, rd); check(rd == 24 && qshift == 24, "QUANT_SHIFT = 24");
        axi_write(6'h2C, -32'd500, 4'hF);    axi_read(6'h2C, rd); check(rd == -32'd500 && bias[127:96] == -32'd500, "BIAS3 = -500");
        axi_write(6'h00, 32'hE, 4'hF);       axi_read(6'h00, rd); check(rd == 32'hE && acc_clear && acc_last && relu_en, "CTRL clear, last, relu");
        axi_write(6'h08, 32'hFFFFFFFF, 4'hF); axi_read(6'h08, rd); check(rd == 32'h7F, "DIM_B keeps only 7 bits");
        axi_write(6'h30, 0, 4'hF);           axi_read(6'h30, rd); check(rd == 32'h4E505501, "ID is read-only");

        $display("--- Test 3: START ---");
        axi_write(6'h00, 32'h1, 4'hF);
        check(n_start == 1, "START gives exactly one pulse");
        axi_read(6'h00, rd); check(rd[0] == 0, "START bit reads back 0");

        $display("--- Test 4: settings frozen while BUSY ---");
        axi_write(6'h08, 10, 4'hF);
        busy = 1;
        axi_write(6'h08, 20, 4'hF);
        axi_write(6'h00, 32'h1, 4'hF);
        axi_read(6'h04, rd);
        check(dim_b == 10 && n_start == 1 && rd[0] == 1, "DIM_B and START ignored, STATUS.BUSY = 1");
        busy = 0;

        $display("--- Test 5: DONE and IRQ ---");
        done_p = 1; @(posedge clk); #1 done_p = 0;           // IRQ_EN is still 0 (reset value)
        axi_read(6'h04, rd); check(rd[1] == 1 && irq == 0, "DONE = 1 but IRQ_EN = 0 -> IRQ stays low");
        axi_write(6'h18, 1, 4'hF);                           // IRQ_EN = 1
        done_p = 1; @(posedge clk); #1 done_p = 0;
        axi_read(6'h04, rd); check(rd[1] == 1 && irq == 1, "done pulse -> DONE = 1, IRQ = 1");
        axi_write(6'h04, 32'h2, 4'hF);
        axi_read(6'h04, rd); check(rd[1] == 0 && irq == 0, "write 1 to DONE clears it and the IRQ");
        done_p = 1; @(posedge clk); #1 done_p = 0;
        axi_write(6'h00, 32'h1, 4'hF);
        check(irq == 0, "START also clears DONE");

        $display("--- Test 6: CYCLES and STATUS inputs ---");
        busy = 1; repeat (37) @(posedge clk); #1 busy = 0;
        axi_read(6'h1C, rd); check(rd == 37, "CYCLES = 37 after 37 busy clocks");
        overflow = 1; out_count = 64;
        axi_read(6'h04, rd); check(rd[2] == 1 && rd[14:8] == 64, "STATUS shows OVERFLOW and OUT_COUNT = 64");
        overflow = 0; out_count = 0;

        $display("--- Test 7: 200 random writes / reads of BIAS0..3 (random byte strobes) ---");
        for (n = 0; n < 4; n = n + 1) begin mdl[n] = 0; axi_write(6'h20 + 4 * n, 0, 4'hF); end
        for (n = 0; n < 200; n = n + 1) begin
            a = $random(seed); d = $random(seed); s = $random(seed);
            axi_write(6'h20 + 4 * a, d, s);
            mdl[a] = {s[3] ? d[31:24] : mdl[a][31:24], s[2] ? d[23:16] : mdl[a][23:16],
                      s[1] ? d[15:8]  : mdl[a][15:8],  s[0] ? d[7:0]   : mdl[a][7:0]};
            a = $random(seed);
            axi_read(6'h20 + 4 * a, rd);
            checks = checks + 1;
            if (rd !== mdl[a]) begin $display("FAIL  BIAS%0d = %h, expected %h", a, rd, mdl[a]); errors = errors + 1; end
        end

        $display("--- Test 8: address and data on different clocks ---");
        axi_write_order(6'h24, 32'hCAFE0001, 4'hF, 1);       // address 3 clocks before data
        axi_read(6'h24, rd); check(rd == 32'hCAFE0001, "address first, data 3 clocks later");
        axi_write_order(6'h24, 32'hCAFE0002, 4'hF, 2);       // data 3 clocks before address
        axi_read(6'h24, rd); check(rd == 32'hCAFE0002, "data first, address 3 clocks later");

        $display("--- Test 9: IN_ERR, CFG_ERR and SOFT_RESET ---");
        in_err_p = 1; cfg_err_p = 1; @(posedge clk); #1 in_err_p = 0; cfg_err_p = 0;
        axi_read(6'h04, rd); check(rd[3] && rd[4], "error pulses -> IN_ERR = 1, CFG_ERR = 1");
        axi_write(6'h04, 32'h8, 4'hF);
        axi_read(6'h04, rd); check(!rd[3] && rd[4], "write 1 to IN_ERR clears only IN_ERR");
        axi_write(6'h04, 32'h10, 4'hF);
        axi_read(6'h04, rd); check(!rd[4], "write 1 to CFG_ERR clears it");
        done_p = 1; in_err_p = 1; cfg_err_p = 1; @(posedge clk); #1 done_p = 0; in_err_p = 0; cfg_err_p = 0;
        axi_read(6'h04, rd); check(rd[4:0] == 5'b11010, "DONE, IN_ERR, CFG_ERR all set");
        axi_write(6'h00, 32'h10, 4'hF);                      // SOFT_RESET
        axi_read(6'h04, rd); check(rd[4:0] == 0 && n_soft == 1, "SOFT_RESET: one pulse, clears all three flags");

        $display("--- Test 10: unused addresses 0x34..0x3C ---");
        axi_write(6'h18, 0, 4'hF);                           // IRQ_EN = 0, so a write of 1s into it would show
        snap = {acc_clear, acc_last, relu_en, dim_b, dim_k, qscale, qshift, bias};
        axi_read(6'h18, d);                                  // IRQ_EN before
        e = n_start; n = n_soft;
        axi_write(6'h34, 32'hFFFFFFFF, 4'hF); axi_write(6'h38, 32'hFFFFFFFF, 4'hF); axi_write(6'h3C, 32'hFFFFFFFF, 4'hF);
        rd = 0;
        axi_read(6'h34, s32); rd = rd | s32; axi_read(6'h38, s32); rd = rd | s32; axi_read(6'h3C, s32); rd = rd | s32;
        check(rd == 0, "unused addresses read 0");
        axi_read(6'h18, s32);
        check(snap == {acc_clear, acc_last, relu_en, dim_b, dim_k, qscale, qshift, bias} && s32 == d
              && n_start == e && n_soft == n, "writes to unused addresses change nothing");
        check(n_bad_resp == 0, "every BRESP / RRESP was OKAY");

        finish_test;
    end

endmodule
