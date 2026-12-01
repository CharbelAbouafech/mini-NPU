`timescale 1ns / 1ps

// npu_regs.v - AXI4-Lite registers: how Linux / the ARM controls the NPU
//
// Register map (byte offsets):
//   0x00 CTRL         [0] START (write 1, reads 0)   [1] ACC_CLEAR   [2] ACC_LAST   [3] RELU_EN
//                     [4] SOFT_RESET (write 1, reads 0)
//   0x04 STATUS       [0] BUSY   [1] DONE (write 1 to clear)   [2] OVERFLOW   [3] IN_ERR (w1c)
//                     [4] CFG_ERR (w1c)   [14:8] OUT_COUNT
//   0x08 DIM_B [6:0]   batch size B (1..64)
//   0x0C DIM_K [15:0]  number of K-blocks = K / 4, NOT K  (a 784-input layer: DIM_K = 196)
//   0x10 QUANT_SCALE [15:0]  0x14 QUANT_SHIFT [5:0] (values above 50 act as 50)
//   0x18 IRQ_EN [0]   0x1C CYCLES (read only)   0x20..0x2C BIAS0..3   0x30 ID = 0x4E505501
//
// How it works:
//   - write: the address and the data may arrive in any order; each is kept until the other one
//     is there, then the register is written (only the bytes with WSTRB = 1) and BVALID goes high
//   - read: one at a time, the value is registered onto RDATA with RVALID
//   - settings (CTRL[3:1], DIM_*, QUANT_*, BIAS*) and START are ignored while BUSY;
//     IRQ_EN and SOFT_RESET still work while BUSY
//   - DONE / IN_ERR / CFG_ERR are set by pulses from the FSM; a new pulse wins over a clear
//   - IRQ = DONE and IRQ_EN; CYCLES restarts at START and counts every BUSY clock
//   - unused addresses (0x34..0x3C) read 0, writes there do nothing; every response is OKAY
//   - the word index is address bits [5:2], so the map needs AXI_AW = 6 (64 bytes)

module npu_regs #(
    parameter AXI_AW = 6
)(
    input  wire              clk,
    input  wire              rst_n,
    // AXI4-Lite slave
    input  wire [AXI_AW-1:0] s_axi_awaddr,
    input  wire [2:0]        s_axi_awprot,
    input  wire              s_axi_awvalid,
    output wire              s_axi_awready,
    input  wire [31:0]       s_axi_wdata,
    input  wire [3:0]        s_axi_wstrb,
    input  wire              s_axi_wvalid,
    output wire              s_axi_wready,
    output wire [1:0]        s_axi_bresp,
    output reg               s_axi_bvalid,
    input  wire              s_axi_bready,
    input  wire [AXI_AW-1:0] s_axi_araddr,
    input  wire [2:0]        s_axi_arprot,
    input  wire              s_axi_arvalid,
    output wire              s_axi_arready,
    output reg  [31:0]       s_axi_rdata,
    output wire [1:0]        s_axi_rresp,
    output reg               s_axi_rvalid,
    input  wire              s_axi_rready,
    // settings to the NPU
    output reg               start,
    output reg               soft_rst,
    output reg               acc_clear,
    output reg               acc_last,
    output reg               relu_en,
    output reg  [6:0]        dim_b,
    output reg  [15:0]       dim_k,
    output reg  [15:0]       qscale,
    output reg  [5:0]        qshift,
    output wire [127:0]      bias,
    output wire              irq,
    // status from the NPU
    input  wire              busy,
    input  wire              done_p,
    input  wire              in_err_p,
    input  wire              cfg_err_p,
    input  wire              overflow,
    input  wire [6:0]        out_count
);

    localparam [31:0] ID = 32'h4E50_5501;

    reg [31:0] bias_reg [0:3];
    reg        irq_en, done, in_err, cfg_err;
    reg [31:0] cycles;

    assign bias = {bias_reg[3], bias_reg[2], bias_reg[1], bias_reg[0]};
    assign irq  = done && irq_en;

    // value of each register as it reads back
    function [31:0] read_value(input [3:0] word);
        case (word)
            4'h0: read_value = {28'd0, relu_en, acc_last, acc_clear, 1'b0};
            4'h1: read_value = {17'd0, out_count, 3'd0, cfg_err, in_err, overflow, done, busy};
            4'h2: read_value = {25'd0, dim_b};
            4'h3: read_value = {16'd0, dim_k};
            4'h4: read_value = {16'd0, qscale};
            4'h5: read_value = {26'd0, qshift};
            4'h6: read_value = {31'd0, irq_en};
            4'h7: read_value = cycles;
            4'h8: read_value = bias_reg[0];
            4'h9: read_value = bias_reg[1];
            4'hA: read_value = bias_reg[2];
            4'hB: read_value = bias_reg[3];
            4'hC: read_value = ID;
            default: read_value = 32'd0;
        endcase
    endfunction

    // old value with the strobed bytes replaced by the new ones
    function [31:0] with_strobes(input [31:0] old_v, input [31:0] new_v, input [3:0] strb);
        with_strobes = {strb[3] ? new_v[31:24] : old_v[31:24], strb[2] ? new_v[23:16] : old_v[23:16],
                        strb[1] ? new_v[15: 8] : old_v[15: 8], strb[0] ? new_v[ 7: 0] : old_v[ 7: 0]};
    endfunction

    // ================= write channel =================
    reg              have_addr, have_data;
    reg [AXI_AW-1:0] wr_addr;
    reg [31:0]       wr_data;
    reg [3:0]        wr_strb;

    assign s_axi_awready = !have_addr && !s_axi_bvalid;
    assign s_axi_wready  = !have_data && !s_axi_bvalid;
    assign s_axi_bresp   = 2'b00;

    wire        do_write  = have_addr && have_data;
    wire [3:0]  wr_word   = wr_addr[5:2];
    wire [31:0] new_value = with_strobes(read_value(wr_word), wr_data, wr_strb);
    wire        frozen    = busy || start;              // settings locked while a job runs
    wire        byte0     = do_write && wr_strb[0];      // CTRL / STATUS control bits are in byte 0
    wire        status_wr = byte0 && (wr_word == 4'h1);

    integer i;

    always @(posedge clk) begin
        if (!rst_n) begin
            have_addr    <= 1'b0;  have_data <= 1'b0;
            wr_addr      <= {AXI_AW{1'b0}};
            wr_data      <= 32'd0;  wr_strb <= 4'd0;
            s_axi_bvalid <= 1'b0;
            start        <= 1'b0;  soft_rst <= 1'b0;
            acc_clear    <= 1'b0;  acc_last <= 1'b0;  relu_en <= 1'b0;
            dim_b        <= 7'd1;  dim_k <= 16'd1;  qscale <= 16'd1;  qshift <= 6'd0;
            irq_en       <= 1'b0;
            for (i = 0; i < 4; i = i + 1) bias_reg[i] <= 32'd0;
        end else begin
            if (s_axi_awvalid && s_axi_awready) begin have_addr <= 1'b1; wr_addr <= s_axi_awaddr; end
            if (s_axi_wvalid && s_axi_wready)   begin have_data <= 1'b1; wr_data <= s_axi_wdata; wr_strb <= s_axi_wstrb; end
            if (s_axi_bvalid && s_axi_bready)   s_axi_bvalid <= 1'b0;

            start    <= byte0 && (wr_word == 4'h0) && wr_data[0] && !busy;
            soft_rst <= byte0 && (wr_word == 4'h0) && wr_data[4];

            if (do_write) begin
                have_addr    <= 1'b0;
                have_data    <= 1'b0;
                s_axi_bvalid <= 1'b1;
                case (wr_word)
                    4'h0: if (!frozen) {relu_en, acc_last, acc_clear} <= new_value[3:1];
                    4'h2: if (!frozen) dim_b  <= new_value[6:0];
                    4'h3: if (!frozen) dim_k  <= new_value[15:0];
                    4'h4: if (!frozen) qscale <= new_value[15:0];
                    4'h5: if (!frozen) qshift <= new_value[5:0];
                    4'h6: irq_en <= new_value[0];
                    4'h8, 4'h9, 4'hA, 4'hB: if (!frozen) bias_reg[wr_word - 4'h8] <= new_value;
                    default: ;                          // STATUS (below), CYCLES, ID, unused
                endcase
            end
        end
    end

    // ================= status flags and cycle counter =================
    always @(posedge clk) begin
        if (!rst_n) begin
            done <= 1'b0;  in_err <= 1'b0;  cfg_err <= 1'b0;
            cycles <= 32'd0;
        end else begin
            if (done_p)                                           done <= 1'b1;
            else if ((status_wr && wr_data[1]) || start || soft_rst) done <= 1'b0;

            if (in_err_p)                                         in_err <= 1'b1;
            else if ((status_wr && wr_data[3]) || soft_rst)       in_err <= 1'b0;

            if (cfg_err_p)                                        cfg_err <= 1'b1;
            else if ((status_wr && wr_data[4]) || soft_rst)       cfg_err <= 1'b0;

            if (start)     cycles <= 32'd0;
            else if (busy) cycles <= cycles + 32'd1;
        end
    end

    // ================= read channel =================
    assign s_axi_arready = !s_axi_rvalid;
    assign s_axi_rresp   = 2'b00;

    always @(posedge clk) begin
        if (!rst_n) begin
            s_axi_rvalid <= 1'b0;
            s_axi_rdata  <= 32'd0;
        end else if (s_axi_arvalid && s_axi_arready) begin
            s_axi_rvalid <= 1'b1;
            s_axi_rdata  <= read_value(s_axi_araddr[5:2]);
        end else if (s_axi_rvalid && s_axi_rready) begin
            s_axi_rvalid <= 1'b0;
        end
    end

endmodule
