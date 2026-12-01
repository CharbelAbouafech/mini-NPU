`timescale 1ns / 1ps

// mini_npu_top.v - the mini-NPU: 4x4 INT8 weight-stationary systolic array with AXI interfaces
//
//   s_axi   AXI4-Lite slave   <- ARM (GP0): registers, see npu_regs.v
//   s_axis  AXI4-Stream slave <- DMA MM2S: weights + activations, order in npu_fsm.v
//   m_axis  AXI4-Stream master-> DMA S2MM: results, 4 INT8 per beat, TLAST on a job's last result
//   irq                       -> IRQ_F2P: high while STATUS.DONE and IRQ_EN
//
// How the data flows:
//   s_axis -> stream_in -> fsm --weights--> systolic array
//                              --inputs---> skew -> systolic array -> de-skew -> accum -> ppu -> stream_out -> m_axis
//                              --{valid, clear, last, idx}--> 7-clock delay line ----^
// The delay line keeps each vector's labels next to its numbers: a vector fed at edge e leaves the
// de-skew after edge e + 7 (skew row r: r clocks, PE row 3 + column c: 4 + c, de-skew: 3 - c).
// SOFT_RESET resets everything except the registers, so the settings are kept.

module mini_npu_top (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 clk CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF s_axi:s_axis:m_axis, ASSOCIATED_RESET rst_n" *)
    input  wire        clk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 rst_n RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    input  wire        rst_n,

    input  wire [5:0]  s_axi_awaddr,
    input  wire [2:0]  s_axi_awprot,
    input  wire        s_axi_awvalid,
    output wire        s_axi_awready,
    input  wire [31:0] s_axi_wdata,
    input  wire [3:0]  s_axi_wstrb,
    input  wire        s_axi_wvalid,
    output wire        s_axi_wready,
    output wire [1:0]  s_axi_bresp,
    output wire        s_axi_bvalid,
    input  wire        s_axi_bready,
    input  wire [5:0]  s_axi_araddr,
    input  wire [2:0]  s_axi_arprot,
    input  wire        s_axi_arvalid,
    output wire        s_axi_arready,
    output wire [31:0] s_axi_rdata,
    output wire [1:0]  s_axi_rresp,
    output wire        s_axi_rvalid,
    input  wire        s_axi_rready,

    input  wire [31:0] s_axis_tdata,
    input  wire        s_axis_tvalid,
    output wire        s_axis_tready,
    input  wire        s_axis_tlast,

    output wire [31:0] m_axis_tdata,
    output wire        m_axis_tvalid,
    input  wire        m_axis_tready,
    output wire        m_axis_tlast,

    (* X_INTERFACE_INFO = "xilinx.com:signal:interrupt:1.0 irq INTERRUPT" *)
    (* X_INTERFACE_PARAMETER = "SENSITIVITY LEVEL_HIGH" *)
    output wire        irq
);

    localparam N      = 4;
    localparam MAX_B  = 64;
    localparam DEPTH  = 64;
    localparam CTRL_D = 7;               // clocks from a fed vector to its de-skewed sums

    // ---------------- registers ----------------
    wire         start, soft_rst, cfg_clear, cfg_last, relu_en;
    wire [6:0]   dim_b, out_count;
    wire [15:0]  dim_k, qscale;
    wire [5:0]   qshift;
    wire [127:0] bias;
    wire         busy, done_p, in_err_p, cfg_err_p, overflow;

    npu_regs u_regs (
        .clk(clk), .rst_n(rst_n),
        .s_axi_awaddr(s_axi_awaddr), .s_axi_awprot(s_axi_awprot), .s_axi_awvalid(s_axi_awvalid),
        .s_axi_awready(s_axi_awready), .s_axi_wdata(s_axi_wdata), .s_axi_wstrb(s_axi_wstrb),
        .s_axi_wvalid(s_axi_wvalid), .s_axi_wready(s_axi_wready), .s_axi_bresp(s_axi_bresp),
        .s_axi_bvalid(s_axi_bvalid), .s_axi_bready(s_axi_bready), .s_axi_araddr(s_axi_araddr),
        .s_axi_arprot(s_axi_arprot), .s_axi_arvalid(s_axi_arvalid), .s_axi_arready(s_axi_arready),
        .s_axi_rdata(s_axi_rdata), .s_axi_rresp(s_axi_rresp), .s_axi_rvalid(s_axi_rvalid),
        .s_axi_rready(s_axi_rready),
        .start(start), .soft_rst(soft_rst), .acc_clear(cfg_clear), .acc_last(cfg_last), .relu_en(relu_en),
        .dim_b(dim_b), .dim_k(dim_k), .qscale(qscale), .qshift(qshift), .bias(bias), .irq(irq),
        .busy(busy), .done_p(done_p), .in_err_p(in_err_p), .cfg_err_p(cfg_err_p),
        .overflow(overflow), .out_count(out_count)
    );

    wire dp_rst_n = rst_n && !soft_rst;  // reset for everything except the registers

    // ---------------- input stream ----------------
    wire        in_valid, in_ready, in_last;
    wire [31:0] in_data;

    npu_stream_in u_stream_in (
        .clk(clk), .rst_n(dp_rst_n),
        .s_axis_tdata(s_axis_tdata), .s_axis_tvalid(s_axis_tvalid),
        .s_axis_tready(s_axis_tready), .s_axis_tlast(s_axis_tlast),
        .out_valid(in_valid), .out_ready(in_ready), .out_data(in_data), .out_last(in_last)
    );

    // ---------------- controller ----------------
    wire        w_load, a_valid, a_clear, a_last;
    wire [31:0] w_data, a_data;
    wire [5:0]  a_idx;
    wire [6:0]  job_b;

    npu_fsm #(.MAX_B(MAX_B), .DEPTH(DEPTH)) u_fsm (
        .clk(clk), .rst_n(dp_rst_n),
        .start(start), .cfg_b(dim_b), .cfg_kb(dim_k), .cfg_clear(cfg_clear), .cfg_last(cfg_last),
        .in_valid(in_valid), .in_ready(in_ready), .in_data(in_data), .in_last(in_last),
        .out_count(out_count),
        .w_load(w_load), .w_data(w_data),
        .a_valid(a_valid), .a_data(a_data), .a_idx(a_idx), .a_clear(a_clear), .a_last(a_last),
        .job_b(job_b), .busy(busy), .done_p(done_p), .in_err_p(in_err_p), .cfg_err_p(cfg_err_p)
    );

    // ---------------- skew -> systolic array -> de-skew ----------------
    wire [N*8-1:0]  a_skewed;
    wire [N*32-1:0] psum_raw, psum_aligned;

    npu_skew #(.N(N), .W(8), .REVERSE(0)) u_skew (
        .clk(clk), .rst_n(dp_rst_n), .in(a_data), .out(a_skewed));

    npu_systolic_array #(.N(N)) u_array (
        .clk(clk), .rst_n(dp_rst_n), .load_w(w_load), .w_in(w_data), .a_in(a_skewed), .psum_out(psum_raw));

    npu_skew #(.N(N), .W(32), .REVERSE(1)) u_deskew (
        .clk(clk), .rst_n(dp_rst_n), .in(psum_raw), .out(psum_aligned));

    // labels of each vector, delayed to line up with its sums: {valid, clear, last, idx}
    reg [8:0] labels [1:CTRL_D];
    integer i;
    always @(posedge clk) begin
        if (!dp_rst_n) begin
            for (i = 1; i <= CTRL_D; i = i + 1) labels[i] <= 9'd0;
        end else begin
            labels[1] <= {a_valid, a_clear, a_last, a_idx};
            for (i = 2; i <= CTRL_D; i = i + 1) labels[i] <= labels[i-1];
        end
    end

    // ---------------- accumulator ----------------
    wire            acc_valid;
    wire [5:0]      acc_idx;
    wire [N*32-1:0] acc_data;

    npu_accum #(.N(N), .MAX_B(MAX_B), .AW(6)) u_accum (
        .clk(clk), .rst_n(dp_rst_n),
        .in_valid(labels[CTRL_D][8]), .in_idx(labels[CTRL_D][5:0]), .in_data(psum_aligned),
        .acc_clear(labels[CTRL_D][7]), .acc_last(labels[CTRL_D][6]),
        .out_valid(acc_valid), .out_idx(acc_idx), .out_data(acc_data));

    // ---------------- post-processing (bias, scale, ReLU, INT8) ----------------
    wire           ppu_valid;
    wire [5:0]     ppu_idx;
    wire [N*8-1:0] ppu_data;

    npu_ppu #(.N(N), .AW(6)) u_ppu (
        .clk(clk), .rst_n(dp_rst_n),
        .in_valid(acc_valid), .in_idx(acc_idx), .in_data(acc_data),
        .bias(bias), .qscale(qscale), .qshift(qshift), .relu_en(relu_en),
        .out_valid(ppu_valid), .out_idx(ppu_idx), .out_data(ppu_data));

    // ---------------- output stream ----------------
    // results of a job leave the PPU in order 0..B-1, so index B-1 is the job's last one (TLAST)
    // B = 64 works through 6-bit wraparound: job_b[5:0] = 0, and 0 - 1 = 63 = the last index
    wire job_last_result = (ppu_idx == job_b[5:0] - 6'd1);

    npu_stream_out #(.DEPTH(DEPTH), .AW(6)) u_stream_out (
        .clk(clk), .rst_n(dp_rst_n),
        .in_valid(ppu_valid), .in_data(ppu_data), .in_last(job_last_result), .in_ready(),
        .count(out_count), .overflow(overflow),
        .m_axis_tdata(m_axis_tdata), .m_axis_tvalid(m_axis_tvalid),
        .m_axis_tready(m_axis_tready), .m_axis_tlast(m_axis_tlast));

endmodule
