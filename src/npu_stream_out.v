`timescale 1ns / 1ps

// npu_stream_out.v - results from the PPU -> FIFO -> AXI4-Stream output to the DMA (S2MM)
//
// How it works:
//   - the PPU cannot pause, the DMA may say "wait" any time, so results wait in a FIFO
//     (DEPTH beats, first-word-fall-through: the oldest beat is always on m_axis_tdata)
//   - in_last marks a job's last result; it is stored next to the data, so every beat keeps its own
//     TLAST even when an older job with a different size is still in the FIFO
//   - the FSM only starts a group when DEPTH - count >= B, so the FIFO never overflows; if a beat
//     still arrives while full it is dropped and the sticky "overflow" flag is set (shown in STATUS)
// Byte j of a beat = lane j.

module npu_stream_out #(
    parameter DEPTH = 64,
    parameter AW    = 6                  // log2(DEPTH)
)(
    input  wire          clk,
    input  wire          rst_n,
    input  wire          in_valid,
    input  wire [31:0]   in_data,
    input  wire          in_last,
    output wire          in_ready,       // 0 = full
    output wire [AW:0]   count,          // beats waiting (0 .. DEPTH)
    output reg           overflow,
    output wire [31:0]   m_axis_tdata,
    output wire          m_axis_tvalid,
    input  wire          m_axis_tready,
    output wire          m_axis_tlast
);

    reg [32:0]   fifo [0:DEPTH-1];       // {last, data}
    reg [AW-1:0] wr_ptr, rd_ptr;
    reg [AW:0]   used;

    wire full  = (used == DEPTH);
    wire write = in_valid && !full;
    wire read  = m_axis_tvalid && m_axis_tready;

    assign in_ready      = !full;
    assign count         = used;
    assign m_axis_tvalid = (used != 0);
    assign {m_axis_tlast, m_axis_tdata} = fifo[rd_ptr];

    always @(posedge clk) begin
        if (write) fifo[wr_ptr] <= {in_last, in_data};
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            wr_ptr   <= {AW{1'b0}};
            rd_ptr   <= {AW{1'b0}};
            used     <= {(AW+1){1'b0}};
            overflow <= 1'b0;
        end else begin
            if (write) wr_ptr <= wr_ptr + 1'b1;
            if (read)  rd_ptr <= rd_ptr + 1'b1;
            if (write && !read)      used <= used + 1'b1;
            else if (read && !write) used <= used - 1'b1;
            if (in_valid && full) overflow <= 1'b1;
        end
    end

endmodule
