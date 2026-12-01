`timescale 1ns / 1ps

// npu_stream_in.v - AXI4-Stream input from the DMA (MM2S) into the NPU
//
// A beat (32 bits) is 4 INT8 values, byte j = lane j. A beat moves only on a clock edge where
// VALID = 1 and READY = 1 - on the DMA side (s_axis_*) and on the inside (out_*).
//
// How it works - a "skid buffer" with two registers:
//   main : the beat shown on out_data right now
//   skid : one extra beat, caught when the inside said "wait" just after we accepted it
// s_axis_tready comes straight from a flip-flop (skid empty), so there is no long logic path back
// to the DMA, and it still moves one beat every clock when nobody waits.

module npu_stream_in (
    input  wire        clk,
    input  wire        rst_n,
    input  wire [31:0] s_axis_tdata,
    input  wire        s_axis_tvalid,
    output wire        s_axis_tready,
    input  wire        s_axis_tlast,
    output wire        out_valid,
    input  wire        out_ready,
    output wire [31:0] out_data,
    output wire        out_last
);

    reg        main_valid, skid_valid;
    reg [32:0] main_beat,  skid_beat;    // {last, data}

    assign s_axis_tready = !skid_valid;
    assign out_valid     = main_valid;
    assign {out_last, out_data} = main_beat;

    wire beat_in   = s_axis_tvalid && s_axis_tready;
    wire main_free = !main_valid || out_ready;          // main is empty or being read this edge

    always @(posedge clk) begin
        if (!rst_n) begin
            main_valid <= 1'b0;  main_beat <= 33'd0;
            skid_valid <= 1'b0;  skid_beat <= 33'd0;
        end else if (main_free) begin
            if (skid_valid) begin                       // first the waiting beat (no new input now)
                main_valid <= 1'b1;
                main_beat  <= skid_beat;
                skid_valid <= 1'b0;
            end else begin                              // otherwise the new beat, if any
                main_valid <= beat_in;
                if (beat_in) main_beat <= {s_axis_tlast, s_axis_tdata};
            end
        end else if (beat_in) begin                     // main is stuck: park the new beat
            skid_valid <= 1'b1;
            skid_beat  <= {s_axis_tlast, s_axis_tdata};
        end
    end

endmodule
