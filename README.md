# ECE 520/L – Final Project: Mini-NPU

**Author: Charbel Abou Afech**

## Overview

A small neural network accelerator (mini-NPU) on the Zybo Z7-10. It is a 4x4 INT8 systolic array in Verilog, placed in the programmable logic next to the Zynq ARM. The ARM runs PetaLinux and sends the work to the mini-NPU through an AXI DMA.

It runs two MNIST digit classifiers, trained in PyTorch and quantized to INT8:

- **MLP:** 784 → 64 → 32 → 10. 96.94 % accuracy, 4.98x faster than the ARM alone.
- **CNN:** 3x3 convolution with 16 filters, max pool, 2704 → 64 → 10. 98.39 % accuracy, 1.93x faster.

Every output of every layer on the board matches a Python golden model bit for bit.

## Design Summary

### Mini-NPU

The RTL is in src/: 10 Verilog modules, connected by mini_npu_top.

| Module | Job |
|---|---|
| npu_stream_in | Receives the input stream from the DMA, with a skid buffer so no data is lost |
| npu_fsm | Runs a job: loads the weights, sends the inputs, waits for room, pulses DONE, flags bad settings |
| npu_skew | Delays lane i by i clocks into the array, and lines the results up again on the way out |
| npu_systolic_array, npu_pe | 4x4 grid of PEs. Each PE keeps one INT8 weight and adds its product to the 32-bit sum from above |
| npu_accum | Adds the sums of all K-blocks in block RAM, one row per input vector (up to 64) |
| npu_ppu | Turns each sum into INT8: y = clamp(ReLU(((acc + bias) x M + 2^(S-1)) >> S)), done in 50 bits |
| npu_stream_out | 64-beat output FIFO back to the DMA, with TLAST on the last result |
| npu_regs | AXI4-Lite registers |

One job computes 4 outputs of a layer for up to 64 input vectors. The inputs go in 4 at a time (K-blocks), so a 784-input layer has 196 K-blocks. A layer with more outputs is split into several jobs.

### Register Map

Base address 0x40000000.

| Offset | Register | Bits |
|---|---|---|
| 0x00 | CTRL | [0] START, [1] ACC_CLEAR, [2] ACC_LAST, [3] RELU_EN, [4] SOFT_RESET |
| 0x04 | STATUS | [0] BUSY, [1] DONE, [2] OVERFLOW, [3] IN_ERR, [4] CFG_ERR, [14:8] OUT_COUNT |
| 0x08 | DIM_B | Input vectors per job (1 to 64) |
| 0x0C | DIM_K | K-blocks (K / 4, so 784 inputs is 196) |
| 0x10 | QUANT_SCALE | M (16 bits) |
| 0x14 | QUANT_SHIFT | S (6 bits, above 50 acts as 50) |
| 0x18 | IRQ_EN | [0] interrupt enable |
| 0x1C | CYCLES | Clock cycles of the last job (read only) |
| 0x20 to 0x2C | BIAS0 to BIAS3 | 32-bit bias for each output |
| 0x30 | ID | 0x4E505501 (read only) |

START and SOFT_RESET are one-clock pulses. DONE, IN_ERR and CFG_ERR clear on write 1. Settings are ignored while BUSY. A normal job writes CTRL = 0x7, or 0xF with ReLU.

### Data Stream

For each K-block: 4 weight beats (row 3 first), then one beat per input vector. A beat is 32 bits holding 4 INT8 values, byte j for lane j. TLAST marks the last beat of the job. The output has one beat per input vector with its 4 results.

### Block Design and Linux

The block design has the Zynq PS, an AXI DMA, the mini-NPU, two AXI GPIOs and an interrupt concat, all on one 100 MHz clock. The ARM reaches the registers through GP0, and the DMA reaches DDR through HP0.

PetaLinux 2023.1 runs on the ARM. petalinux/system-user.dtsi makes the mini-NPU, DMA and GPIOs available as /dev/uioN devices and reserves 16 MB of DDR at 0x3F000000 for the DMA buffers.

## Design Decisions

A 4x4 systolic array fits next to the DMA (35 % of the LUTs, 8 of 80 DSPs), can be fully verified, and still does 16 multiply-adds per clock; data only moves between neighbouring PEs, so it meets 100 MHz easily. The weights stay in the array for a whole K-block and are reused for up to 64 input vectors. Values are INT8 with 32-bit sums, which keeps the multipliers small, fits 4 values in each 32-bit beat, and loses no accuracy (MLP 96.94 % vs 96.88 % float, CNN 98.39 % vs 98.40 %), and a 16-bit multiply and a shift (M / 2^S) rescale the sums without floating point. Every job has a fixed cost, so the mini-NPU is slower than the ARM below 4 vectors per job and fastest at the maximum of 64. Data moves through an AXI DMA over AXI4-Stream at up to 400 MB/s (399 MB/s measured in a loopback test).

The driver runs in user space through UIO (sw/common/npu.h), which is easier to write and debug than a kernel driver. The DMA buffer is reserved and uncached, so it is contiguous and needs no cache flushing, but the ARM writes it slowly; the software therefore rewrites only the weights after the first job of a layer and builds the first stream in normal memory before copying it in with memcpy, which took the MLP from 1.18x to 4.98x. The programs poll DONE instead of using the interrupt, because the jobs are short and Linux needs about 31 us per interrupt; the interrupt itself works and is tested by npu_test. Finally, the Python golden model does the exact integer math of the hardware, so every output on the board can be compared bit for bit.

## Quantization

python/mlp_quantize.py and python/cnn_quantize.py convert the trained models to INT8 and run the golden model. Inputs are scaled to 0–127, each layer's weights use one scale, biases become 32-bit integers, and each layer's rescale becomes M / 2^S. The last layer is padded from 10 to 12 outputs to make 3 jobs of 4. The scripts also write the weights, test images and golden outputs for the board programs.

For the CNN, each 3x3 patch becomes one input vector of 9 values padded to 12 (im2col), so the convolution is a matrix multiply. im2col and max pooling run on the ARM.

## Software

- **sw/npu_test:** runs one job and checks the results, interrupt, status flags, DMA and TLAST.
- **sw/mlp/mlp_npu.c:** runs the MLP on the ARM and then on the mini-NPU, checks every output of every layer, and prints the times and a confusion matrix.
- **sw/cnn/cnn_npu.c:** the same for the CNN.

## Scripts

scripts/create.tcl creates the Vivado project and rebuilds the block design from scripts/bd.tcl. scripts/simulate.tcl runs the testbenches from the Vivado Tcl console:

```
source scripts/simulate.tcl                          (tb_mini_npu_top)
set argv tb_npu_ppu; source scripts/simulate.tcl     (one testbench)
set argv all; source scripts/simulate.tcl            (all 10)
```

Each testbench writes PASS or FAIL to results_<tb>.txt in sim/.

## Verification and Results

1. **RTL:** 10 self-checking testbenches with 10,971 checks, all PASS. 35 copies of the RTL, each with one planted bug, were all caught.
2. **Golden models:** INT8 MLP 96.94 %, INT8 CNN 98.39 %.
3. **RTL with real data:** one job exported from Python matched all 64 results in simulation.
4. **Board:** npu_test, mlp_npu and cnn_npu all PASS, with every checked output matching the golden model.

| All 10000 test images | Accuracy | ARM only | Mini-NPU | Speedup |
|---|---|---|---|---|
| MLP | 96.94 % | 3.77 s | 0.76 s | 4.98x |
| CNN | 98.39 % | 29.50 s | 15.27 s | 1.93x |

- The ARM time changes a little between runs, so the MLP speedup is 4.85x to 4.98x, and the CNN 1.93x to 1.98x.
- The mini-NPU computes for only 0.39 s of the MLP's 0.76 s. The rest is writing the streams and starting the jobs.
- The CNN's convolution jobs are small (3 K-blocks), so the fixed cost per job takes a bigger share.
- The MLP's most common mistake is a 4 read as a 9 (18 times).

Timing is met at 100 MHz with +1.072 ns of slack. The design uses 6200 of 17600 LUTs (35 %), 5809 flip-flops, 5 of 60 block RAMs and 8 of 80 DSPs. The mini-NPU alone uses 3060 LUTs, 1888 flip-flops, 2 block RAMs and 8 DSPs.

### Screenshots

Block design:

![Block design](images/block_design.png)

Timing and utilization:

![Design timing summary](images/timing_summary.png)

![Utilization by block](images/utilization.png)

tb_mini_npu_top in the Vivado Tcl console:

![tb_mini_npu_top results](images/tb_mini_npu_top.png)

mlp_npu on the board:

![mlp_npu output on the board](images/mlp_npu_board.png)

cnn_npu on the board:

![cnn_npu output on the board](images/cnn_npu_board.png)

## How to Use

The files in prebuilt/ are ready to use. You need the Zybo Z7-10, a FAT32 microSD card, a micro-USB cable and a serial terminal such as PuTTY.

1. Copy everything inside prebuilt/sd_card/ to the SD card.
2. Set jumper JP5 to SD and connect the micro-USB cable to PROG/UART.
3. Open the terminal at 115200 baud and turn the board on. Linux boots in about 20 seconds.
4. Log in as petalinux (the first login asks for a new password).
5. Copy a program to /tmp and run it (shown for the MLP; use cnn or npu_test the same way):

```
sudo cp -r /run/media/mmcblk0p1/mlp /tmp/ && sudo chown -R $USER /tmp/mlp && cd /tmp/mlp
chmod +x mlp_npu
sudo ./mlp_npu
```

| Command | What it does |
|---|---|
| sudo ./mlp_npu | All 10000 images on the ARM and then the mini-NPU, with accuracy, speedup and PASS |
| sudo ./mlp_npu -demo | Interactive demo, one image at a time |
| sudo ./mlp_npu -images N | Only the first N images |
| sudo ./cnn_npu | The same for the CNN (about 45 seconds) |
| sudo ./npu_test | One job, the smallest end-to-end test |

In the demo, the answer also shows in binary on the 4 LEDs. BTN0 is next image, BTN1 previous, BTN2 the next image of the digit set on the switches (all switches on: the next wrong one), and BTN3 quits.

Run sudo poweroff before turning the board off.

## Rebuilding from the Sources

- **Vivado 2023.1** with the Digilent Zybo Z7-10 board files: run vivado -mode batch -source scripts/create.tcl, then Generate Bitstream and Export Hardware (with bitstream) for the .xsa.
- **PetaLinux 2023.1:** create a zynq template project, import the .xsa, copy petalinux/system-user.dtsi into project-spec/meta-user/recipes-bsp/device-tree/files/, then build and package:

```
petalinux-create -t project --template zynq -n mini_npu_linux
petalinux-config --get-hw-description=<folder with the .xsa> --silentconfig
petalinux-build
petalinux-package --boot --fsbl --fpga --u-boot --force
```

- **Python:** a venv in python/venv with PyTorch, torchvision and NumPy. mlp_train.py and cnn_train.py download MNIST and train the models; mlp_quantize.py and cnn_quantize.py make the INT8 models and the board files. The trained weights (mlp_float.pt, cnn_float.pt) are included, so training is only needed to change the models.

## Repository Layout

| Folder | Contents |
|---|---|
| src/ | Mini-NPU RTL |
| sim/ | Testbenches |
| scripts/ | Vivado project, block design and simulation scripts |
| python/ | Models, training, quantization and golden models |
| sw/ | Board programs and the shared driver (common/npu.h) |
| petalinux/ | Device tree |
| prebuilt/ | SD card files, bitstream and .xsa |
| images/ | Screenshots |

## Known Issues or Limitations

- The ARM still spends about half the time writing streams into the uncached buffer and starting jobs. Using the second ARM core to prepare the next job, or queueing jobs, would help.
- The CNN's convolution jobs are small, so its speedup is lower than the MLP's. Doing im2col in hardware or allowing bigger jobs would help.
- With one image per job (as in the demo) the mini-NPU is slower than the ARM.

## References

- Course lecture materials for ECE 520/L.
- AMD/Xilinx PG021 AXI DMA LogiCORE IP Product Guide.
- AMD/Xilinx UG585 Zynq-7000 SoC Technical Reference Manual.
- AMD/Xilinx UG1144 PetaLinux Tools Documentation Reference Guide.
- Digilent Zybo Z7 Reference Manual.
