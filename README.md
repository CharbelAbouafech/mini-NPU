# ECE 520/L – Final Project: Mini-NPU

**Author: Charbel Abou Afech**

## Overview

This project is a small neural network accelerator (mini-NPU) on the Zybo Z7-10. It is a 4x4 INT8 systolic array written in Verilog, placed in the programmable logic next to the Zynq ARM processor. The ARM runs PetaLinux and sends the work to the mini-NPU through an AXI DMA. The mini-NPU runs a small MNIST digit classifier (an MLP with 784 inputs, two hidden layers of 64 and 32 neurons, and 10 outputs) that was trained in PyTorch and quantized to INT8.

Every output of every layer on the board was checked against a Python golden model, and all of them match bit for bit. On all 10000 MNIST test images the mini-NPU gets 96.94 % accuracy and is 4.66 times faster than the same calculation on the ARM alone.

## Design Summary

### Mini-NPU

The mini-NPU is in src/ and has 10 Verilog modules. mini_npu_top connects them and has the AXI ports. The data goes through the modules in this order:

npu_stream_in receives the input stream from the DMA. It has a small skid buffer so no data is lost when the mini-NPU tells the DMA to wait.

npu_fsm controls a job. It loads the weights into the array, then sends the inputs, waits for room in the output FIFO, and pulses DONE at the end. It also checks the settings and the TLAST position and sets an error flag if something is wrong.

npu_skew delays the inputs so lane i enters the array i clocks later. A second npu_skew on the output removes that delay again, so the 4 results of one input vector come out together.

npu_systolic_array is a 4x4 grid of npu_pe. Each PE stores one INT8 weight, multiplies it with the INT8 input passing through, and adds the product to the 32-bit sum coming from the PE above. The weights stay in the PEs while the inputs flow through (weight stationary).

npu_accum adds the sums of all the K-blocks together. It uses block RAM with one row per input vector, so up to 64 vectors can be summed at the same time.

npu_ppu turns each finished sum into an INT8 result: y = clamp(ReLU(((acc + bias) x M + 2^(S-1)) >> S), -128, 127). M is QUANT_SCALE and S is QUANT_SHIFT. The calculation is done in 50 bits so it cannot overflow. ReLU can be turned on or off.

npu_stream_out is a 64-beat FIFO for the results, with TLAST on the last result of a job. It sends the results back to the DMA.

npu_regs has the AXI4-Lite registers that the ARM reads and writes.

One job computes 4 outputs of a layer for up to 64 input vectors. A layer with more outputs is split into several jobs, and K inputs are fed 4 at a time (K-blocks), so a layer with 784 inputs has 196 K-blocks.

### Register Map

Base address: 0x40000000

| Offset | Register | Bits |
|---|---|---|
| 0x00 | CTRL | [0] START, [1] ACC_CLEAR, [2] ACC_LAST, [3] RELU_EN, [4] SOFT_RESET |
| 0x04 | STATUS | [0] BUSY, [1] DONE, [2] OVERFLOW, [3] IN_ERR, [4] CFG_ERR, [14:8] OUT_COUNT |
| 0x08 | DIM_B | Number of input vectors B (1 to 64) |
| 0x0C | DIM_K | Number of K-blocks (K / 4, so 784 inputs is 196) |
| 0x10 | QUANT_SCALE | M (16 bits) |
| 0x14 | QUANT_SHIFT | S (6 bits, values above 50 act as 50) |
| 0x18 | IRQ_EN | [0] interrupt enable |
| 0x1C | CYCLES | Clock cycles of the last job (read only) |
| 0x20 to 0x2C | BIAS0 to BIAS3 | 32-bit bias for each of the 4 outputs |
| 0x30 | ID | 0x4E505501 (read only) |

START and SOFT_RESET are one-clock pulses. DONE, IN_ERR and CFG_ERR are cleared by writing 1 to them. The settings and START are ignored while BUSY is high. ACC_CLEAR and ACC_LAST reset to 0, so a normal job writes CTRL = 0x7, or 0xF with ReLU.

### Data Stream

For each K-block, the input stream has 4 weight beats followed by one beat per input vector. A beat is 32 bits with 4 INT8 values, and byte j goes to lane j. The weight beats are sent bottom row first (row 3, 2, 1, 0). TLAST is on the last beat of the job. The output stream has one beat per input vector with its 4 INT8 results, and TLAST on the last one.

### Block Design and Linux

The block design has the Zynq processing system, an AXI DMA, the mini-NPU, two AXI GPIOs and an interrupt concat block, all at 100 MHz. The ARM reaches the mini-NPU registers through GP0, the DMA reads and writes DDR through HP0, and the mini-NPU interrupt goes to IRQ_F2P bit 2.

PetaLinux 2023.1 runs on the ARM. The device tree changes are in petalinux/system-user.dtsi. They make the mini-NPU, the DMA and the GPIOs available to programs as /dev/uioN devices, and they reserve 16 MB of DDR at 0x3F000000 for the DMA buffers so Linux never uses that memory.

## DMA Loopback Test

Before the mini-NPU was added, the DMA path was tested on its own. The first block design had an AXI4-Stream Data FIFO in the place where the mini-NPU is now, so the DMA sent data from DDR through the FIFO and straight back to DDR (MM2S -> FIFO -> S2MM).

A bare-metal program in Vitis filled a buffer with a pattern, flushed the cache, started the receive channel and then the send channel, and compared the data that came back. It also printed the transfer speed and showed PASS or FAIL on the LEDs.

The same test was then done from PetaLinux. The DMA registers and the 16 MB reserved buffer were opened as /dev/uioN devices, and 1 MB was sent through the FIFO and back. All the data matched, at 399 MB/s. This checked the DMA, the reserved memory and the device tree before the FIFO was replaced by the mini-NPU, and the same DMA code was used in the board programs.

## Quantization and Golden Model

The model is in python/model.py and was trained with python/train.py for 5 epochs. The float model gets 96.88 %.

python/quantize.py converts the model to INT8. The pixels (0 to 1) are multiplied by 127. The weights of each layer use one scale so the largest weight becomes 127. The scale of each layer's output comes from the largest output on 5000 training images. The biases become 32-bit integers, and the rescaling of each layer becomes M / 2^S with a 16-bit M. The last layer has 10 outputs, so it was padded to 12 with zero weights to make 3 jobs of 4.

The golden model in quantize.py runs the network with the exact integer math of the hardware. It gets 96.94 % on the 10000 test images. quantize.py also writes the files used on the board: one test job for sw/npu_test/, and the weights, test images and golden outputs for sw/mnist/.

## Software

sw/npu_test/npu_test.c runs one job on the board: the first 4 outputs of layer 1 for 64 test images. It checks the results, the interrupt, the status flags, the DMA and the TLAST position.

sw/mnist/mnist_npu.c runs the whole network on all 10000 test images, first on the ARM alone and then on the mini-NPU, and checks every output of every layer against the golden model. For each job the ARM writes the stream into the DMA buffer, sets the registers and START, and starts the DMA. Both programs find the devices by name, so the /dev/uioN numbers do not matter.

The DMA buffer is uncached, so writing to it is slow. All the jobs of a layer use the same input vectors and only the weights change, so after the first job of a layer only the weight beats are rewritten. This made the whole run 3.9 times faster. The option -f runs the first version that rewrites the whole stream for every job.

## Scripts

scripts/create.tcl creates the Vivado project for the Zybo Z7-10, adds the RTL and the testbenches, and rebuilds the block design from scripts/bd.tcl. bd.tcl was exported from Vivado with write_bd_tcl.

scripts/simulate.tcl opens the project and runs the testbenches. It runs in the Vivado Tcl console from the repo folder:

```
source scripts/simulate.tcl                          (runs tb_mini_npu_top)
set argv tb_npu_ppu; source scripts/simulate.tcl     (runs one testbench)
set argv all; source scripts/simulate.tcl            (runs all 10)
```

Each testbench writes PASS or FAIL to results_<tb>.txt, and the script copies these files to sim/ and prints them.

## Verification and Results

The design was checked at four levels.

1. RTL: every module has a self-checking testbench in sim/, and tb_mini_npu_top checks the whole mini-NPU through its AXI ports. All 10 testbenches pass. They include random tests. To check the testbenches themselves, 35 copies of the RTL were made with one bug added on purpose in each, and every bug was caught by at least one testbench.
2. Golden model: the INT8 model in quantize.py gets 96.94 % and agrees with the float model on 99.75 % of the test images.
3. Python and hardware together: one real job exported by quantize.py was run through the RTL in simulation, and all 64 results matched the golden model.
4. Board: npu_test passed with all 64 results matching. mnist_npu passed on all 10000 test images, with every output of every layer matching the golden model on both the mini-NPU and the ARM.

The results on the board for all 10000 test images:

| | Accuracy | Time | Per Image |
|---|---|---|---|
| ARM only | 96.94 % | 3.76 s | 376 us |
| Mini-NPU | 96.94 % | 0.81 s | 81 us |
| Mini-NPU computation only (CYCLES) | | 0.39 s | |

The mini-NPU is 4.66 times faster than the ARM for the whole run, and 9.7 times faster for the computation alone. The rest of the mini-NPU time is the ARM writing the streams into the DMA buffer (0.34 s) and the DMA and register accesses. With the first version that rewrote the whole stream for every job, the mini-NPU was only 1.18 times faster.

The design meets timing at 100 MHz with a worst negative slack of +1.07 ns. The whole design uses 5793 LUTs (33 %), 5629 flip-flops, 5 block RAMs and 8 DSPs. The mini-NPU alone uses 3048 LUTs, 1888 flip-flops, 2 block RAMs and 8 DSPs.

### Screenshots

<!-- Add the block design screenshot here -->

<!-- Add the timing and utilization summary here -->

<!-- Add the testbench results (simulate.tcl with set argv all) here -->

<!-- Add the quantize.py output here -->

<!-- Add the npu_test output from the board here -->

<!-- Add the mnist_npu output from the board here -->

## How to Run the Demo

The files in prebuilt/ are ready to use, so no tools have to be installed. The demo needs the Zybo Z7-10, a microSD card formatted as FAT32, a micro-USB cable and a serial terminal like PuTTY.

1. Copy everything inside prebuilt/sd_card/ to the SD card: BOOT.BIN, image.ub, boot.scr and the mnist and npu_test folders.
2. Put the SD card in the Zybo, set jumper JP5 to SD, and connect the micro-USB cable to the PROG/UART port.
3. Open the serial terminal on the Zybo's COM port at 115200 baud with no flow control, then turn the board on. The green DONE LED turns on when the FPGA is programmed, and Linux takes about 20 seconds to boot.
4. Log in as petalinux. The first login asks for a new password.
5. Copy the demo to the board's memory and run it, one line at a time:

```
sudo cp -r /run/media/mmcblk0p1/mnist /tmp/ && sudo chown -R $USER /tmp/mnist && cd /tmp/mnist
chmod +x mnist_npu
sudo ./mnist_npu
```

The program prints the accuracy, the number of outputs that do not match the golden model (0 for every layer), the times and the speedup, and ends with PASS. The option -i waits for the mini-NPU interrupt instead of reading the STATUS register, -f runs the first version, and -n 640 uses fewer images.

The single-job test runs the same way from the npu_test folder:

```
sudo cp -r /run/media/mmcblk0p1/npu_test /tmp/ && sudo chown -R $USER /tmp/npu_test && cd /tmp/npu_test
chmod +x npu_test
sudo ./npu_test
```

Run sudo poweroff before turning the board off.

## Rebuilding from the Sources

The Vivado project needs Vivado 2023.1 and the Digilent board files for the Zybo Z7-10. It is created from the repo folder with vivado -mode batch -source scripts/create.tcl. After opening proj/mini_npu.xpr, Generate Bitstream and then File > Export > Export Hardware with the bitstream included give the .xsa.

The Linux image is built in an Ubuntu VM with PetaLinux 2023.1:

```
petalinux-create -t project --template zynq -n mini_npu_linux
petalinux-config --get-hw-description=<folder with the .xsa> --silentconfig
petalinux-build
petalinux-package --boot --fsbl --fpga --u-boot --force
```

Before petalinux-build, petalinux/system-user.dtsi goes into project-spec/meta-user/recipes-bsp/device-tree/files/ in the new project. The boot files end up in images/linux/.

The Python scripts need a virtual environment in python/venv with PyTorch, torchvision and NumPy. train.py downloads MNIST into python/data/ and trains the model, and quantize.py makes the INT8 model and all the board files.

## Repository Layout

| Folder | Contents |
|---|---|
| src/ | Mini-NPU RTL |
| sim/ | Testbenches |
| scripts/ | Vivado project, block design and simulation scripts |
| python/ | Model, training, quantization and golden model |
| sw/ | Board programs (mnist and npu_test) |
| petalinux/ | PetaLinux device tree |
| prebuilt/ | SD card files, bitstream and .xsa |

## Known Issues or Limitations

The ARM still spends a large part of the time writing streams into the uncached DMA buffer. Building the streams in cached memory first, or using a larger array, would make the mini-NPU faster compared to the ARM.

Waiting for the interrupt is slower than reading the STATUS register (about 31 us more per job), because the jobs are short and Linux takes time to handle the interrupt. Reading the STATUS register is the default.

## References

Course lecture materials for ECE 520/L.

AMD/Xilinx PG021 AXI DMA LogiCORE IP Product Guide.

AMD/Xilinx UG585 Zynq-7000 SoC Technical Reference Manual.

AMD/Xilinx UG1144 PetaLinux Tools Documentation Reference Guide.

Digilent Zybo Z7 Reference Manual.
