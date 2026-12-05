# ECE 520/L – Final Project: Mini-NPU

**Author: Charbel Abou Afech**

## Overview

This project is a small neural network accelerator (mini-NPU) on the Zybo Z7-10. It is a 4x4 INT8 systolic array written in Verilog, placed in the programmable logic next to the Zynq ARM processor. The ARM runs PetaLinux and sends the work to the mini-NPU through an AXI DMA. The mini-NPU runs two MNIST digit classifiers that were trained in PyTorch and quantized to INT8: an MLP (784 inputs, two hidden layers of 64 and 32 neurons, and 10 outputs) and a small CNN (one 3x3 convolution layer with 16 filters, max pooling, and two fully connected layers). Both run on the same hardware.

Every output of every layer on the board was checked against a Python golden model, and all of them match bit for bit. On all 10000 MNIST test images, the MLP gets 96.94 % accuracy and runs 4.98 times faster on the mini-NPU than on the ARM alone. The CNN gets 98.39 % and runs 1.93 times faster.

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

## Why? (Design Decisions)

**A 4x4 systolic array.** It is small enough to fit in the Zybo Z7-10 next to the DMA and the interconnects (the whole design uses 35 % of the LUTs and 8 of the 80 DSPs) and to verify completely, but still does 16 multiply-adds per clock. A systolic array only passes data between neighboring PEs, so the wires stay short and it meets timing at 100 MHz.

**Weight stationary.** The 4x4 weights are loaded once per K-block and then used for up to 64 input vectors, so most of the stream is input data and not weights. In the MLP's first layer one job sends 784 weight beats and 12544 input beats.

**INT8 inputs and weights, INT32 sums.** 8-bit multipliers are small and 4 values fit in one 32-bit beat, so the DMA moves 4 numbers per clock. The accuracy did not drop (MLP 96.94 % INT8 vs 96.88 % float, CNN 98.39 % vs 98.40 %). A 32-bit sum cannot overflow: the largest possible sum, 2704 x 127 x 127 in the CNN, is about 44 million.

**Rescaling with M / 2^S.** Turning a 32-bit sum back into INT8 needs a multiply by a small fraction. A 16-bit integer multiply followed by a shift does this without floating point or division, and matched the exact fraction to 7 digits for every layer. The post-processing does it in 50 bits so it can never overflow.

**An accumulator in block RAM.** The array only takes 4 inputs at a time, so the accumulator adds the K-blocks together. This lets the same small array run a layer with any number of inputs (784 for the MLP, 2704 for the CNN).

**Up to 64 vectors per job.** Every job has a fixed cost (registers, DMA, waiting). The table of images per job (Verification and Results) shows that the mini-NPU is slower than the ARM below 4 images per job, and that the gain gets smaller near 64 (4.14x at 32, 4.68x at 64). 64 rows also fit well in the accumulator's block RAM and the output FIFO.

**Outputs padded to a multiple of 4.** One job always makes 4 outputs, so the 10 digit scores are padded to 12 with zero weights, and the 2 extra scores are ignored.

**AXI DMA with AXI4-Stream.** One 32-bit beat per clock at 100 MHz is 400 MB/s, and the loopback test measured 399 MB/s. Writing the data through the AXI4-Lite registers would need one bus transaction for every 32-bit word.

**Custom AXI4-Lite registers.** START has to be a one-clock pulse, DONE, IN_ERR and CFG_ERR are cleared by writing 1, STATUS, CYCLES and ID are read-only, and the settings must not change while a job runs. A plain register block does not do these, so npu_regs was written for them.

**UIO instead of a kernel driver.** generic-uio gives a program the registers, the DMA and the buffer as /dev/uioN, and the interrupt through read(). The whole driver is in user space, where it is easier to write and to debug.

**A reserved, uncached 16 MB buffer.** The DMA needs physically contiguous memory, and the reserved region also needs no cache flushing. The cost is that the ARM writes to it slowly, so the software was changed to write as little as possible into it.

**Writing less into the DMA buffer.** Every job's stream has two parts: the input vectors, which are the same for all the jobs of a layer, and the weights, which are different for each job. Three versions were measured on the MLP:

| Version | What the ARM writes before each job | Speedup vs ARM |
|---|---|---|
| First | Everything: the inputs and the weights. The same inputs are written again for every job (16 times in the first layer). | 1.18x |
| Second | Everything for the first job of a layer, then only the weights. The inputs are already in the buffer. | 4.66x |
| Final | Like the second, but the first job's full stream is built in normal (fast) memory and copied into the buffer with memcpy, several words at a time. | 4.98x |

Double buffering was also tried: the ARM writes the next job into a second buffer while the mini-NPU runs the current one. It was not faster. It hides the writing of the weights, but the inputs then have to be written into both buffers, and in the first layer of the MLP these are the same number of words (12544 each for 64 images), so the two cancel out. The final version is the one in the programs.

**Polling instead of the interrupt.** General NPUs usually wait for an interrupt when a job is done, because their jobs are long (a whole layer or network) and the CPU can do other work or save power in the meantime. This mini-NPU is small (4x4), so a network becomes thousands of short jobs (most under 150 us), and the program has nothing else to do while it waits. Linux needs about 31 us to handle an interrupt, which would be lost on every job (about 0.13 s over the MLP's 4239 jobs), so the programs poll the DONE bit in the STATUS register instead. The interrupt itself works and is checked by npu_test.

**One clock, 100 MHz.** The fabric clock from the Zynq is used for everything, so there is no clock crossing. Timing is met with +1.07 ns to spare.

**A golden model in Python.** The golden model does exactly the integer math of the hardware (in 64 bits), so every output on the board can be compared bit for bit, not just the accuracy. A mismatch means a bug, not a rounding difference.

**Self-checking testbenches and planted bugs.** Every testbench prints PASS or FAIL on its own, so all 10 can be run again after any change. The 35 copies of the RTL with one bug each show that the testbenches can find bugs, not just that they pass.

**An MLP first, then a CNN.** An MLP is only matrix multiplication, which is what the array does, so it was the first test. The CNN then shows that the same hardware handles a convolution through im2col, with better accuracy. im2col and max pooling stay on the ARM, so the hardware did not change.

**Prebuilt files.** The SD card files, bitstream and .xsa are in the repository so the demo runs without installing Vivado or PetaLinux.

## DMA Loopback Test

Before the mini-NPU was added, the DMA path was tested on its own. The first block design had an AXI4-Stream Data FIFO in the place where the mini-NPU is now, so the DMA sent data from DDR through the FIFO and straight back to DDR (MM2S -> FIFO -> S2MM).

A bare-metal program in Vitis filled a buffer with a pattern, flushed the cache, started the receive channel and then the send channel, and compared the data that came back. It also printed the transfer speed and showed PASS or FAIL on the LEDs.

The same test was then done from PetaLinux. The DMA registers and the 16 MB reserved buffer were opened as /dev/uioN devices, and 1 MB was sent through the FIFO and back. All the data matched, at 399 MB/s. This checked the DMA, the reserved memory and the device tree before the FIFO was replaced by the mini-NPU, and the same DMA code was used in the board programs.

## Quantization and Golden Model

### MLP

The model is in python/mlp_model.py and was trained with python/mlp_train.py for 5 epochs. The float model gets 96.88 %.

python/mlp_quantize.py converts the model to INT8. The pixels (0 to 1) are multiplied by 127. The weights of each layer use one scale so the largest weight becomes 127. The scale of each layer's output comes from the largest output on 5000 training images. The biases become 32-bit integers, and the rescaling of each layer becomes M / 2^S with a 16-bit M. The last layer has 10 outputs, so it was padded to 12 with zero weights to make 3 jobs of 4.

The golden model in mlp_quantize.py runs the network with the exact integer math of the hardware. It gets 96.94 % on the 10000 test images. mlp_quantize.py also writes the files used on the board: one test job for sw/npu_test/, and the weights, test images and golden outputs for sw/mlp/.

### CNN

The CNN is in python/cnn_model.py and was trained with python/cnn_train.py for 8 epochs. It has a 3x3 convolution with 16 filters and ReLU (28x28 -> 26x26x16), a 2x2 max pool (13x13x16 = 2704 values), a fully connected layer from 2704 to 64 with ReLU, and a last layer from 64 to 10. The float model gets 98.40 %.

The mini-NPU only does matrix multiplication, so the convolution is turned into one (im2col). Every 3x3 patch of the image becomes one input vector of 9 values, padded to 12 so it is 3 K-blocks, and the 16 filters are the 16 outputs (4 jobs). One image has 676 patches. Max pooling is done on the ARM. The fully connected layers are the same kind of job as in the MLP.

python/cnn_quantize.py uses the same INT8 rules as the MLP. Max pooling keeps the scale of the convolution, so the first fully connected layer uses it as its input scale. The golden model gets 98.39 % and agrees with the float model on 99.91 % of the test images. It writes the weights, test images and golden outputs for sw/cnn/.

## Software

sw/npu_test/npu_test.c runs one job on the board: the first 4 outputs of layer 1 for 64 test images. It checks the results, the interrupt, the status flags, the DMA and the TLAST position.

sw/mlp/mlp_npu.c runs the MLP on all 10000 test images, first on the ARM alone and then on the mini-NPU, and checks every output of every layer against the golden model. It also prints a confusion matrix (which digits get mistaken for which). For each job the ARM writes the stream into the DMA buffer, sets the registers and START, and starts the DMA.

sw/cnn/cnn_npu.c does the same for the CNN. It makes the patches (im2col) and does the max pooling on the ARM, and runs the convolution and the fully connected layers on the mini-NPU. It checks the pooled outputs of the first 1000 images, every output of the fully connected layers, and the accuracy.

The code that talks to the hardware is in sw/common/npu.h and is shared by both programs. The programs find the devices by name, so the /dev/uioN numbers do not matter.

The DMA buffer is uncached, so writing to it is slow. After the first job of a layer only the weights are rewritten, and the first job's full stream is copied in with memcpy. Why, and the versions that were measured, are in Why? (Writing less into the DMA buffer).

Options of mlp_npu (how and why each one is used is in How to Use):

| Option | What it does |
|---|---|
| -demo | Interactive demo |
| -images N | Number of test images (default 10000) |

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
2. Golden models: the INT8 MLP gets 96.94 % and agrees with the float model on 99.75 % of the test images. The INT8 CNN gets 98.39 % and agrees on 99.91 %.
3. Python and hardware together: one real job exported by mlp_quantize.py was run through the RTL in simulation, and all 64 results matched the golden model.
4. Board: npu_test passed with all 64 results matching. mlp_npu and cnn_npu passed on all 10000 test images, with every checked output matching the golden model on both the mini-NPU and the ARM.

The MLP on the board for all 10000 test images:

| | Accuracy | Time | Per Image |
|---|---|---|---|
| ARM only | 96.94 % | 3.77 s | 377 us |
| Mini-NPU | 96.94 % | 0.76 s | 76 us |
| Mini-NPU computation only (CYCLES) | | 0.39 s | |

The mini-NPU is 4.98 times faster than the ARM for the whole run, and 9.7 times faster for the computation alone. The rest of the mini-NPU time is the ARM writing the streams into the DMA buffer (0.29 s) and the DMA and register accesses. The ARM time changes a little from one run to the next (3.66 to 3.77 s), so the speedup of the same program is between 4.85x and 4.98x.

The most common mistake of the MLP is a 4 read as a 9 (18 times). The accuracy per digit goes from 95.5 % (8) to 98.9 % (0).

The speed depends on how many images are in each job. This was measured during development, with all 10000 images and every run bit-exact:

| Images per job | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| Speedup vs ARM | 0.27x | 0.53x | 1.00x | 1.80x | 3.03x | 4.14x | 4.68x |

Every job has a fixed cost (registers, starting the DMA, waiting), so with fewer than 4 images per job the mini-NPU is slower than the ARM. With 64 images the cost is shared and the computation takes over. All of these runs were bit-exact.

The CNN on the board for all 10000 test images:

| | Accuracy | Total | Convolution | Max Pool | Fully Connected |
|---|---|---|---|---|---|
| ARM only | 98.39 % | 29.50 s | 24.46 s | 0.81 s | 4.22 s |
| Mini-NPU | 98.39 % | 15.27 s | 12.14 s | 0.82 s (ARM) | 2.29 s |
| Speedup | | 1.93x | 2.01x | | 1.84x |

The CNN uses 425483 mini-NPU jobs. Most of them are convolution jobs with only 3 K-blocks, so the fixed cost of each job is a big part of the time, the same effect as in the table above. The mini-NPU computes for 2.8 s of the 15.27 s.

Comparing the two networks: the MLP gives the bigger speedup (4.98x, large jobs) and the CNN gives the better accuracy (98.39 %), and both run on the same hardware.

The design meets timing at 100 MHz with a worst negative slack of +1.07 ns. The whole design uses 6200 of the 17600 LUTs (35 %), 5809 flip-flops, 5 of the 60 block RAMs and 8 of the 80 DSPs. The mini-NPU alone uses 3060 LUTs, 1888 flip-flops, 2 block RAMs and 8 DSPs. The next biggest block is the AXI DMA, with 1726 LUTs.

### Screenshots

The block design in Vivado:

![Block design](images/block_design.png)

Timing and utilization of the implemented design:

![Design timing summary](images/timing_summary.png)

![Utilization by block](images/utilization.png)

The output of tb_mini_npu_top in the Vivado Tcl console:

![tb_mini_npu_top results](images/tb_mini_npu_top.png)

<!-- Add the testbench results (simulate.tcl with set argv all) here -->

<!-- Add the mlp_quantize.py and cnn_quantize.py outputs here -->

<!-- Add the npu_test output from the board here -->

<!-- Add the mlp_npu output from the board here -->

<!-- Add the speed vs images per job output here -->

<!-- Add the cnn_npu output from the board here -->

<!-- Add a screen of the mlp_npu -demo here -->

## How to Use

### Setting Up the Board

The files in prebuilt/ are ready to use, so no tools have to be installed. The board needs the Zybo Z7-10, a microSD card formatted as FAT32, a micro-USB cable and a serial terminal like PuTTY.

1. Copy everything inside prebuilt/sd_card/ to the SD card: BOOT.BIN, image.ub, boot.scr and the mlp, cnn and npu_test folders.
2. Put the SD card in the Zybo, set jumper JP5 to SD, and connect the micro-USB cable to the PROG/UART port.
3. Open the serial terminal on the Zybo's COM port at 115200 baud with no flow control, then turn the board on. The green DONE LED turns on when the FPGA is programmed, and Linux takes about 20 seconds to boot.
4. Log in as petalinux. The first login asks for a new password.

Each program is first copied from the SD card to /tmp, which is in the board's memory. The SD card can only be read by root, so the copy uses sudo, and chown makes the copy belong to the petalinux user. The programs need sudo to run because they open the /dev/uioN devices. Type or paste one line at a time.

```
sudo cp -r /run/media/mmcblk0p1/mlp /tmp/ && sudo chown -R $USER /tmp/mlp && cd /tmp/mlp
chmod +x mlp_npu
```

```
sudo cp -r /run/media/mmcblk0p1/cnn /tmp/ && sudo chown -R $USER /tmp/cnn && cd /tmp/cnn
chmod +x cnn_npu
```

```
sudo cp -r /run/media/mmcblk0p1/npu_test /tmp/ && sudo chown -R $USER /tmp/npu_test && cd /tmp/npu_test
chmod +x npu_test
```

Run sudo poweroff before turning the board off, so the SD card is not damaged.

### Commands

The MLP program, from /tmp/mlp:

| Command | What it shows | Why it is used |
|---|---|---|
| sudo ./mlp_npu | All 10000 test images on the ARM and then on the mini-NPU: accuracy, mismatches per layer (0), times, speedup, confusion matrix, PASS | The main result: the mini-NPU gives the same answers as the golden model and the ARM, and is 4.98 times faster |
| sudo ./mlp_npu -demo | The interactive demo (below) | Shows the network working one image at a time, with the answer on the LEDs |
| sudo ./mlp_npu -images 640 | Only the first 640 images | A quick check that takes about a second |

An unknown option prints the list of options.

The CNN program, from /tmp/cnn:

| Command | What it shows | Why it is used |
|---|---|---|
| sudo ./cnn_npu | All 10000 test images on the ARM and then on the mini-NPU, with the time of the convolution, the max pooling and the fully connected layers (about 45 seconds) | Shows that the same hardware also runs a CNN, bit-exact, at 98.39 % and 1.93 times faster |
| sudo ./cnn_npu -images 1000 | Only the first 1000 images (about 5 seconds) | A quick check |

The single-job test, from /tmp/npu_test:

| Command | What it shows | Why it is used |
|---|---|---|
| sudo ./npu_test | One job (4 outputs of layer 1 for 64 images): the results, the interrupt, the status flags, the DMA and the TLAST position | The smallest end-to-end test. If this fails, the problem is in the hardware or Linux, not in the network |

### Interactive Demo

sudo ./mlp_npu -demo classifies one image at a time on the mini-NPU. It draws the digit with characters, shows the 10 scores as bars, prints the answer and the label, and shows the answer in binary on the 4 LEDs.

| Board | Keyboard | Action |
|---|---|---|
| BTN0 | n, space or Enter | Next image |
| BTN1 | p | Previous image |
| BTN2 | | Next image of the digit set on the 4 switches (binary 0 to 9) |
| BTN2 with all switches on | w | Next image the network gets wrong |
| | 0 to 9 | Next image of that digit |
| | r | A random image |
| BTN3 | q | Quit (the LEDs turn off) |

With one image per job the mini-NPU is slower than the ARM (see the table of images per job), so the demo shows the answers, and the full run shows the speed.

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

The Python scripts need a virtual environment in python/venv with PyTorch, torchvision and NumPy. mlp_train.py downloads MNIST into python/data/ and trains the MLP, and mlp_quantize.py makes the INT8 MLP and its board files. cnn_train.py and cnn_quantize.py do the same for the CNN. The trained weights are in mlp_float.pt and cnn_float.pt, so training is only needed to change the models.

## Repository Layout

| Folder | Contents |
|---|---|
| src/ | Mini-NPU RTL |
| sim/ | Testbenches |
| scripts/ | Vivado project, block design and simulation scripts |
| python/ | MLP and CNN models, training, quantization and golden models |
| sw/ | Board programs (mlp, cnn and npu_test) and the shared hardware code (common/npu.h) |
| petalinux/ | PetaLinux device tree |
| prebuilt/ | SD card files, bitstream and .xsa |
| images/ | Screenshots used in this README |

## Known Issues or Limitations

The ARM still spends a large part of the time writing streams into the uncached DMA buffer and starting the jobs. A larger array, or jobs that each do more work, would make the mini-NPU faster compared to the ARM.

The programs use only one of the ARM's two cores. To improve this, the second core could write the next job's stream into a second buffer while the mini-NPU runs the current job, so the writing and the computing happen at the same time. This could make the mini-NPU faster compared to the ARM, but it is not used in this project.

The CNN's convolution is split into many small jobs (3 K-blocks each), so its speedup (1.93x) is lower than the MLP's. Doing the im2col in hardware, or a larger convolution, would help.

With one image per job (as in the demo) the mini-NPU is slower than the ARM. It needs at least 4 images per job to be faster.

## References

Course lecture materials for ECE 520/L.

AMD/Xilinx PG021 AXI DMA LogiCORE IP Product Guide.

AMD/Xilinx UG585 Zynq-7000 SoC Technical Reference Manual.

AMD/Xilinx UG1144 PetaLinux Tools Documentation Reference Guide.

Digilent Zybo Z7 Reference Manual.
