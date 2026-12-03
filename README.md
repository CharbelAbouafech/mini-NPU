# Mini-NPU

A custom INT8 systolic-array accelerator on the Zynq-7010 (Digilent Zybo Z7-10), controlled from Linux, verified
bit-exact against a software golden model, and benchmarked against the ARM Cortex-A9.

ECE 520/L System on Chip Design, Fall 2026

## Results

MNIST MLP (784 -> 64 -> 32 -> 10, INT8), all 10000 test images, on the board:

| | Accuracy | Outputs equal to the golden model | Time | Per image |
|---|---|---|---|---|
| ARM Cortex-A9 only (C, -O2) | 96.94 % | all 3 layers, every image | 3.76 s | 376 us |
| **Mini-NPU** | **96.94 %** | **all 3 layers, every image** | **0.81 s** | **81 us** |
| Mini-NPU compute alone (CYCLES register) | | | 0.39 s | |

- **4.66x faster than the ARM** for the whole run, 9.7x for the computation alone.
- INT8 accuracy 96.94 % vs 96.88 % for the float model.
- Where the NPU time goes: 0.39 s computing, 0.34 s for the ARM to prepare the data streams, the rest DMA and
  control. Writing only the changed weight words instead of the whole stream for every job made the run 3.9x
  faster (1.18x -> 4.66x).
- Hardware: 100 MHz, timing met (WNS +1.07 ns). Whole design 5793 LUT (33 %), 5629 FF, 5 BRAM, 8 DSP;
  the mini-NPU alone 3048 LUT, 1888 FF, 2 BRAM, 8 DSP.

## Architecture

```
ARM (Linux) --AXI4-Lite (GP0)--> mini-NPU registers (0x40000000)
DDR --AXI DMA MM2S--> s_axis --> mini-NPU --> m_axis --AXI DMA S2MM--> DDR
mini-NPU irq --> IRQ_F2P[2]

mini-NPU: stream in -> controller (FSM) -> input skew -> 4x4 systolic array (16 INT8 MACs) -> de-skew
          -> accumulator (block RAM, sums over K-blocks) -> post-processing (bias, x M, round, >> S, ReLU, INT8)
          -> 64-beat output FIFO -> stream out
```

- Weight-stationary 4x4 array: one job computes 4 outputs for up to 64 input vectors.
- A layer is split into jobs of 4 outputs; K is fed 4 inputs at a time (K-blocks), summed in the accumulator.
- Linux talks to the hardware through UIO (`/dev/uioN`): registers, DMA, a 16 MB reserved DMA buffer, and the
  NPU interrupt.
- Register map and the exact result rule: `src/README.md`.

## Verification

1. **RTL:** 10 self-checking testbenches, one per module plus the full system (Vivado xsim), all PASS. 35
   deliberately broken copies of the RTL are each caught by the testbenches.
2. **Golden model:** `python/quantize.py` runs the network with the exact integer math of the hardware.
3. **Python <-> hardware:** one real MNIST job from Python through the RTL in simulation: 64 of 64 results bit-exact.
4. **Board:** `npu_test` (one job, 64 of 64 bit-exact, interrupt, flags and TLAST checked) and `mnist_npu` (all
   10000 images, every output of every layer bit-exact, for both the NPU and the ARM).

## Run the demo

Everything needed is in `prebuilt/`; no tools have to be installed.

You need: the Zybo Z7-10, a microSD card (FAT32), a micro-USB cable, and a serial terminal (e.g. PuTTY).

1. Copy **everything inside `prebuilt/sd_card/`** to the SD card (the `BOOT.BIN`, `image.ub`, `boot.scr` files and
   the `mnist` and `npu_test` folders). Eject the card safely.
2. Put the card in the Zybo, set the boot jumper **JP5 to SD**, connect the micro-USB cable to the **PROG/UART** port.
3. Open the serial terminal: the Zybo's COM port, **115200** baud, flow control **none**. Power the board on.
   The green DONE LED lights up when the FPGA is programmed; Linux boots in about 20 s.
4. Log in as `petalinux` (the first login asks you to set a new password).
5. Copy the demo to RAM and run it, one line at a time:

```
sudo cp -r /run/media/mmcblk0p1/mnist /tmp/ && sudo chown -R $USER /tmp/mnist && cd /tmp/mnist
chmod +x mnist_npu
sudo ./mnist_npu
```

Expected (times vary a little):

```
MNIST 10000 test images, MLP 784-64-32-10 (INT8), golden accuracy 96.94 %
ARM : accuracy 96.94 %  mismatches L1 0 L2 0 L3 0  time 3.759 s (375.9 us/image)
NPU : accuracy 96.94 %  mismatches L1 0 L2 0 L3 0  time 0.807 s (80.7 us/image)  [polling, weights-only rewrite]
      4239 jobs: NPU compute (CYCLES) 0.387 s, stream building 0.343 s, jobs incl. DMA 0.411 s
speedup NPU vs ARM: 4.66x total, 9.72x compute only
PASS (NPU and ARM bit-exact with the golden model)
```

Options: `-i` waits for the NPU interrupt instead of polling, `-f` runs the first (slower) version that writes
the whole stream for every job, `-n 640` uses fewer images.

The single-job test: `sudo cp -r /run/media/mmcblk0p1/npu_test /tmp/ && sudo chown -R $USER /tmp/npu_test && cd /tmp/npu_test`,
then `chmod +x npu_test` and `sudo ./npu_test` (ends with `PASS`).

Before switching the board off: `sudo poweroff`.

## Rebuild from the sources

| Step | Tool | How |
|---|---|---|
| Simulation | Vivado 2023.1 | Flow Navigator > Run Simulation in the project made by create.tcl |
| Vivado project + bitstream | Vivado 2023.1 | `vivado -mode batch -source scripts/create.tcl`, open `proj/mini_npu.xpr`, Generate Bitstream, Export Hardware (include bitstream) |
| Quantization, golden model, test data | Python + PyTorch | `python/README.md` |
| Linux image | PetaLinux 2023.1 | `linux/README.md` |
| Board programs | Vitis 2023.1 ARM Linux gcc | `sw/mnist/README.md`, `sw/npu_test/README.md` |

## Repository layout

| Folder | Contents |
|---|---|
| `src/` | RTL of the mini-NPU (10 Verilog modules) and its register map |
| `sim/` | Self-checking testbenches |
| `scripts/` | Vivado project, block design, simulation and synthesis scripts |
| `python/` | Training, INT8 quantization, golden model, export |
| `sw/` | Board programs: `mnist/` (full demo + ARM baseline), `npu_test/` (one job) |
| `linux/` | PetaLinux device tree changes |
| `prebuilt/` | Ready-to-run SD card files, bitstream and `.xsa` |
