// npu.h - shared by the board programs (sw/mlp, sw/cnn): the mini-NPU, the AXI DMA and the DMA buffer
// through UIO, one NPU layer as jobs of 4 outputs, and the same layer on the ARM.
//
// Include it once, in one .c file (the functions are static).

#ifndef NPU_H
#define NPU_H

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <time.h>
#include <unistd.h>
#include <sys/mman.h>

// ---------------- hardware ----------------
#define NPU_CTRL     0x00
#define NPU_STATUS   0x04
#define NPU_DIM_B    0x08
#define NPU_DIM_K    0x0C
#define NPU_QSCALE   0x10
#define NPU_QSHIFT   0x14
#define NPU_IRQ_EN   0x18
#define NPU_CYCLES   0x1C
#define NPU_BIAS0    0x20
#define NPU_ID       0x30
#define NPU_ID_VALUE 0x4E505501u
#define ST_DONE      (1u << 1)
#define ST_ERRS      ((1u << 2) | (1u << 3) | (1u << 4))     // OVERFLOW, IN_ERR, CFG_ERR

#define MM2S_DMACR   0x00
#define MM2S_DMASR   0x04
#define MM2S_SA      0x18
#define MM2S_LENGTH  0x28
#define S2MM_DMACR   0x30
#define S2MM_DMASR   0x34
#define S2MM_DA      0x48
#define S2MM_LENGTH  0x58
#define DMACR_RUN    (1u << 0)
#define DMACR_RESET  (1u << 2)
#define DMASR_IDLE   (1u << 1)
#define DMASR_ERRS   (0x7u << 4)

#define BUF_PHYS     0x3F000000u
#define OUT_OFFSET   0x800000u
#define MAX_B        64                                     // images per NPU job (DIM_B max)

static volatile uint32_t *npu, *dma, *src, *dst;
// the mini-NPU's interrupt is not used here: the programs poll STATUS.DONE (npu_test checks the interrupt)
static uint64_t npu_cycles;                                 // sum of the CYCLES register over all jobs
static long long t_build, t_run;                            // ns spent building streams / running jobs

static void     npu_wr(uint32_t off, uint32_t v) { npu[off / 4] = v; }
static uint32_t npu_rd(uint32_t off)             { return npu[off / 4]; }
static void     dma_wr(uint32_t off, uint32_t v) { dma[off / 4] = v; }
static uint32_t dma_rd(uint32_t off)             { return dma[off / 4]; }

static long long now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

// find /dev/uioN by name; addr != 0 also checks the physical address (both GPIOs are named "gpio")
static int find_uio(const char *name, unsigned long addr)
{
    for (int n = 0; n < 16; n++) {
        char path[64], got[64] = "";
        snprintf(path, sizeof path, "/sys/class/uio/uio%d/name", n);
        FILE *f = fopen(path, "r");
        if (!f) continue;
        if (fgets(got, sizeof got, f)) got[strcspn(got, "\n")] = 0;
        fclose(f);
        if (strcmp(got, name) != 0) continue;
        if (addr == 0) return n;
        snprintf(path, sizeof path, "/sys/class/uio/uio%d/maps/map0/addr", n);
        f = fopen(path, "r");
        if (!f) continue;
        unsigned long a = 0;
        if (fscanf(f, "%lx", &a) != 1) a = 0;
        fclose(f);
        if (a == addr) return n;
    }
    return -1;
}

static int map_uio_at(const char *name, unsigned long addr, size_t size, void **base)
{
    char dev[32];
    int n = find_uio(name, addr);
    if (n < 0) { printf("ERROR: no UIO device named '%s'\n", name); return -1; }
    snprintf(dev, sizeof dev, "/dev/uio%d", n);
    int fd = open(dev, O_RDWR | O_SYNC);
    if (fd < 0) { perror(dev); return -1; }
    *base = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (*base == MAP_FAILED) { perror("mmap"); return -1; }
    return fd;
}

static int map_uio(const char *name, size_t size, void **base) { return map_uio_at(name, 0, size, base); }

static int hw_init(void)
{
    void *p;
    if (map_uio("mini_npu_top", 0x1000, &p) < 0) return -1;
    npu = p;
    if (map_uio("dma", 0x10000, &p) < 0) return -1;
    dma = p;
    if (map_uio("dma_buf_uio", 0x1000000, &p) < 0) return -1;
    src = p;
    dst = (volatile uint32_t *)((volatile uint8_t *)p + OUT_OFFSET);
    if (npu_rd(NPU_ID) != NPU_ID_VALUE) { printf("ERROR: NPU ID 0x%08x\n", npu_rd(NPU_ID)); return -1; }

    npu_wr(NPU_CTRL, 1u << 4);                               // SOFT_RESET
    npu_wr(NPU_STATUS, ST_DONE | (1u << 3) | (1u << 4));     // clear DONE, IN_ERR, CFG_ERR
    npu_wr(NPU_IRQ_EN, 0);                                   // polling, no interrupt
    dma_wr(MM2S_DMACR, DMACR_RESET);
    for (int t = 0; dma_rd(MM2S_DMACR) & DMACR_RESET; t++)
        if (t > 1000000) { printf("ERROR: DMA reset timeout\n"); return -1; }
    dma_wr(MM2S_DMACR, DMACR_RUN);
    dma_wr(S2MM_DMACR, DMACR_RUN);
    return 0;
}

// one NPU job, in two halves:
//   npu_start  writes the registers, START, and starts the DMA on the stream at physical address src_phys
//   npu_finish waits until the job is done and the results (nb beats) are in dst, then checks the flags
static long long t_job_start;

static int npu_start(uint32_t src_phys, int nb, int kb, uint32_t m, uint32_t s, const int32_t *bias, int relu,
                     int n_words)
{
    t_job_start = now_ns();
    npu_wr(NPU_DIM_B, nb);
    npu_wr(NPU_DIM_K, kb);
    npu_wr(NPU_QSCALE, m);
    npu_wr(NPU_QSHIFT, s);
    for (int c = 0; c < 4; c++) npu_wr(NPU_BIAS0 + 4 * c, (uint32_t)bias[c]);

    npu_wr(NPU_CTRL, 0x7u | (relu ? 0x8u : 0));             // START + ACC_CLEAR + ACC_LAST (+ RELU)
    dma_wr(S2MM_DA, BUF_PHYS + OUT_OFFSET);
    dma_wr(S2MM_LENGTH, 4096);                               // ends at TLAST
    dma_wr(MM2S_SA, src_phys);
    dma_wr(MM2S_LENGTH, n_words * 4);                        // starts the stream
    return 0;
}

static int npu_finish(int nb)
{
    for (int t = 0; !(npu_rd(NPU_STATUS) & ST_DONE); t++)    // wait for DONE (polling)
        if (t > 50000000) { printf("ERROR: NPU timeout (STATUS 0x%08x)\n", npu_rd(NPU_STATUS)); return -1; }
    for (int t = 0; !(dma_rd(S2MM_DMASR) & (DMASR_IDLE | DMASR_ERRS)) || !(dma_rd(MM2S_DMASR) & (DMASR_IDLE | DMASR_ERRS)); t++)
        if (t > 50000000) { printf("ERROR: DMA timeout (MM2S 0x%08x S2MM 0x%08x)\n", dma_rd(MM2S_DMASR), dma_rd(S2MM_DMASR)); return -1; }

    uint32_t st = npu_rd(NPU_STATUS), got = dma_rd(S2MM_LENGTH);
    uint32_t mm2s = dma_rd(MM2S_DMASR), s2mm = dma_rd(S2MM_DMASR);
    npu_cycles += npu_rd(NPU_CYCLES);
    npu_wr(NPU_STATUS, ST_DONE);                             // clear DONE (IRQ line low)
    dma_wr(MM2S_DMASR, 0x7000);                              // clear the DMA's own interrupt flags
    dma_wr(S2MM_DMASR, 0x7000);
    t_run += now_ns() - t_job_start;

    if ((st & ST_ERRS) || ((mm2s | s2mm) & DMASR_ERRS) || got != (uint32_t)nb * 4) {
        printf("ERROR: job flags: STATUS 0x%08x MM2S 0x%08x S2MM 0x%08x received %u bytes (want %d)\n",
               st, mm2s, s2mm, got, nb * 4);
        return -1;
    }
    return 0;
}

static uint32_t pack4(int8_t a, int8_t b, int8_t c, int8_t d)
{
    return (uint8_t)a | (uint32_t)(uint8_t)b << 8 | (uint32_t)(uint8_t)c << 16 | (uint32_t)(uint8_t)d << 24;
}

// How the streams are written. The DMA buffer is uncached, so every word the ARM writes into it is slow:
//   - all the jobs of a layer send the same input vectors, only the weight beats differ, so only the first job
//     of a layer writes the whole stream, and the other jobs rewrite only the weight words
//     (writing the whole stream for every job was 1.18x faster than the ARM, this is 4.66x)
//   - that first full stream is built in normal cached memory and copied into the DMA buffer with memcpy,
//     which writes several words at a time (4.98x)
//   - double buffering (writing the next job into a second buffer while the NPU runs) was tried and was not
//     faster: it hides the weight writes, but the input vectors then have to be written into both buffers
static uint32_t stage[0x10000];                             // cached copy of one full stream (max 45968 words)

// write the stream of job j into the DMA buffer: the weight beats, and the input beats too if full
static void build_stream(const int8_t *x, int nb, int K, const int8_t *W, int j, int full)
{
    const int8_t *w0 = W + (4 * j) * K, *w1 = w0 + K, *w2 = w1 + K, *w3 = w2 + K;   // outputs 4j..4j+3
    long long t0 = now_ns();
    volatile uint32_t *out = full ? (volatile uint32_t *)stage : src;
    for (int kb = 0; kb < K / 4; kb++) {
        volatile uint32_t *blk = out + kb * (4 + nb);
        for (int i = 3; i >= 0; i--) {                       // weight beats, row 3 first: byte c = output 4j+c
            int k = 4 * kb + i;
            blk[3 - i] = pack4(w0[k], w1[k], w2[k], w3[k]);
        }
        if (full)
            for (int b = 0; b < nb; b++) {                   // one beat per vector: byte i = input 4kb+i
                const int8_t *xb = x + b * K + 4 * kb;
                blk[4 + b] = pack4(xb[0], xb[1], xb[2], xb[3]);
            }
    }
    if (full) memcpy((void *)src, stage, (size_t)(K / 4) * (4 + nb) * 4);
    t_build += now_ns() - t0;
}

// one layer on the NPU: x[nb][K] -> y[nb][N], in jobs of 4 outputs
//
// Stream of one job, per K-block kb: words kb*(4+nb) + 0..3 are the weight beats, the next nb words the inputs.
static int npu_layer(const int8_t *x, int nb, int K, int N, const int8_t *W, const int32_t *bias,
                     uint32_t m, uint32_t s, int relu, int8_t *y)
{
    int kb_n = K / 4, n = kb_n * (4 + nb);
    for (int j = 0; j < N / 4; j++) {
        build_stream(x, nb, K, W, j, j == 0);               // job 0: whole stream, then only the weights
        if (npu_start(BUF_PHYS, nb, kb_n, m, s, bias + 4 * j, relu, n)) return -1;
        if (npu_finish(nb)) return -1;
        for (int b = 0; b < nb; b++) {                       // result beat b: byte c = output 4j+c of vector b
            uint32_t r = dst[b];
            for (int c = 0; c < 4; c++) y[b * N + 4 * j + c] = (int8_t)(r >> (8 * c));
        }
    }
    return 0;
}

// the PPU rule: clamp(relu?(((acc + bias) * M + 2^(S-1)) >> S), -128, 127), in 64 bits like the hardware
static int8_t ppu(int32_t acc, int32_t bias, uint32_t m, uint32_t s, int relu)
{
    int64_t v = ((int64_t)acc + bias) * (int64_t)m;
    v = (v + (1LL << (s - 1))) >> s;
    if (relu && v < 0) v = 0;
    if (v > 127) v = 127;
    if (v < -128) v = -128;
    return (int8_t)v;
}

// one layer on the ARM: the baseline
static void arm_layer(const int8_t *x, int nb, int K, int N, const int8_t *W, const int32_t *bias,
                      uint32_t m, uint32_t s, int relu, int8_t *y)
{
    for (int b = 0; b < nb; b++) {
        const int8_t *xb = x + b * K;
        for (int o = 0; o < N; o++) {
            const int8_t *w = W + o * K;
            int32_t acc = 0;
            for (int k = 0; k < K; k++) acc += xb[k] * w[k];
            y[b * N + o] = ppu(acc, bias[o], m, s, relu);
        }
    }
}


static int npu_or_arm(int on_npu, const int8_t *x, int nb, int K, int N, const int8_t *W, const int32_t *bias,
                      uint32_t m, uint32_t s, int relu, int8_t *y)
{
    if (on_npu) return npu_layer(x, nb, K, N, W, bias, m, s, relu, y);
    arm_layer(x, nb, K, N, W, bias, m, s, relu, y);
    return 0;
}

#endif
