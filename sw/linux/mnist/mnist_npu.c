// mnist_npu.c - the whole MNIST MLP (784 -> 64 -> 32 -> 12) on the mini-NPU, and the same math on the ARM.
//
//   NPU mode : every layer is split into jobs of 4 outputs. For each batch of up to 64 images and each job,
//              the ARM builds the input stream (4 weight beats per K-block, row 3 first, then one beat per
//              image), the AXI DMA sends it to the NPU and brings the 4 results per image back.
//   ARM mode : the same integer math in plain C (int32 sums, int64 rescale), the baseline for the speedup.
//
// Both are checked against the golden model of python/quantize.py, layer by layer, for every image:
// every output must be bit-exact and the accuracy must be the golden 96.94 %.
//
// Files: npu_params.h (weights, biases, M, S) is compiled in; mnist_test.bin (images, labels, golden outputs)
// is read at run time. Both are written by python/quantize.py.
//
// Run on the board:  sudo ./mnist_npu [-n images] [-i] [-f] [mnist_test.bin]
//   -n  number of test images (default all 10000)
//   -i  wait for the NPU interrupt instead of polling STATUS.DONE
//   -f  write the full stream for every job (first version, slower), to compare

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <poll.h>
#include <time.h>
#include <unistd.h>
#include <sys/mman.h>
#include "npu_params.h"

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
static int npu_fd, use_irq;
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

static int find_uio(const char *name)
{
    for (int n = 0; n < 16; n++) {
        char path[64], got[64] = "";
        snprintf(path, sizeof path, "/sys/class/uio/uio%d/name", n);
        FILE *f = fopen(path, "r");
        if (!f) continue;
        if (fgets(got, sizeof got, f)) got[strcspn(got, "\n")] = 0;
        fclose(f);
        if (strcmp(got, name) == 0) return n;
    }
    return -1;
}

static int map_uio(const char *name, size_t size, void **base)
{
    char dev[32];
    int n = find_uio(name);
    if (n < 0) { printf("ERROR: no UIO device named '%s'\n", name); return -1; }
    snprintf(dev, sizeof dev, "/dev/uio%d", n);
    int fd = open(dev, O_RDWR | O_SYNC);
    if (fd < 0) { perror(dev); return -1; }
    *base = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (*base == MAP_FAILED) { perror("mmap"); return -1; }
    return fd;
}

static int hw_init(void)
{
    void *p;
    if ((npu_fd = map_uio("mini_npu_top", 0x1000, &p)) < 0) return -1;
    npu = p;
    if (map_uio("dma", 0x10000, &p) < 0) return -1;
    dma = p;
    if (map_uio("dma_buf_uio", 0x1000000, &p) < 0) return -1;
    src = p;
    dst = (volatile uint32_t *)((volatile uint8_t *)p + OUT_OFFSET);
    if (npu_rd(NPU_ID) != NPU_ID_VALUE) { printf("ERROR: NPU ID 0x%08x\n", npu_rd(NPU_ID)); return -1; }

    npu_wr(NPU_CTRL, 1u << 4);                               // SOFT_RESET
    npu_wr(NPU_STATUS, ST_DONE | (1u << 3) | (1u << 4));     // clear DONE, IN_ERR, CFG_ERR
    npu_wr(NPU_IRQ_EN, use_irq ? 1 : 0);
    dma_wr(MM2S_DMACR, DMACR_RESET);
    for (int t = 0; dma_rd(MM2S_DMACR) & DMACR_RESET; t++)
        if (t > 1000000) { printf("ERROR: DMA reset timeout\n"); return -1; }
    dma_wr(MM2S_DMACR, DMACR_RUN);
    dma_wr(S2MM_DMACR, DMACR_RUN);
    return 0;
}

// one NPU job: the stream (n_words beats) is already in src. results (nb beats) land in dst.
static int npu_job(int nb, int kb, uint32_t m, uint32_t s, const int32_t *bias, int relu, int n_words)
{
    long long t0 = now_ns();
    npu_wr(NPU_DIM_B, nb);
    npu_wr(NPU_DIM_K, kb);
    npu_wr(NPU_QSCALE, m);
    npu_wr(NPU_QSHIFT, s);
    for (int c = 0; c < 4; c++) npu_wr(NPU_BIAS0 + 4 * c, (uint32_t)bias[c]);
    if (use_irq) { uint32_t one = 1; if (write(npu_fd, &one, 4) != 4) { perror("irq enable"); return -1; } }

    npu_wr(NPU_CTRL, 0x7u | (relu ? 0x8u : 0));             // START + ACC_CLEAR + ACC_LAST (+ RELU)
    dma_wr(S2MM_DA, BUF_PHYS + OUT_OFFSET);
    dma_wr(S2MM_LENGTH, 4096);                               // ends at TLAST
    dma_wr(MM2S_SA, BUF_PHYS);
    dma_wr(MM2S_LENGTH, n_words * 4);                        // starts the stream

    if (use_irq) {
        struct pollfd pfd = { .fd = npu_fd, .events = POLLIN };
        uint32_t count;
        if (poll(&pfd, 1, 2000) != 1 || read(npu_fd, &count, 4) != 4) {
            printf("ERROR: no NPU interrupt (STATUS 0x%08x)\n", npu_rd(NPU_STATUS)); return -1;
        }
    } else {
        for (int t = 0; !(npu_rd(NPU_STATUS) & ST_DONE); t++)
            if (t > 50000000) { printf("ERROR: NPU timeout (STATUS 0x%08x)\n", npu_rd(NPU_STATUS)); return -1; }
    }
    for (int t = 0; !(dma_rd(S2MM_DMASR) & (DMASR_IDLE | DMASR_ERRS)) || !(dma_rd(MM2S_DMASR) & (DMASR_IDLE | DMASR_ERRS)); t++)
        if (t > 50000000) { printf("ERROR: DMA timeout (MM2S 0x%08x S2MM 0x%08x)\n", dma_rd(MM2S_DMASR), dma_rd(S2MM_DMASR)); return -1; }

    uint32_t st = npu_rd(NPU_STATUS), got = dma_rd(S2MM_LENGTH);
    uint32_t mm2s = dma_rd(MM2S_DMASR), s2mm = dma_rd(S2MM_DMASR);
    npu_cycles += npu_rd(NPU_CYCLES);
    npu_wr(NPU_STATUS, ST_DONE);                             // clear DONE (IRQ line low)
    dma_wr(MM2S_DMASR, 0x7000);                              // clear the DMA's own interrupt flags
    dma_wr(S2MM_DMASR, 0x7000);
    t_run += now_ns() - t0;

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

// one layer on the NPU: x[nb][K] -> y[nb][N], in jobs of 4 outputs
//
// Stream of one job, per K-block kb: words kb*(4+nb) + 0..3 are the weight beats, the next nb words the images.
// All jobs of a layer send the same images, only the weight beats differ. So the first job writes the whole
// stream and the other jobs rewrite only the 4 weight words per K-block (fc1: 784 words instead of 13328).
// The DMA buffer is uncached, so every word written costs time; this is what makes the difference.
// full_rebuild = 1 (option -f) writes the whole stream for every job, the first version, to compare.
static int full_rebuild;

static int npu_layer(const int8_t *x, int nb, int K, int N, const int8_t *W, const int32_t *bias,
                     uint32_t m, uint32_t s, int relu, int8_t *y)
{
    int kb_n = K / 4, n = kb_n * (4 + nb);
    for (int j = 0; j < N / 4; j++) {
        const int8_t *w0 = W + (4 * j) * K, *w1 = w0 + K, *w2 = w1 + K, *w3 = w2 + K;   // outputs 4j..4j+3
        int images_too = (j == 0) || full_rebuild;
        long long t0 = now_ns();
        for (int kb = 0; kb < kb_n; kb++) {
            volatile uint32_t *blk = src + kb * (4 + nb);
            for (int i = 3; i >= 0; i--) {                   // weight beats, row 3 first: byte c = output 4j+c
                int k = 4 * kb + i;
                blk[3 - i] = pack4(w0[k], w1[k], w2[k], w3[k]);
            }
            if (images_too)
                for (int b = 0; b < nb; b++) {               // one beat per image: byte i = input 4kb+i
                    const int8_t *xb = x + b * K + 4 * kb;
                    blk[4 + b] = pack4(xb[0], xb[1], xb[2], xb[3]);
                }
        }
        t_build += now_ns() - t0;

        if (npu_job(nb, kb_n, m, s, bias + 4 * j, relu, n) != 0) return -1;

        for (int b = 0; b < nb; b++) {                       // result beat b: byte c = output 4j+c of image b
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

static int argmax10(const int8_t *v)
{
    int best = 0;
    for (int i = 1; i < 10; i++) if (v[i] > v[best]) best = i;   // first maximum wins, like numpy argmax
    return best;
}

// run the whole network on n images; count mismatches per layer against the golden outputs
static int run(int on_npu, int n, const int8_t *img, const uint8_t *lab, const int8_t *g1, const int8_t *g2,
               const int8_t *g3, int *correct, int bad[3], double *seconds)
{
    static int8_t a1[MAX_B * L1_OUT], a2[MAX_B * L2_OUT], a3[MAX_B * L3_OUT];
    *correct = 0; bad[0] = bad[1] = bad[2] = 0;
    long long t0 = now_ns();
    for (int first = 0; first < n; first += MAX_B) {
        int nb = n - first < MAX_B ? n - first : MAX_B;
        if (npu_or_arm(on_npu, img + first * L1_IN, nb, L1_IN, L1_OUT, &W1[0][0], B1, L1_M, L1_S, L1_RELU, a1)) return -1;
        if (npu_or_arm(on_npu, a1, nb, L2_IN, L2_OUT, &W2[0][0], B2, L2_M, L2_S, L2_RELU, a2)) return -1;
        if (npu_or_arm(on_npu, a2, nb, L3_IN, L3_OUT, &W3[0][0], B3, L3_M, L3_S, L3_RELU, a3)) return -1;

        for (int b = 0; b < nb; b++) {
            int i = first + b;
            if (memcmp(a1 + b * L1_OUT, g1 + i * L1_OUT, L1_OUT)) { if (!bad[0]) printf("  first layer-1 mismatch: image %d\n", i); bad[0]++; }
            if (memcmp(a2 + b * L2_OUT, g2 + i * L2_OUT, L2_OUT)) { if (!bad[1]) printf("  first layer-2 mismatch: image %d\n", i); bad[1]++; }
            if (memcmp(a3 + b * L3_OUT, g3 + i * L3_OUT, L3_OUT)) { if (!bad[2]) printf("  first layer-3 mismatch: image %d\n", i); bad[2]++; }
            if (argmax10(a3 + b * L3_OUT) == lab[i]) (*correct)++;
        }
    }
    *seconds = (now_ns() - t0) / 1e9;
    return 0;
}

int main(int argc, char **argv)
{
    const char *file = "mnist_test.bin";
    int n = 10000;
    for (int a = 1; a < argc; a++) {
        if (!strcmp(argv[a], "-n") && a + 1 < argc) n = atoi(argv[++a]);
        else if (!strcmp(argv[a], "-i")) use_irq = 1;
        else if (!strcmp(argv[a], "-f")) full_rebuild = 1;
        else file = argv[a];
    }

    // ---------- test data ----------
    FILE *f = fopen(file, "rb");
    if (!f) { perror(file); return 1; }
    char magic[4]; uint32_t count;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "MNIQ", 4) || fread(&count, 4, 1, f) != 1) {
        printf("ERROR: %s is not a quantize.py test file\n", file); return 1;
    }
    size_t sz = (size_t)count * (L1_IN + 1 + L1_OUT + L2_OUT + L3_OUT);
    uint8_t *data = malloc(sz);
    if (!data || fread(data, 1, sz, f) != sz) { printf("ERROR: %s is too short\n", file); return 1; }
    fclose(f);
    const int8_t  *img = (const int8_t *)data;
    const uint8_t *lab = data + (size_t)count * L1_IN;
    const int8_t  *g1  = (const int8_t *)(lab + count);
    const int8_t  *g2  = g1 + (size_t)count * L1_OUT;
    const int8_t  *g3  = g2 + (size_t)count * L2_OUT;
    if (n < 1 || n > (int)count) n = count;

    // golden accuracy over the images used (from the file, so -n works too)
    int golden_ok = 0;
    for (int i = 0; i < n; i++) if (argmax10(g3 + i * L3_OUT) == lab[i]) golden_ok++;
    printf("MNIST %d test images, MLP 784-64-32-10 (INT8), golden accuracy %.2f %%\n", n, 100.0 * golden_ok / n);

    // ---------- ARM baseline ----------
    int ok_arm, bad_arm[3];  double s_arm;
    run(0, n, img, lab, g1, g2, g3, &ok_arm, bad_arm, &s_arm);
    printf("ARM : accuracy %.2f %%  mismatches L1 %d L2 %d L3 %d  time %.3f s (%.1f us/image)\n",
           100.0 * ok_arm / n, bad_arm[0], bad_arm[1], bad_arm[2], s_arm, s_arm * 1e6 / n);

    // ---------- mini-NPU ----------
    if (hw_init() != 0) return 1;
    int ok_npu, bad_npu[3];  double s_npu;
    if (run(1, n, img, lab, g1, g2, g3, &ok_npu, bad_npu, &s_npu) != 0) { printf("FAIL (NPU job error)\n"); return 1; }
    int jobs = ((n + MAX_B - 1) / MAX_B) * (L1_OUT / 4 + L2_OUT / 4 + L3_OUT / 4);
    printf("NPU : accuracy %.2f %%  mismatches L1 %d L2 %d L3 %d  time %.3f s (%.1f us/image)  [%s, %s]\n",
           100.0 * ok_npu / n, bad_npu[0], bad_npu[1], bad_npu[2], s_npu, s_npu * 1e6 / n,
           use_irq ? "interrupt" : "polling", full_rebuild ? "full stream every job" : "weights-only rewrite");
    printf("      %d jobs: NPU compute (CYCLES) %.3f s, stream building %.3f s, jobs incl. DMA %.3f s\n",
           jobs, npu_cycles / 100e6, t_build / 1e9, t_run / 1e9);
    printf("speedup NPU vs ARM: %.2fx total, %.2fx compute only\n", s_arm / s_npu, s_arm / (npu_cycles / 100e6));

    int pass = ok_npu == golden_ok && ok_arm == golden_ok && !bad_npu[0] && !bad_npu[1] && !bad_npu[2]
               && !bad_arm[0] && !bad_arm[1] && !bad_arm[2];
    printf("%s\n", pass ? "PASS (NPU and ARM bit-exact with the golden model)" : "FAIL");
    return pass ? 0 : 1;
}
