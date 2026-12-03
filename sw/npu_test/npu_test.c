// npu_test.c - first real job on the board: fc1 job 0 (outputs 0..3) for 64 MNIST test images.
//
// It runs the same job that was checked bit-exact in simulation:
//   1. find the mini-NPU, the AXI DMA and the DMA buffer in /sys/class/uio (by name, not number)
//   2. load the input stream, the register values and the expected results from the .mem files
//      written by python/quantize.py (fc1_job0_in.mem, fc1_job0_cfg.mem, fc1_job0_out.mem)
//   3. program the NPU registers and START, then let the DMA send the stream and receive the results
//   4. wait for the NPU interrupt (blocking read on its /dev/uioN), then for the DMA
//   5. compare all 64 results with the golden model, check the flags and the TLAST position
//
// Build: see the main README.   Run (on the board):  sudo ./npu_test [folder with the .mem files]

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <poll.h>
#include <time.h>
#include <unistd.h>
#include <sys/mman.h>

// mini-NPU registers (byte offsets, see the register map in the main README)
#define NPU_CTRL     0x00   // [0] START [1] ACC_CLEAR [2] ACC_LAST [3] RELU_EN [4] SOFT_RESET
#define NPU_STATUS   0x04   // [0] BUSY [1] DONE (w1c) [2] OVERFLOW [3] IN_ERR (w1c) [4] CFG_ERR (w1c) [14:8] OUT_COUNT
#define NPU_DIM_B    0x08
#define NPU_DIM_K    0x0C   // number of K-blocks = K / 4
#define NPU_QSCALE   0x10
#define NPU_QSHIFT   0x14
#define NPU_IRQ_EN   0x18
#define NPU_CYCLES   0x1C
#define NPU_BIAS0    0x20   // BIAS0..3 at 0x20, 0x24, 0x28, 0x2C
#define NPU_ID       0x30
#define NPU_ID_VALUE 0x4E505501u

#define ST_BUSY      (1u << 0)
#define ST_DONE      (1u << 1)
#define ST_OVERFLOW  (1u << 2)
#define ST_IN_ERR    (1u << 3)
#define ST_CFG_ERR   (1u << 4)

// AXI DMA registers (simple mode, same as the loopback test)
#define MM2S_DMACR   0x00
#define MM2S_DMASR   0x04
#define MM2S_SA      0x18
#define MM2S_LENGTH  0x28
#define S2MM_DMACR   0x30
#define S2MM_DMASR   0x34
#define S2MM_DA      0x48
#define S2MM_LENGTH  0x58   // write: buffer size; read back after done: bytes actually received
#define DMACR_RUN    (1u << 0)
#define DMACR_RESET  (1u << 2)
#define DMASR_IDLE   (1u << 1)
#define DMASR_ERRS   (0x7u << 4)
#define DMASR_DONE   (1u << 12)

#define BUF_PHYS     0x3F000000u    // physical address of the 16 MB DMA buffer (reserved in the device tree)
#define OUT_OFFSET   0x800000u      // results go in the second 8 MB

#define MAX_IN       16384          // input beats
#define MAX_OUT      64             // result beats (B = 64 at most)
#define N_CFG        9              // B, KB, M, S, BIAS0..3, RELU

static volatile uint32_t *npu, *dma;
static volatile uint8_t  *buf;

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

// find /dev/uioN whose /sys/class/uio/uioN/name equals name. returns N, or -1.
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

// open /dev/uioN (found by name) and mmap size bytes of it. returns the fd, or -1.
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
    printf("  %-14s -> %s\n", name, dev);
    return fd;
}

// read a .mem file: one hex number per line (input/output beats are 9 digits: {tlast, 32-bit data}).
// returns how many numbers were read, or -1.
static int read_mem(const char *dir, const char *file, uint64_t *v, int max)
{
    char path[512];
    snprintf(path, sizeof path, "%s/%s", dir, file);
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); return -1; }
    int n = 0;
    unsigned long long x;
    while (n < max && fscanf(f, "%llx", &x) == 1) v[n++] = x;
    fclose(f);
    return n;
}

static int8_t lane(uint32_t word, int j) { return (int8_t)(word >> (8 * j)); }

int main(int argc, char **argv)
{
    const char *dir = argc > 1 ? argv[1] : ".";
    static uint64_t in[MAX_IN], out[MAX_OUT], cfg[N_CFG];
    int fails = 0;

    // ---------- 1. test data from python/quantize.py ----------
    int n_in  = read_mem(dir, "fc1_job0_in.mem",  in,  MAX_IN);
    int n_out = read_mem(dir, "fc1_job0_out.mem", out, MAX_OUT);
    int n_cfg = read_mem(dir, "fc1_job0_cfg.mem", cfg, N_CFG);
    if (n_in <= 0 || n_out <= 0 || n_cfg != N_CFG) {
        printf("ERROR: could not read the .mem files from '%s'\n", dir);
        return 1;
    }
    uint32_t B = cfg[0], KB = cfg[1], M = cfg[2], S = cfg[3], relu = cfg[8];
    printf("job: B %u  K-blocks %u  M %u  S %u  bias %d %d %d %d  relu %u\n", B, KB, M, S,
           (int32_t)cfg[4], (int32_t)cfg[5], (int32_t)cfg[6], (int32_t)cfg[7], relu);
    if ((uint32_t)n_in != KB * (4 + B) || (uint32_t)n_out != B) {
        printf("ERROR: %d input beats (want %u), %d results (want %u)\n", n_in, KB * (4 + B), n_out, B);
        return 1;
    }

    // ---------- 2. map the hardware ----------
    void *p;
    printf("UIO devices:\n");
    int npu_fd = map_uio("mini_npu_top", 0x1000, &p);    if (npu_fd < 0) return 1;  npu = p;
    int dma_fd = map_uio("dma", 0x10000, &p);            if (dma_fd < 0) return 1;  dma = p;
    int buf_fd = map_uio("dma_buf_uio", 0x1000000, &p);  if (buf_fd < 0) return 1;  buf = p;
    (void)dma_fd; (void)buf_fd;

    uint32_t id = npu_rd(NPU_ID);
    printf("NPU ID 0x%08x %s\n", id, id == NPU_ID_VALUE ? "(ok)" : "(WRONG)");
    if (id != NPU_ID_VALUE) return 1;

    // ---------- 3. clean start: NPU soft reset, clear flags, DMA reset ----------
    npu_wr(NPU_CTRL, 1u << 4);                                  // SOFT_RESET (registers keep their values)
    npu_wr(NPU_STATUS, ST_DONE | ST_IN_ERR | ST_CFG_ERR);       // write 1 to clear
    dma_wr(MM2S_DMACR, DMACR_RESET);                            // resets both DMA channels
    for (int t = 0; dma_rd(MM2S_DMACR) & DMACR_RESET; t++)
        if (t > 1000000) { printf("ERROR: DMA reset timeout\n"); return 1; }

    // ---------- 4. input stream into the buffer, result area filled with a marker ----------
    volatile uint32_t *src = (volatile uint32_t *)buf;
    volatile uint32_t *dst = (volatile uint32_t *)(buf + OUT_OFFSET);
    for (int i = 0; i < n_in; i++)  src[i] = (uint32_t)in[i];  // the DMA adds TLAST on the last beat itself
    for (int i = 0; i < 1024; i++)  dst[i] = 0xDEADBEEFu;      // so missing results are obvious

    // ---------- 5. program the NPU and START ----------
    npu_wr(NPU_DIM_B, B);
    npu_wr(NPU_DIM_K, KB);
    npu_wr(NPU_QSCALE, M);
    npu_wr(NPU_QSHIFT, S);
    for (int i = 0; i < 4; i++) npu_wr(NPU_BIAS0 + 4 * i, (uint32_t)cfg[4 + i]);
    npu_wr(NPU_IRQ_EN, 1);

    uint32_t one = 1;                                           // enable the UIO interrupt
    if (write(npu_fd, &one, 4) != 4) { perror("enable irq"); return 1; }

    long long t0 = now_ns();
    npu_wr(NPU_CTRL, 0x7u | (relu ? 0x8u : 0));                 // START + ACC_CLEAR + ACC_LAST (+ RELU)

    // ---------- 6. DMA: receiver first, then sender ----------
    uint32_t in_bytes = n_in * 4, out_bytes = n_out * 4;
    dma_wr(S2MM_DMACR, DMACR_RUN);
    dma_wr(S2MM_DA, BUF_PHYS + OUT_OFFSET);
    dma_wr(S2MM_LENGTH, 4096);          // more room than needed: the packet must end by TLAST, not by length
    dma_wr(MM2S_DMACR, DMACR_RUN);
    dma_wr(MM2S_SA, BUF_PHYS);
    dma_wr(MM2S_LENGTH, in_bytes);      // starts the stream

    // ---------- 7. wait for the NPU interrupt (DONE), then for the DMA ----------
    struct pollfd pfd = { .fd = npu_fd, .events = POLLIN };
    int r = poll(&pfd, 1, 2000);        // 2 s timeout: the job takes well under 1 ms
    long long t_irq = now_ns();
    uint32_t irq_count = 0;
    if (r == 1 && read(npu_fd, &irq_count, 4) == 4) printf("NPU interrupt received (count %u)\n", irq_count);
    else { printf("FAIL  no NPU interrupt within 2 s (STATUS 0x%08x)\n", npu_rd(NPU_STATUS)); fails++; }

    for (int t = 0; !(dma_rd(S2MM_DMASR) & (DMASR_IDLE | DMASR_ERRS)); t++)
        if (t > 10000000) { printf("FAIL  S2MM timeout (0x%08x)\n", dma_rd(S2MM_DMASR)); fails++; break; }
    long long t1 = now_ns();

    // ---------- 8. check flags, DMA status and lengths ----------
    uint32_t st = npu_rd(NPU_STATUS), cycles = npu_rd(NPU_CYCLES);
    uint32_t mm2s = dma_rd(MM2S_DMASR), s2mm = dma_rd(S2MM_DMASR), got_bytes = dma_rd(S2MM_LENGTH);
    printf("NPU STATUS 0x%08x  (BUSY %u DONE %u OVERFLOW %u IN_ERR %u CFG_ERR %u)\n", st,
           !!(st & ST_BUSY), !!(st & ST_DONE), !!(st & ST_OVERFLOW), !!(st & ST_IN_ERR), !!(st & ST_CFG_ERR));
    printf("DMA  MM2S 0x%08x  S2MM 0x%08x  received %u bytes (want %u)\n", mm2s, s2mm, got_bytes, out_bytes);

    if ((st & 0x1F) != ST_DONE)        { printf("FAIL  NPU flags: want only DONE\n"); fails++; }
    if ((mm2s | s2mm) & DMASR_ERRS)    { printf("FAIL  DMA error bits set\n"); fails++; }
    if (got_bytes != out_bytes)        { printf("FAIL  TLAST not on result %u\n", n_out - 1); fails++; }

    npu_wr(NPU_STATUS, ST_DONE);       // clear DONE -> IRQ line goes low

    // ---------- 9. compare every result with the golden model ----------
    int bad = 0;
    for (int b = 0; b < n_out; b++) {
        uint32_t want = (uint32_t)out[b], got = dst[b];
        if (got != want) {
            if (bad < 5) printf("FAIL  image %2d: got %4d %4d %4d %4d, want %4d %4d %4d %4d\n", b,
                                lane(got, 0), lane(got, 1), lane(got, 2), lane(got, 3),
                                lane(want, 0), lane(want, 1), lane(want, 2), lane(want, 3));
            bad++;
        } else if (b < 3 || b == n_out - 1) {
            printf("  image %2d: %4d %4d %4d %4d  ok\n", b, lane(got, 0), lane(got, 1), lane(got, 2), lane(got, 3));
        }
    }
    if (dst[n_out] != 0xDEADBEEFu) { printf("FAIL  data written past the last result\n"); fails++; }
    fails += bad;

    printf("results: %d of %d bit-exact with the golden model\n", n_out - bad, n_out);
    printf("time: NPU CYCLES %u (%.1f us at 100 MHz), START to interrupt %.1f us, START to DMA done %.1f us\n",
           cycles, cycles / 100.0, (t_irq - t0) / 1000.0, (t1 - t0) / 1000.0);
    printf("%s\n", fails == 0 ? "PASS" : "FAIL");
    return fails == 0 ? 0 : 1;
}
