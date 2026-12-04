// mlp_npu.c - the whole MNIST MLP (784 -> 64 -> 32 -> 12) on the mini-NPU, and the same math on the ARM.
//
//   NPU mode : every layer is split into jobs of 4 outputs. For each batch of up to 64 images and each job,
//              the ARM builds the input stream (4 weight beats per K-block, row 3 first, then one beat per
//              image), the AXI DMA sends it to the NPU and brings the 4 results per image back.
//   ARM mode : the same integer math in plain C (int32 sums, int64 rescale), the baseline for the speedup.
//
// Both are checked against the golden model of python/mlp_quantize.py, layer by layer, for every image:
// every output must be bit-exact and the accuracy must be the golden 96.94 %.
//
// Files: mlp_params.h (weights, biases, M, S) is compiled in; mlp_test.bin (images, labels, golden outputs)
// is read at run time. Both are written by python/mlp_quantize.py.
//
// Run on the board:  sudo ./mlp_npu [options] [mlp_test.bin]
//   -demo        interactive demo: classify one image at a time on the mini-NPU, show it, light the LEDs
//                buttons: BTN0 next, BTN1 previous, BTN2 next image of the digit set on the switches
//                         (switches 1111: next image the network gets wrong), BTN3 quit
//                keys:    n or space next, p previous, 0-9 next image of that digit, w next wrong one,
//                         r random, q quit
//   -images N    number of test images (default all 10000)

#include <poll.h>
#include <signal.h>
#include <termios.h>
#include "../common/npu.h"
#include "mlp_params.h"

static int argmax10(const int8_t *v)
{
    int best = 0;
    for (int i = 1; i < 10; i++) if (v[i] > v[best]) best = i;   // first maximum wins, like numpy argmax
    return best;
}

static const int batch = MAX_B;                             // images per NPU job (64, the maximum)
static int confusion[10][10];                               // [label][prediction] of the last NPU run

// run the whole network on n images; count mismatches per layer against the golden outputs
static int run(int on_npu, int n, const int8_t *img, const uint8_t *lab, const int8_t *g1, const int8_t *g2,
               const int8_t *g3, int *correct, int bad[3], double *seconds)
{
    static int8_t a1[MAX_B * L1_OUT], a2[MAX_B * L2_OUT], a3[MAX_B * L3_OUT];
    *correct = 0; bad[0] = bad[1] = bad[2] = 0;
    if (on_npu) memset(confusion, 0, sizeof confusion);
    long long t0 = now_ns();
    for (int first = 0; first < n; first += batch) {
        int nb = n - first < batch ? n - first : batch;
        if (npu_or_arm(on_npu, img + first * L1_IN, nb, L1_IN, L1_OUT, &W1[0][0], B1, L1_M, L1_S, L1_RELU, a1)) return -1;
        if (npu_or_arm(on_npu, a1, nb, L2_IN, L2_OUT, &W2[0][0], B2, L2_M, L2_S, L2_RELU, a2)) return -1;
        if (npu_or_arm(on_npu, a2, nb, L3_IN, L3_OUT, &W3[0][0], B3, L3_M, L3_S, L3_RELU, a3)) return -1;

        for (int b = 0; b < nb; b++) {
            int i = first + b;
            if (memcmp(a1 + b * L1_OUT, g1 + i * L1_OUT, L1_OUT)) { if (!bad[0]) printf("  first layer-1 mismatch: image %d\n", i); bad[0]++; }
            if (memcmp(a2 + b * L2_OUT, g2 + i * L2_OUT, L2_OUT)) { if (!bad[1]) printf("  first layer-2 mismatch: image %d\n", i); bad[1]++; }
            if (memcmp(a3 + b * L3_OUT, g3 + i * L3_OUT, L3_OUT)) { if (!bad[2]) printf("  first layer-3 mismatch: image %d\n", i); bad[2]++; }
            int pred = argmax10(a3 + b * L3_OUT);
            if (pred == lab[i]) (*correct)++;
            if (on_npu) confusion[lab[i]][pred]++;
        }
    }
    *seconds = (now_ns() - t0) / 1e9;
    return 0;
}

// which digits get mistaken for which: row = the real digit, column = what the mini-NPU said
static void print_confusion(void)
{
    printf("\nconfusion matrix (row = label, column = mini-NPU answer):\n         ");
    for (int p = 0; p < 10; p++) printf("%5d", p);
    printf("   correct\n");
    for (int l = 0; l < 10; l++) {
        int total = 0;
        for (int p = 0; p < 10; p++) total += confusion[l][p];
        printf("    %d :  ", l);
        for (int p = 0; p < 10; p++) {
            if (confusion[l][p] == 0) printf("    .");
            else printf("%5d", confusion[l][p]);
        }
        printf("   %5.1f %%\n", total ? 100.0 * confusion[l][l] / total : 0.0);
    }
    int worst_l = 0, worst_p = 1;
    for (int l = 0; l < 10; l++)
        for (int p = 0; p < 10; p++)
            if (l != p && confusion[l][p] > confusion[worst_l][worst_p]) { worst_l = l; worst_p = p; }
    printf("most common mistake: %d read as %d (%d times)\n", worst_l, worst_p, confusion[worst_l][worst_p]);
}

// ---------------- interactive demo (-d) ----------------
#define GPIO_DATA    0x0                                    // channel 1: LEDs (0x41200000) or switches (0x41210000)
#define GPIO2_DATA   0x8                                    // channel 2: buttons (0x41200000)

static volatile uint32_t *gpio_lb, *gpio_sw;               // LEDs + buttons, switches (NULL if not found)
static struct termios term_saved;
static int term_changed;

static void demo_restore(void)
{
    if (term_changed) tcsetattr(0, TCSANOW, &term_saved);
    if (gpio_lb) gpio_lb[GPIO_DATA / 4] = 0;                // LEDs off
}

static void demo_sigint(int sig) { (void)sig; demo_restore(); printf("\n"); _exit(0); }

// draw a 28 x 28 image with characters, 2 per pixel so it is not squeezed
static void show_digit(const int8_t *im)
{
    static const char shade[] = " .:-=+*#%@";
    for (int r = 0; r < 28; r++) {
        printf("    ");
        for (int c = 0; c < 28; c++) {
            char ch = shade[im[r * 28 + c] * 10 / 128];      // pixels are 0..127
            putchar(ch); putchar(ch);
        }
        putchar('\n');
    }
}

// one image through the 3 layers on the mini-NPU (B = 1, 27 jobs)
static int classify_npu(const int8_t *im, int8_t *a1, int8_t *a2, int8_t *a3)
{
    if (npu_layer(im, 1, L1_IN, L1_OUT, &W1[0][0], B1, L1_M, L1_S, L1_RELU, a1)) return -1;
    if (npu_layer(a1, 1, L2_IN, L2_OUT, &W2[0][0], B2, L2_M, L2_S, L2_RELU, a2)) return -1;
    if (npu_layer(a2, 1, L3_IN, L3_OUT, &W3[0][0], B3, L3_M, L3_S, L3_RELU, a3)) return -1;
    return 0;
}

// next image after i (wrapping around) whose label is digit; i itself if there is none
static int next_of_digit(int i, int digit, const uint8_t *lab, int count)
{
    for (int k = 1; k <= count; k++) if (lab[(i + k) % count] == digit) return (i + k) % count;
    return i;
}

// next image after i that the network gets wrong (the golden outputs are the same as the mini-NPU's)
static int next_wrong(int i, const uint8_t *lab, const int8_t *g3, int count)
{
    for (int k = 1; k <= count; k++) {
        int j = (i + k) % count;
        if (argmax10(g3 + (size_t)j * L3_OUT) != lab[j]) return j;
    }
    return i;
}

static int demo(const int8_t *img, const uint8_t *lab, const int8_t *g1, const int8_t *g2, const int8_t *g3,
                int count)
{
    void *p;
    if (map_uio_at("gpio", 0x41200000, 0x10000, &p) >= 0) gpio_lb = p;
    if (map_uio_at("gpio", 0x41210000, 0x10000, &p) >= 0) gpio_sw = p;
    if (!gpio_lb || !gpio_sw) printf("(buttons / switches / LEDs not found, keyboard only)\n");

    // keyboard: one key at a time, no Enter needed, no echo
    if (tcgetattr(0, &term_saved) == 0) {
        struct termios t = term_saved;
        t.c_lflag &= ~(ICANON | ECHO);
        t.c_cc[VMIN] = 0; t.c_cc[VTIME] = 0;
        if (tcsetattr(0, TCSANOW, &t) == 0) term_changed = 1;
    }
    signal(SIGINT, demo_sigint);
    srand(time(NULL));

    int i = 0, seen = 0, right = 0;
    uint32_t btn_prev = gpio_lb ? gpio_lb[GPIO2_DATA / 4] & 0xF : 0;
    for (;;) {
        // ---- classify image i on the mini-NPU ----
        int8_t a1[L1_OUT], a2[L2_OUT], a3[L3_OUT];
        long long t0 = now_ns();
        if (classify_npu(img + (size_t)i * L1_IN, a1, a2, a3)) { demo_restore(); return 1; }
        double us = (now_ns() - t0) / 1000.0;
        int pred = argmax10(a3);
        int exact = !memcmp(a1, g1 + (size_t)i * L1_OUT, L1_OUT) && !memcmp(a2, g2 + (size_t)i * L2_OUT, L2_OUT)
                    && !memcmp(a3, g3 + (size_t)i * L3_OUT, L3_OUT);
        seen++;
        if (pred == lab[i]) right++;
        if (gpio_lb) gpio_lb[GPIO_DATA / 4] = pred;             // predicted digit in binary on LD3..LD0

        printf("\n==================== test image %d of %d ====================\n", i, count);
        show_digit(img + (size_t)i * L1_IN);
        printf("\n  scores from the mini-NPU:\n");
        for (int d = 0; d < 10; d++) {
            int len = a3[d] > 0 ? a3[d] / 4 : 0;                 // INT8 score, bar of up to 31 characters
            printf("    %d %c %4d |", d, d == pred ? '>' : ' ', a3[d]);
            for (int k = 0; k < len; k++) putchar('#');
            putchar('\n');
        }
        printf("\n  mini-NPU says: %d    label: %d    %s\n", pred, lab[i], pred == lab[i] ? "CORRECT" : "WRONG");
        printf("  27 jobs in %.0f us, every layer bit-exact with the golden model: %s\n", us, exact ? "yes" : "NO");
        printf("  LEDs: %d%d%d%d    so far: %d of %d correct\n",
               (pred >> 3) & 1, (pred >> 2) & 1, (pred >> 1) & 1, pred & 1, right, seen);
        printf("  [BTN0/n] next  [BTN1/p] previous  [BTN2] digit on switches (1111 = a wrong one)  [BTN3/q] quit\n"
               "  [0-9] next of that digit  [w] next wrong one  [r] random\n");
        fflush(stdout);

        // ---- wait for a button or a key ----
        int next = -1;
        while (next < 0) {
            struct pollfd pfd = { .fd = 0, .events = POLLIN };
            if (poll(&pfd, 1, 20) == 1) {
                char ch;
                if (read(0, &ch, 1) == 1) {
                    if (ch == 'n' || ch == ' ' || ch == '\n' || ch == '\r') next = (i + 1) % count;
                    else if (ch == 'p') next = (i + count - 1) % count;
                    else if (ch == 'r') next = rand() % count;
                    else if (ch >= '0' && ch <= '9') next = next_of_digit(i, ch - '0', lab, count);
                    else if (ch == 'w') next = next_wrong(i, lab, g3, count);
                    else if (ch == 'q') next = count;
                }
            }
            if (gpio_lb && next < 0) {
                uint32_t btn = gpio_lb[GPIO2_DATA / 4] & 0xF;
                uint32_t pressed = btn & ~btn_prev;              // only new presses
                btn_prev = btn;
                if (pressed & 1) next = (i + 1) % count;
                else if (pressed & 2) next = (i + count - 1) % count;
                else if (pressed & 4) {
                    int sw = gpio_sw ? gpio_sw[GPIO_DATA / 4] & 0xF : 10;
                    if (sw <= 9) next = next_of_digit(i, sw, lab, count);
                    else if (sw == 15) next = next_wrong(i, lab, g3, count);
                    else next = rand() % count;
                }
                else if (pressed & 8) next = count;
            }
        }
        if (next == count) break;
        i = next;
    }
    printf("\n%d of %d correct\n", right, seen);
    demo_restore();
    return 0;
}

static void print_usage(void)
{
    printf("usage: sudo ./mlp_npu [options] [mlp_test.bin]\n"
           "  (no option)   all 10000 test images on the ARM and on the mini-NPU, speedup, confusion matrix\n"
           "  -demo         interactive demo: one image at a time, answer on the LEDs\n"
           "                BTN0 next, BTN1 previous, BTN2 digit on the switches (1111: a wrong one), BTN3 quit\n"
           "                keys: n next, p previous, 0-9 that digit, w a wrong one, r random, q quit\n"
           "  -images N     use only the first N test images\n");
}

int main(int argc, char **argv)
{
    const char *file = "mlp_test.bin";
    int n = 10000, demo_mode = 0;
    for (int a = 1; a < argc; a++) {
        if (!strcmp(argv[a], "-images") && a + 1 < argc) n = atoi(argv[++a]);
        else if (!strcmp(argv[a], "-demo")) demo_mode = 1;
        else if (argv[a][0] == '-') { printf("ERROR: unknown option %s\n\n", argv[a]); print_usage(); return 1; }
        else file = argv[a];
    }

    // ---------- test data ----------
    FILE *f = fopen(file, "rb");
    if (!f) { perror(file); return 1; }
    char magic[4]; uint32_t count;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "MNIQ", 4) || fread(&count, 4, 1, f) != 1) {
        printf("ERROR: %s is not an mlp_quantize.py test file\n", file); return 1;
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

    if (demo_mode) {
        if (hw_init() != 0) return 1;
        return demo(img, lab, g1, g2, g3, count);
    }

    // golden accuracy over the images used (from the file, so -images works too)
    int golden_ok = 0;
    for (int i = 0; i < n; i++) if (argmax10(g3 + i * L3_OUT) == lab[i]) golden_ok++;
    printf("MNIST %d test images, MLP 784-64-32-10 (INT8), golden accuracy %.2f %%\n", n, 100.0 * golden_ok / n);

    // ---------- ARM baseline ----------
    int ok_arm, bad_arm[3];  double s_arm;
    run(0, n, img, lab, g1, g2, g3, &ok_arm, bad_arm, &s_arm);
    printf("ARM : accuracy %.2f %%  mismatches L1 %d L2 %d L3 %d  time %.3f s (%.1f us/image)\n",
           100.0 * ok_arm / n, bad_arm[0], bad_arm[1], bad_arm[2], s_arm, s_arm * 1e6 / n);
    int pass = ok_arm == golden_ok && !bad_arm[0] && !bad_arm[1] && !bad_arm[2];

    if (hw_init() != 0) return 1;

    // ---------- mini-NPU ----------
    int ok_npu, bad_npu[3];  double s_npu;
    if (run(1, n, img, lab, g1, g2, g3, &ok_npu, bad_npu, &s_npu) != 0) { printf("FAIL (NPU job error)\n"); return 1; }
    int jobs = ((n + batch - 1) / batch) * (L1_OUT / 4 + L2_OUT / 4 + L3_OUT / 4);
    printf("NPU : accuracy %.2f %%  mismatches L1 %d L2 %d L3 %d  time %.3f s (%.1f us/image)\n",
           100.0 * ok_npu / n, bad_npu[0], bad_npu[1], bad_npu[2], s_npu, s_npu * 1e6 / n);
    printf("      %d jobs: NPU compute (CYCLES) %.3f s, stream building %.3f s, jobs incl. DMA %.3f s\n",
           jobs, npu_cycles / 100e6, t_build / 1e9, t_run / 1e9);
    printf("speedup NPU vs ARM: %.2fx total, %.2fx compute only\n", s_arm / s_npu, s_arm / (npu_cycles / 100e6));
    print_confusion();

    pass = pass && ok_npu == golden_ok && !bad_npu[0] && !bad_npu[1] && !bad_npu[2];
    printf("%s\n", pass ? "PASS (NPU and ARM bit-exact with the golden model)" : "FAIL");
    return pass ? 0 : 1;
}
