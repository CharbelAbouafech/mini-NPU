// cnn_npu.c - the MNIST CNN on the same mini-NPU, and the same math on the ARM.
//
//   conv 3x3, 1 -> 16 channels, + ReLU   on the NPU: im2col turns every 3x3 patch into one input vector
//                                        (9 values padded to 12 = 3 K-blocks) and the 16 filters are the
//                                        16 outputs (4 jobs), 64 patches per job
//   max pool 2x2                         on the ARM
//   fully connected 2704 -> 64 + ReLU    on the NPU (16 jobs per 64 images)
//   fully connected 64 -> 12             on the NPU (3 jobs, 10 digits + 2 zero padding outputs)
//
// Both the NPU and the ARM are checked against the golden model of python/cnn_quantize.py: the pooled
// outputs (first images in the file), every fc1 and fc2 output, and the accuracy.
//
// Run on the board:  sudo ./cnn_npu [options] [cnn_test.bin]
//   -images N   number of test images (default all 10000)

#include "../common/npu.h"
#include "cnn_params.h"

#define IMB  64                                             // images per batch for the fully connected layers
#define NPOS 676                                            // 26 x 26 conv positions per image
#define NPOOL (16 * 13 * 13)                                // 2704 values after max pooling

static int argmax10(const int8_t *v)
{
    int best = 0;
    for (int i = 1; i < 10; i++) if (v[i] > v[best]) best = i;
    return best;
}

// im2col for nb images: x[nb][784] -> patches[nb * 676][12], 3x3 taps in row-major order, then 3 zeros
static void im2col(const int8_t *x, int nb, int8_t *patches)
{
    for (int b = 0; b < nb; b++)
        for (int r = 0; r < 26; r++)
            for (int c = 0; c < 26; c++) {
                int8_t *p = patches + ((size_t)(b * NPOS + r * 26 + c)) * C_IN;
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++) p[i * 3 + j] = x[b * 784 + (r + i) * 28 + (c + j)];
                p[9] = p[10] = p[11] = 0;
            }
}

// max pool 2x2: conv[nb * 676][16] (position-major) -> pooled[nb][2704] in PyTorch order (channel, row, column)
static void maxpool(const int8_t *conv, int nb, int8_t *pooled)
{
    for (int b = 0; b < nb; b++)
        for (int ch = 0; ch < 16; ch++)
            for (int r = 0; r < 13; r++)
                for (int c = 0; c < 13; c++) {
                    const int8_t *p = conv + ((size_t)b * NPOS) * 16 + ch;
                    int8_t m = p[((2 * r) * 26 + 2 * c) * 16];
                    int8_t v;
                    v = p[((2 * r) * 26 + 2 * c + 1) * 16];     if (v > m) m = v;
                    v = p[((2 * r + 1) * 26 + 2 * c) * 16];     if (v > m) m = v;
                    v = p[((2 * r + 1) * 26 + 2 * c + 1) * 16]; if (v > m) m = v;
                    pooled[(size_t)b * NPOOL + ch * 169 + r * 13 + c] = m;
                }
}

// the conv layer for nb images: all their patches, 64 per NPU job group (or all at once on the ARM)
static int conv_layer(int on_npu, const int8_t *patches, int nb, int8_t *conv)
{
    int rows = nb * NPOS;
    if (!on_npu) {
        arm_layer(patches, rows, C_IN, C_OUT, &WC[0][0], BC, C_M, C_S, C_RELU, conv);
        return 0;
    }
    for (int first = 0; first < rows; first += MAX_B) {
        int n = rows - first < MAX_B ? rows - first : MAX_B;
        if (npu_layer(patches + (size_t)first * C_IN, n, C_IN, C_OUT, &WC[0][0], BC, C_M, C_S, C_RELU,
                      conv + (size_t)first * C_OUT)) return -1;
    }
    return 0;
}

// the whole CNN on n images; counts mismatches against the golden outputs
static int run(int on_npu, int n, const int8_t *img, const uint8_t *lab, int n_pool, const int8_t *gp,
               const int8_t *g1, const int8_t *g2, int *correct, int bad[3], double *seconds,
               double *t_conv, double *t_pool, double *t_fc)
{
    static int8_t patches[IMB * NPOS * C_IN], conv[IMB * NPOS * C_OUT], pooled[IMB * NPOOL];
    static int8_t h[IMB * F1_OUT], o[IMB * F2_OUT];
    *correct = 0; bad[0] = bad[1] = bad[2] = 0;
    *t_conv = *t_pool = *t_fc = 0;
    long long t0 = now_ns();
    for (int first = 0; first < n; first += IMB) {
        int nb = n - first < IMB ? n - first : IMB;
        long long a = now_ns();
        im2col(img + (size_t)first * 784, nb, patches);
        if (conv_layer(on_npu, patches, nb, conv)) return -1;
        long long b = now_ns();
        maxpool(conv, nb, pooled);
        long long c = now_ns();
        if (npu_or_arm(on_npu, pooled, nb, F1_IN, F1_OUT, &WF1[0][0], BF1, F1_M, F1_S, F1_RELU, h)) return -1;
        if (npu_or_arm(on_npu, h, nb, F2_IN, F2_OUT, &WF2[0][0], BF2, F2_M, F2_S, F2_RELU, o)) return -1;
        long long d = now_ns();
        *t_conv += (b - a) / 1e9; *t_pool += (c - b) / 1e9; *t_fc += (d - c) / 1e9;

        for (int k = 0; k < nb; k++) {
            int i = first + k;
            if (i < n_pool && memcmp(pooled + (size_t)k * NPOOL, gp + (size_t)i * NPOOL, NPOOL)) {
                if (!bad[0]) printf("  first conv/pool mismatch: image %d\n", i);
                bad[0]++;
            }
            if (memcmp(h + k * F1_OUT, g1 + (size_t)i * F1_OUT, F1_OUT)) { if (!bad[1]) printf("  first fc1 mismatch: image %d\n", i); bad[1]++; }
            if (memcmp(o + k * F2_OUT, g2 + (size_t)i * F2_OUT, F2_OUT)) { if (!bad[2]) printf("  first fc2 mismatch: image %d\n", i); bad[2]++; }
            if (argmax10(o + k * F2_OUT) == lab[i]) (*correct)++;
        }
    }
    *seconds = (now_ns() - t0) / 1e9;
    return 0;
}

static void print_usage(void)
{
    printf("usage: sudo ./cnn_npu [options] [cnn_test.bin]\n"
           "  (no option)   all 10000 test images on the ARM and on the mini-NPU (about 45 seconds)\n"
           "  -images N     use only the first N test images\n");
}

int main(int argc, char **argv)
{
    const char *file = "cnn_test.bin";
    int n = 10000;
    for (int a = 1; a < argc; a++) {
        if (!strcmp(argv[a], "-images") && a + 1 < argc) n = atoi(argv[++a]);
        else if (argv[a][0] == '-') { printf("ERROR: unknown option %s\n\n", argv[a]); print_usage(); return 1; }
        else file = argv[a];
    }

    // ---------- test data ----------
    FILE *f = fopen(file, "rb");
    if (!f) { perror(file); return 1; }
    char magic[4]; uint32_t count, n_pool;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "CNNQ", 4) || fread(&count, 4, 1, f) != 1
        || fread(&n_pool, 4, 1, f) != 1) {
        printf("ERROR: %s is not a cnn_quantize.py test file\n", file); return 1;
    }
    size_t sz = (size_t)count * (784 + 1 + F1_OUT + F2_OUT) + (size_t)n_pool * NPOOL;
    uint8_t *data = malloc(sz);
    if (!data || fread(data, 1, sz, f) != sz) { printf("ERROR: %s is too short\n", file); return 1; }
    fclose(f);
    const int8_t  *img = (const int8_t *)data;
    const uint8_t *lab = data + (size_t)count * 784;
    const int8_t  *gp  = (const int8_t *)(lab + count);
    const int8_t  *g1  = gp + (size_t)n_pool * NPOOL;
    const int8_t  *g2  = g1 + (size_t)count * F1_OUT;
    if (n < 1 || n > (int)count) n = count;

    int golden_ok = 0;
    for (int i = 0; i < n; i++) if (argmax10(g2 + i * F2_OUT) == lab[i]) golden_ok++;
    printf("MNIST %d test images, CNN conv3x3x16-pool-2704-64-10 (INT8), golden accuracy %.2f %%\n",
           n, 100.0 * golden_ok / n);

    // ---------- ARM ----------
    int ok_arm, bad_arm[3];  double s_arm, c_arm, p_arm, f_arm;
    run(0, n, img, lab, (int)n_pool, gp, g1, g2, &ok_arm, bad_arm, &s_arm, &c_arm, &p_arm, &f_arm);
    printf("ARM : accuracy %.2f %%  mismatches pool %d fc1 %d fc2 %d  time %.3f s (%.1f us/image)\n",
           100.0 * ok_arm / n, bad_arm[0], bad_arm[1], bad_arm[2], s_arm, s_arm * 1e6 / n);
    printf("      conv %.3f s, max pool %.3f s, fully connected %.3f s\n", c_arm, p_arm, f_arm);

    // ---------- mini-NPU ----------
    if (hw_init() != 0) return 1;
    int ok_npu, bad_npu[3];  double s_npu, c_npu, p_npu, f_npu;
    if (run(1, n, img, lab, (int)n_pool, gp, g1, g2, &ok_npu, bad_npu, &s_npu, &c_npu, &p_npu, &f_npu)) {
        printf("FAIL (NPU job error)\n"); return 1;
    }
    long jobs = (long)((n * NPOS + MAX_B - 1) / MAX_B) * (C_OUT / 4)
              + (long)((n + IMB - 1) / IMB) * (F1_OUT / 4 + F2_OUT / 4);
    printf("NPU : accuracy %.2f %%  mismatches pool %d fc1 %d fc2 %d  time %.3f s (%.1f us/image)\n",
           100.0 * ok_npu / n, bad_npu[0], bad_npu[1], bad_npu[2], s_npu, s_npu * 1e6 / n);
    printf("      conv %.3f s, max pool %.3f s (ARM), fully connected %.3f s\n", c_npu, p_npu, f_npu);
    printf("      about %ld jobs: NPU compute (CYCLES) %.3f s, stream building %.3f s, jobs incl. DMA %.3f s\n",
           jobs, npu_cycles / 100e6, t_build / 1e9, t_run / 1e9);
    printf("speedup NPU vs ARM: %.2fx total (conv %.2fx, fully connected %.2fx)\n",
           s_arm / s_npu, c_arm / c_npu, f_arm / f_npu);

    int pass = ok_npu == golden_ok && ok_arm == golden_ok && !bad_npu[0] && !bad_npu[1] && !bad_npu[2]
               && !bad_arm[0] && !bad_arm[1] && !bad_arm[2];
    printf("%s\n", pass ? "PASS (NPU and ARM bit-exact with the golden model)" : "FAIL");
    return pass ? 0 : 1;
}
