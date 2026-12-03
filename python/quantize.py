import numpy as np
import torch
from pathlib import Path
from torchvision import datasets, transforms

HERE = Path(__file__).parent

# first, we load the trained float weights
sd = torch.load(HERE / "mlp_float.pt", weights_only=True)
W = {n: sd[n + ".weight"].numpy() for n in ["fc1", "fc2", "fc3"]}   # float32 weights
B = {n: sd[n + ".bias"].numpy()   for n in ["fc1", "fc2", "fc3"]}   # float32 biases

for n in W:
    print(n, "weights", W[n].shape, "biases", B[n].shape)

# then, we load the MNIST data set
test_set = datasets.MNIST(root=HERE / "data", train=False, download=False,
                          transform=transforms.ToTensor())
x_test = test_set.data.numpy().reshape(-1, 784) / 255.0   # (10000, 784), 0.0 .. 1.0
y_test = test_set.targets.numpy()                         # (10000,), digits 0..9
print("test images", x_test.shape, "labels", y_test.shape)

# then, we quantize the inputs to int8
S_X = 1 / 127                                             # input scale
x_test_q = np.round(x_test / S_X).astype(np.int8)         # 0 .. 127
print("input int8 range", x_test_q.min(), "..", x_test_q.max())

# second, we should quantize the weights and biases to int8, one scale per layer
# pad fc3 from 10 to 12 outputs. 2 extra rows of 0 weights and 0 biases.
W["fc3"] = np.vstack([W["fc3"], np.zeros((2, 32), dtype=np.float32)])   # (12, 32)
B["fc3"] = np.concatenate([B["fc3"], np.zeros(2, dtype=np.float32)])    # (12,)

S_W = {}     # weight scale per layer
W_q = {}     # INT8 weights per layer
for n in ["fc1", "fc2", "fc3"]:
    S_W[n] = np.abs(W[n]).max() / 127                                   # biggest weight -> 127
    W_q[n] = np.clip(np.round(W[n] / S_W[n]), -127, 127).astype(np.int8)
    err = np.abs(W_q[n] * S_W[n] - W[n]).max()                          # worst rounding error
    print(f"{n}: scale {S_W[n]:.6f}  int8 range {W_q[n].min()} .. {W_q[n].max()}  "
          f"worst error {err:.6f}  shape {W_q[n].shape}")

# third, we calibrate. measure each layer's biggest output on training images.
train_set = datasets.MNIST(root=HERE / "data", train=True, download=False,
                           transform=transforms.ToTensor())
x_cal = (train_set.data.numpy()[:5000].reshape(-1, 784) / 255.0).astype(np.float32)

h1 = np.maximum(x_cal @ W["fc1"].T + B["fc1"], 0)     # float layer 1 + ReLU
h2 = np.maximum(h1 @ W["fc2"].T + B["fc2"], 0)        # float layer 2 + ReLU
h3 = h2 @ W["fc3"].T + B["fc3"]                       # float layer 3, no ReLU

S_Y = {"fc1": np.abs(h1).max() / 127,                 # output scale per layer
       "fc2": np.abs(h2).max() / 127,
       "fc3": np.abs(h3).max() / 127}

# then, each layer's input scale = previous's layer's output scale
S_IN = {"fc1": S_X, "fc2": S_Y["fc1"], "fc3": S_Y["fc2"]}

# INT32 biases, and M/S for the PPU
B_q, M, S = {}, {}, {}
for n in ["fc1", "fc2", "fc3"]:
    unit = S_IN[n] * S_W[n]                                    # the NPU's tiny unit
    B_q[n] = np.round(B[n] / unit).astype(np.int32)            # bias in that unit

    m = unit / S_Y[n]                                          # the fraction to multiply by
    S[n] = max(s for s in range(51) if round(m * 2**s) <= 65535)   # biggest shift that fits 16 bits
    M[n] = round(m * 2**S[n])

    print(f"{n}: s_in {S_IN[n]:.5f}  s_y {S_Y[n]:.5f}  m {m:.7f}  ->  M {M[n]}  S {S[n]}  "
          f"(M/2^S = {M[n] / 2**S[n]:.7f})  bias range {B_q[n].min()} .. {B_q[n].max()}")

# GOLDEN MODEL: integer-only, exactly the NPU's math
def npu_layer(x_q, w_q, b_q, M, S, relu):
    """One layer, as the NPU computes it.
    x_q: (images, K) int8   w_q: (outputs, K) int8   b_q: (outputs,) int32
    returns (images, outputs) int8"""
    acc = x_q.astype(np.int64) @ w_q.astype(np.int64).T     # systolic array + accumulator
    y = (acc + b_q) * M                                      # PPU: bias, then scale (needs int64!)
    y = (y + (1 << (S - 1))) >> S                            # PPU: round, then shift
    if relu:
        y = np.maximum(y, 0)                                 # PPU: ReLU
    return np.clip(y, -128, 127).astype(np.int8)             # PPU: clamp to INT8

def golden(x_q):
    a1 = npu_layer(x_q, W_q["fc1"], B_q["fc1"], M["fc1"], S["fc1"], relu=True)
    a2 = npu_layer(a1,  W_q["fc2"], B_q["fc2"], M["fc2"], S["fc2"], relu=True)
    a3 = npu_layer(a2,  W_q["fc3"], B_q["fc3"], M["fc3"], S["fc3"], relu=False)
    return a1, a2, a3

a1, a2, a3 = golden(x_test_q)
pred_int8 = a3[:, :10].argmax(axis=1)            # only outputs 0..9 - ignore the 2 padded ones

# float model on the same test images, for comparison.
f1 = np.maximum(x_test @ W["fc1"].T + B["fc1"], 0)
f2 = np.maximum(f1 @ W["fc2"].T + B["fc2"], 0)
f3 = f2 @ W["fc3"].T + B["fc3"]
pred_float = f3[:, :10].argmax(axis=1)

acc_float = (pred_float == y_test).mean() * 100
acc_int8  = (pred_int8  == y_test).mean() * 100
print(f"float accuracy {acc_float:.2f} %   int8 accuracy {acc_int8:.2f} %   "
      f"drop {acc_float - acc_int8:.2f} %")
print(f"int8 and float agree on {(pred_int8 == pred_float).mean() * 100:.2f} % of images")


# finally, we export one NPU job so the board test (sw/npu_test/) can run real MNIST data.
# pack 4 int8 values into one 32-bit beat. byte j = lane j.
def pack(vals):
    return sum((int(v) & 0xFF) << (8 * j) for j, v in enumerate(vals))

# turn one byte (0..255) back into a signed int8 value (-128..127). 251 -> -5.
def to_int8(byte):
    return byte - 256 if byte >= 128 else byte

# build the input stream for one job (outputs 4*job .. 4*job+3).
# for each K-block: 4 weight beats (row 3 first), then one beat per image.
def job_stream(x_q, w_q, job):
    n_img, K = x_q.shape
    KB = K // 4
    beats = []
    for kb in range(KB):
        for i in (3, 2, 1, 0):                                         # weight beats, row 3 first
            beats.append((0, pack([w_q[4*job + c, 4*kb + i] for c in range(4)])))
        for b in range(n_img):                                         # one activation beat per image
            last = int(kb == KB - 1 and b == n_img - 1)                # TLAST on the very last beat
            beats.append((last, pack([x_q[b, 4*kb + i] for i in range(4)])))
    return beats

# build the output beats the NPU should send back. one beat per image, TLAST on the last one.
def job_expected(a_out, job):
    n = a_out.shape[0]
    return [(int(b == n - 1), pack(a_out[b, 4*job : 4*job + 4])) for b in range(n)]

# we pick fc1, job 0 (outputs 0..3), and the first 64 test images (B = 64, the max).
JOB, NB = 0, 64
x_job = x_test_q[:NB]
stream = job_stream(x_job, W_q["fc1"], JOB)
expect = job_expected(a1[:NB], JOB)

# then, we check the stream. we read it back the way the hardware does and compare to the golden model.
acc = np.zeros((NB, 4), dtype=np.int64)
pos = 0
for kb in range(784 // 4):
    w_rows = {}
    for i in (3, 2, 1, 0):                                             # read the 4 weight beats
        w_rows[i] = [to_int8((stream[pos][1] >> (8*c)) & 0xFF) for c in range(4)]
        pos += 1
    for b in range(NB):                                                # read one activation beat per image
        word = stream[pos][1]
        pos += 1
        xs = [to_int8((word >> (8*i)) & 0xFF) for i in range(4)]
        for c in range(4):
            acc[b, c] += sum(int(xs[i]) * int(w_rows[i][c]) for i in range(4))
y = (acc + B_q["fc1"][:4]) * M["fc1"]                                  # same PPU math as npu_layer
y = np.clip(np.maximum((y + (1 << (S["fc1"] - 1))) >> S["fc1"], 0), -128, 127)
print("stream decodes to the golden output:", np.array_equal(y, a1[:NB, :4]))
print("beats in:", len(stream), "(expected", 196 * (4 + NB), ")  beats out:", len(expect),
      " TLAST count in/out:", sum(t for t, _ in stream), sum(t for t, _ in expect))

# last, we save everything as .mem files. one beat per line, 9 hex digits = {tlast, 32-bit data}.
MEM = HERE.parent / "sw" / "npu_test"
MEM.mkdir(exist_ok=True)
with open(MEM / "fc1_job0_in.mem", "w") as f:                          # input stream
    for t, w in stream:
        f.write(f"{(t << 32) | w:09x}\n")
with open(MEM / "fc1_job0_out.mem", "w") as f:                         # expected results
    for t, w in expect:
        f.write(f"{(t << 32) | w:09x}\n")
with open(MEM / "fc1_job0_cfg.mem", "w") as f:                         # register values, one per line
    for v in [NB, 784 // 4, M["fc1"], S["fc1"], *B_q["fc1"][:4], 1]:   # B, KB, M, S, BIAS0..3, RELU
        f.write(f"{int(v) & 0xFFFFFFFF:08x}\n")
print("wrote", MEM)

# now, we export the whole network for the C app on the board (sw/mnist/).
# npu_params.h: int8 weights, int32 biases, M and S for each layer (small, compiled into the app).
# mnist_test.bin: the 10000 int8 test images, their labels and the golden outputs of every layer.
APP = HERE.parent / "sw" / "mnist"
APP.mkdir(exist_ok=True)

def c_array(ctype, name, arr):
    row = lambda r: "{ " + ", ".join(str(int(v)) for v in r) + " }"
    body = row(arr) if arr.ndim == 1 else "{\n" + ",\n".join("    " + row(r) for r in arr) + "\n}"
    dims = "".join(f"[{d}]" for d in arr.shape)
    return f"static const {ctype} {name}{dims} = {body};\n"

with open(APP / "npu_params.h", "w") as f:
    f.write("// generated by python/quantize.py - do not edit\n")
    f.write("// 784 -> 64 (ReLU) -> 32 (ReLU) -> 12 (10 digits + 2 zero padding outputs)\n")
    f.write("#include <stdint.h>\n\n")
    f.write(f"#define GOLDEN_ACCURACY_X100 {round(acc_int8 * 100)}   // int8 accuracy in 0.01 %\n\n")
    for n, L in [("fc1", 1), ("fc2", 2), ("fc3", 3)]:
        f.write(f"#define L{L}_IN   {W_q[n].shape[1]}\n")
        f.write(f"#define L{L}_OUT  {W_q[n].shape[0]}\n")
        f.write(f"#define L{L}_M    {M[n]}\n")
        f.write(f"#define L{L}_S    {S[n]}\n")
        f.write(f"#define L{L}_RELU {1 if n != 'fc3' else 0}\n")
        f.write(c_array("int8_t",  f"W{L}", W_q[n]))                   # [outputs][inputs]
        f.write(c_array("int32_t", f"B{L}", B_q[n]))
        f.write("\n")

# binary file layout (all little-endian):
#   "MNIQ"  count (uint32)
#   images  count x 784 int8      labels  count x uint8
#   a1      count x 64 int8       a2      count x 32 int8      a3  count x 12 int8
with open(APP / "mnist_test.bin", "wb") as f:
    f.write(b"MNIQ")
    f.write(np.uint32(len(y_test)).tobytes())
    f.write(x_test_q.astype(np.int8).tobytes())
    f.write(y_test.astype(np.uint8).tobytes())
    f.write(a1.tobytes())
    f.write(a2.tobytes())
    f.write(a3.tobytes())
print("wrote", APP / "npu_params.h", "and", APP / "mnist_test.bin")
