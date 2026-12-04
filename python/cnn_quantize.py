import numpy as np
import torch
from pathlib import Path
from torchvision import datasets, transforms

HERE = Path(__file__).parent

# the CNN runs on the same mini-NPU as the MLP. The convolution is turned into a matrix multiply (im2col):
# every 3x3 patch of the image becomes one input vector of 9 values (padded to 12, so 3 K-blocks), and the
# 16 filters are the 16 outputs (4 jobs). Max pooling is done on the ARM. The fully connected layers are
# the same kind of job as in the MLP.

# first, we load the trained float weights
sd = torch.load(HERE / "cnn_float.pt", weights_only=True)
W = {"conv": sd["conv.weight"].numpy().reshape(16, 9),      # filter f, tap (row * 3 + column)
     "fc1": sd["fc1.weight"].numpy(),                        # (64, 2704)
     "fc2": sd["fc2.weight"].numpy()}                        # (10, 64)
B = {"conv": sd["conv.bias"].numpy(), "fc1": sd["fc1.bias"].numpy(), "fc2": sd["fc2.bias"].numpy()}

# pad: the conv taps from 9 to 12 (zero weights), fc2 from 10 to 12 outputs (zero weights and bias)
W["conv"] = np.hstack([W["conv"], np.zeros((16, 3), dtype=np.float32)])
W["fc2"] = np.vstack([W["fc2"], np.zeros((2, 64), dtype=np.float32)])
B["fc2"] = np.concatenate([B["fc2"], np.zeros(2, dtype=np.float32)])


# im2col: (N, 28, 28) -> (N * 676, 12), one row per 3x3 patch (row-major positions), 3 zero pads at the end
def im2col(imgs):
    n = imgs.shape[0]
    cols = np.zeros((n, 26, 26, 12), dtype=imgs.dtype)
    for r in range(3):
        for c in range(3):
            cols[:, :, :, r * 3 + c] = imgs[:, r:r + 26, c:c + 26]
    return cols.reshape(n * 676, 12)


# max pool 2x2 on (N, 26, 26, 16) -> (N, 13, 13, 16)
def maxpool(a):
    n = a.shape[0]
    return a.reshape(n, 13, 2, 13, 2, 16).max(axis=(2, 4))


# flatten like PyTorch: channel, row, column
def flatten(p):
    return p.transpose(0, 3, 1, 2).reshape(p.shape[0], 16 * 13 * 13)


# then, we load the MNIST images (pixels 0.0 .. 1.0)
test_set = datasets.MNIST(root=HERE / "data", train=False, download=False, transform=transforms.ToTensor())
train_set = datasets.MNIST(root=HERE / "data", train=True, download=False, transform=transforms.ToTensor())
x_test = (test_set.data.numpy() / 255.0).astype(np.float32)          # (10000, 28, 28)
y_test = test_set.targets.numpy()
x_cal = (train_set.data.numpy()[:5000] / 255.0).astype(np.float32)   # calibration images


# the float model in numpy, to check the export and to calibrate
def float_model(x):
    n = x.shape[0]
    c = np.maximum(im2col(x) @ W["conv"].T + B["conv"], 0).reshape(n, 26, 26, 16)
    p = flatten(maxpool(c))
    h = np.maximum(p @ W["fc1"].T + B["fc1"], 0)
    return c, p, h, h @ W["fc2"].T + B["fc2"]


# inputs to INT8, scale 1/127 (pixels 0 .. 127)
S_X = 1 / 127
x_test_q = np.round(x_test / S_X).astype(np.int8)

# weights to INT8, one scale per layer: the biggest weight becomes 127
S_W, W_q = {}, {}
for n in ["conv", "fc1", "fc2"]:
    S_W[n] = np.abs(W[n]).max() / 127
    W_q[n] = np.clip(np.round(W[n] / S_W[n]), -127, 127).astype(np.int8)

# calibration: the biggest output of each layer on the training images becomes 127.
# max pooling keeps the conv's scale, so fc1's input scale is the conv's output scale.
c, p, h, o = float_model(x_cal)
S_Y = {"conv": np.abs(c).max() / 127, "fc1": np.abs(h).max() / 127, "fc2": np.abs(o).max() / 127}
S_IN = {"conv": S_X, "fc1": S_Y["conv"], "fc2": S_Y["fc1"]}

# INT32 biases and M / S for the PPU, the same rule as mlp_quantize.py
B_q, M, S = {}, {}, {}
for n in ["conv", "fc1", "fc2"]:
    unit = S_IN[n] * S_W[n]
    B_q[n] = np.round(B[n] / unit).astype(np.int32)
    m = unit / S_Y[n]
    S[n] = max(s for s in range(51) if round(m * 2**s) <= 65535)
    M[n] = round(m * 2**S[n])
    print(f"{n}: M {M[n]}  S {S[n]}  (m {m:.7f}, M/2^S {M[n] / 2**S[n]:.7f})  bias {B_q[n].min()} .. {B_q[n].max()}")


# GOLDEN MODEL: one NPU layer, exactly the hardware's integer math (same as mlp_quantize.py)
def npu_layer(x_q, w_q, b_q, M, S, relu):
    acc = x_q.astype(np.int64) @ w_q.astype(np.int64).T
    y = (acc + b_q) * M
    y = (y + (1 << (S - 1))) >> S
    if relu:
        y = np.maximum(y, 0)
    return np.clip(y, -128, 127).astype(np.int8)


def golden(xq):
    n = xq.shape[0]
    c = npu_layer(im2col(xq), W_q["conv"], B_q["conv"], M["conv"], S["conv"], True).reshape(n, 26, 26, 16)
    p = flatten(maxpool(c))                                         # on the ARM
    h = npu_layer(p, W_q["fc1"], B_q["fc1"], M["fc1"], S["fc1"], True)
    o = npu_layer(h, W_q["fc2"], B_q["fc2"], M["fc2"], S["fc2"], False)
    return p, h, o


p_q, h_q, o_q = golden(x_test_q)
pred_int8 = o_q[:, :10].argmax(axis=1)
pred_float = float_model(x_test)[3][:, :10].argmax(axis=1)
acc_float = (pred_float == y_test).mean() * 100
acc_int8 = (pred_int8 == y_test).mean() * 100
print(f"float accuracy {acc_float:.2f} %   int8 accuracy {acc_int8:.2f} %   drop {acc_float - acc_int8:.2f} %")
print(f"int8 and float agree on {(pred_int8 == pred_float).mean() * 100:.2f} % of images")

# last, we export for the board program (sw/cnn/)
APP = HERE.parent / "sw" / "cnn"
APP.mkdir(exist_ok=True)


def c_array(ctype, name, arr):
    row = lambda r: "{ " + ", ".join(str(int(v)) for v in r) + " }"
    body = row(arr) if arr.ndim == 1 else "{\n" + ",\n".join("    " + row(r) for r in arr) + "\n}"
    dims = "".join(f"[{d}]" for d in arr.shape)
    return f"static const {ctype} {name}{dims} = {body};\n"


with open(APP / "cnn_params.h", "w") as f:
    f.write("// generated by python/cnn_quantize.py - do not edit\n")
    f.write("// conv 3x3 1->16 (taps padded 9 -> 12) + ReLU, max pool 2x2, 2704 -> 64 (ReLU) -> 12 (10 + 2 padding)\n")
    f.write("#include <stdint.h>\n\n")
    f.write(f"#define GOLDEN_ACCURACY_X100 {round(acc_int8 * 100)}\n\n")
    for n, L, k, o, relu in [("conv", "C", 12, 16, 1), ("fc1", "F1", 2704, 64, 1), ("fc2", "F2", 64, 12, 0)]:
        f.write(f"#define {L}_IN   {k}\n#define {L}_OUT  {o}\n#define {L}_M    {M[n]}\n")
        f.write(f"#define {L}_S    {S[n]}\n#define {L}_RELU {relu}\n")
        f.write(c_array("int8_t", f"W{L}", W_q[n]))
        f.write(c_array("int32_t", f"B{L}", B_q[n]))
        f.write("\n")

# binary file (little-endian):
#   "CNNQ"  count (uint32)  n_pool (uint32: images that have golden pooled outputs)
#   images  count x 784 int8      labels  count x uint8
#   pooled  n_pool x 2704 int8    fc1  count x 64 int8    fc2  count x 12 int8
N_POOL = 1000
with open(APP / "cnn_test.bin", "wb") as f:
    f.write(b"CNNQ")
    f.write(np.uint32(len(y_test)).tobytes())
    f.write(np.uint32(N_POOL).tobytes())
    f.write(x_test_q.reshape(-1, 784).tobytes())
    f.write(y_test.astype(np.uint8).tobytes())
    f.write(p_q[:N_POOL].tobytes())
    f.write(h_q.tobytes())
    f.write(o_q.tobytes())
print("wrote", APP / "cnn_params.h", "and", APP / "cnn_test.bin")
