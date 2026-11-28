"""Naive (nested loops) vs vectorised (im2col) convolution: same numbers, different speed."""
import copy
import time
import platform
from pathlib import Path
import numpy as np
from _style import plt, save, signed_rgb, FG, DIM, ACCENT
from _internals import load_best, backward_internals
from vanillamnist import dataset, NetworkStateManager, State
from vanillamnist.nn.module.conv import Conv

N = 500


class NaiveConv(Conv):
    """Loops from commit e1048c2, before vectorisation."""

    def _compute_output(self, x):
        out = np.zeros(self.output_shape_from_padded_input(x))
        for channel_out in range(out.shape[2]):
            kernel = self.weights[:, :, :, channel_out]
            for i in range(0, x.shape[0] - self.kernel_height + 1, self.stride):
                for j in range(0, x.shape[1] - self.kernel_width + 1, self.stride):
                    out[i // self.stride, j // self.stride, channel_out] += (
                        x[i:i + self.kernel_height, j:j + self.kernel_width, self.input_indices] * kernel).sum()
        out += self.bias
        return out

    def _backward(self, gradient):
        grad_in = np.zeros(self.x.shape)
        self.grad_weights = np.zeros_like(self.weights)
        for channel_out in range(self.output_channels):
            kernel = self.weights[:, :, :, channel_out]
            for i in range(0, self.x.shape[0] - self.kernel_height + 1, self.stride):
                for j in range(0, self.x.shape[1] - self.kernel_width + 1, self.stride):
                    g_out = gradient[i // self.stride, j // self.stride, channel_out]
                    grad_in[i:i + self.kernel_height, j:j + self.kernel_width, self.input_indices] += g_out * kernel
                    self.grad_weights[:, :, :, channel_out] += g_out * self.x[
                        i:i + self.kernel_height, j:j + self.kernel_width, self.input_indices]
        self.grad_bias = gradient
        return self.without_padding(grad_in)


def cpu_name():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown CPU"


vec = load_best()
naive = copy.deepcopy(vec)
for name in ("conv1", "conv2_1", "conv2_2", "conv2_3"):
    getattr(naive, name).__class__ = NaiveConv

images, labels = dataset.load_dataset(dataset.splits_preprocessed["test"])

# 1. same result?
rv, rn = backward_internals(vec, images[33], int(labels[33])), backward_internals(naive, images[33], int(labels[33]))
same = (np.allclose(rv["out"], rn["out"])
        and all(np.allclose(rv["grads"][k], rn["grads"][k]) for k in rv["grads"])
        and np.allclose(rv["grad_w_conv1"], rn["grad_w_conv1"]))
print(f"allclose={same}")
assert same


# 2. timing: forward and backward per sample (no weight update)
def bench(net):
    NetworkStateManager.set(State.TRAIN)
    tf = tb = 0.0
    for x, y in zip(images[:N], labels[:N]):
        t0 = time.perf_counter()
        _, _, g = net.forward(x, int(y))
        t1 = time.perf_counter()
        net.backward(g)
        tb += time.perf_counter() - t1
        tf += t1 - t0
    return 1e3 * tf / N, 1e3 * tb / N


bench(vec)  # warm-up
times = {"loops": bench(naive), "im2col": bench(vec)}
cpu = cpu_name()
for k, (f, b) in times.items():
    print(f"{k:7s} forward {f:.3f} ms  backward {b:.3f} ms  total {f + b:.3f} ms")
speedup = sum(times["loops"]) / sum(times["im2col"])
print(f"speedup x{speedup:.1f} on {cpu}")

# 3. figure
x = np.pad(images[33], ((2, 2), (2, 2), (0, 0)), constant_values=-1.0)  # conv1 pads with -1
cols = vec.conv1._im2col(x)                        # 25 x 64
W = vec.conv1.weights.reshape(-1, 12).T            # 12 x 25
out = W @ cols                                     # 12 x 64

fig = plt.figure(figsize=(10, 5.2))
gs = fig.add_gridspec(2, 5, width_ratios=[1.0, 0.08, 2.56, 0.08, 2.56], height_ratios=[1.25, 1],
                      hspace=0.25, wspace=0.08)
panels = [
    (gs[0, 0], signed_rgb(W), "kernels\n12 × 25"),
    (gs[0, 2], np.repeat(((cols + 1) / 2)[..., None], 3, -1), "patches (im2col)\n25 × 64"),
    (gs[0, 4], signed_rgb(out), "conv1 output\n12 × 64"),
]
for spec, img, title in panels:
    ax = fig.add_subplot(spec)
    ax.imshow(img, interpolation="nearest", aspect="equal")
    ax.set_title(title, fontsize=9, color=FG)
    ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
for spec, sym in ((gs[0, 1], "·"), (gs[0, 3], "=")):
    ax = fig.add_subplot(spec)
    ax.axis("off")
    ax.text(0.5, 0.5, sym, fontsize=18, ha="center", va="center", color=FG)

ax = fig.add_subplot(gs[1, :])
ylab = list(times)
f = np.array([times[k][0] for k in ylab])
b = np.array([times[k][1] for k in ylab])
ax.barh(ylab, f, color=DIM, height=0.5, label="forward")
ax.barh(ylab, b, left=f, color=ACCENT, height=0.5, label="backward")
for i, k in enumerate(ylab):
    ax.text(f[i] + b[i], i, f"  {f[i] + b[i]:.2f} ms", va="center", color=FG)
ax.set_xlabel(f"ms per training sample (forward + backward, mean of {N})")
ax.set_xlim(0, (f + b).max() * 1.18)
ax.invert_yaxis()
ax.grid(axis="y", visible=False)
ax.set_axisbelow(True)
ax.legend(loc="lower right")
ax.set_title(f"×{speedup:.1f}   ({cpu})", fontsize=9, color=FG, loc="left")
save(fig, "conv-compare.png")
