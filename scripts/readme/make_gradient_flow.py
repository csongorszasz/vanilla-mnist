"""Forward activations and backward gradients for one real, misclassified test image."""
import numpy as np
from matplotlib.patches import ConnectionPatch
from _style import plt, save, signed_rgb, FG, DIM, FAINT, ACCENT
from _internals import load_best, forward_internals, backward_internals
from vanillamnist import dataset

GAP = np.array([0.19, 0.19, 0.19])  # FAINT as rgb


def mosaic(maps, rows, cols, to_rgb):
    """(h, w, c) -> one RGB image, maps laid out rows x cols with 1 px gaps."""
    h, w, c = maps.shape
    img = np.ones((rows * (h + 1) - 1, cols * (w + 1) - 1, 3)) * GAP
    rgb = to_rgb(maps)
    for k in range(c):
        r, q = divmod(k, cols)
        img[r * (h + 1):r * (h + 1) + h, q * (w + 1):q * (w + 1) + w] = rgb[:, :, k]
    return img


def gray(a):
    return np.repeat(((np.asarray(a) + 1) / 2)[..., None], 3, axis=-1).clip(0, 1)


def vec_grid(v, rows, cols):
    return v.reshape(rows, cols, 1)


images, labels = dataset.load_dataset(dataset.splits_preprocessed["test"])
net = load_best()
for idx, (x, y) in enumerate(zip(images, labels)):
    pred = int(np.argmax(forward_internals(net, x)["out"]))
    if pred != y:
        break
r = backward_internals(net, x, int(y))
assert int(np.argmax(r["out"])) == pred
A, G = r["acts"], r["grads"]
target = -np.ones(10)
target[y] = 1
print(f"test idx={idx} label={y} pred={pred} loss={r['loss']:.4f}")

fig = plt.figure(figsize=(11, 7))
gs = fig.add_gridspec(3, 5, width_ratios=[1.6, 2.4, 1.6, 0.9, 0.9], height_ratios=[1, 1, 0.55],
                      hspace=0.5, wspace=0.35)
top = [fig.add_subplot(gs[0, i]) for i in range(5)]
bot = [fig.add_subplot(gs[1, i]) for i in range(5)]

fwd = [
    ("input 16×16", gray(A["input"][:, :, 0])),
    ("H1 12 @ 8×8", mosaic(A["h1"], 3, 4, gray)),
    ("H2 12 @ 4×4", mosaic(A["h2"], 3, 4, gray)),
    ("H3 30", mosaic(vec_grid(A["h3"], 6, 5), 1, 1, gray)),
    ("out | target", np.concatenate([gray(A["out"])[:, None], np.ones((10, 1, 3)) * GAP,
                                     gray(target)[:, None]], axis=1)),
]
bwd_keys = ["input", "h1", "h2", "h3", "out"]
bwd_names = ["∂L/∂input", "∂L/∂H1", "∂L/∂H2", "∂L/∂H3", "∂L/∂out"]
# one linear scale shared by every gradient panel, so brightness is comparable across panels
VMAX = max(np.abs(g).max() for g in [*G.values(), r["grad_w_conv1"]])
to_rgb = lambda a: signed_rgb(a, VMAX)
print(f"shared gradient scale: ±{VMAX:.3f}")
bwd = []
for k, name in zip(bwd_keys, bwd_names):
    g = G[k]
    if k == "input":
        img = to_rgb(g[:, :, 0])
    elif k in ("h1", "h2"):
        img = mosaic(g, 3, 4, to_rgb)
    elif k == "h3":
        img = mosaic(vec_grid(g, 6, 5), 1, 1, to_rgb)
    else:
        img = to_rgb(g)[:, None]
    bwd.append((name, img))

for ax in top + bot:
    ax.grid(False)
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)

for ax, (t, img) in zip(top, fwd):
    ax.imshow(img, interpolation="nearest")
    ax.set_title(t, color=FG, fontsize=9)
for ax, (t, img) in zip(bot, bwd):
    ax.imshow(img, interpolation="nearest")
    ax.set_title(t, color=FG, fontsize=9)

for ax in (top[4], bot[4]):
    ax.set_yticks(range(10))
    ax.set_yticklabels(range(10), fontsize=7)
    ax.tick_params(length=0)
for t in (top[4].get_yticklabels()[y], bot[4].get_yticklabels()[y]):
    t.set_color(FG)
top[4].get_yticklabels()[pred].set_color(ACCENT)


def arrow(a, b, xa, xb, color):
    fig.add_artist(ConnectionPatch((xa, 0.5), (xb, 0.5), "axes fraction", "axes fraction",
                                   axesA=a, axesB=b, arrowstyle="-|>", color=color, lw=1))


for i in range(4):
    arrow(top[i], top[i + 1], 1.06, -0.06, DIM)
    arrow(bot[i + 1], bot[i], -0.06, 1.06, ACCENT)

# weight gradient of conv1: what SGD subtracts (times the learning rate)
gw = r["grad_w_conv1"][:, :, 0, :]  # 5x5x12
wax = fig.add_subplot(gs[2, 1])
wax.imshow(mosaic(gw, 2, 6, to_rgb), interpolation="nearest")
wax.set_title("∂L/∂W conv1  12 @ 5×5", color=FG, fontsize=9)
wax.set_xlabel("SGD step = −0.003 × this", color=DIM, fontsize=8)
wax.set_xticks([]), wax.set_yticks([]), wax.grid(False)
for sp in wax.spines.values():
    sp.set_visible(False)
fig.add_artist(ConnectionPatch((0.5, -0.12), (0.5, 1.25), "axes fraction", "axes fraction",
                               axesA=bot[1], axesB=wax, arrowstyle="-|>", color=ACCENT, lw=1))
# colour bar for the shared gradient scale
cax = fig.add_subplot(gs[2, 3:5])
ramp = np.linspace(-VMAX, VMAX, 256)
cax.imshow(to_rgb(np.tile(ramp, (12, 1))), extent=[-VMAX, VMAX, 0, 1], aspect="auto")
cax.set_yticks([]), cax.grid(False)
cax.set_xticks([-VMAX, 0, VMAX])
cax.set_xticklabels([f"−{VMAX:.2f}", "0", f"+{VMAX:.2f}"])
cax.set_title("gradient scale (all orange/white panels)", color=FG, fontsize=9)
cax.set_box_aspect(0.08)
for sp in cax.spines.values():
    sp.set_visible(False)
fig.text(0.07, 0.95, "forward", color=DIM, fontsize=9)
fig.text(0.07, 0.6, "backward", color=ACCENT, fontsize=9)
fig.suptitle(f"test image #{idx}   label {y}   predicted {pred}   loss {r['loss']:.3f}",
             color=FG, fontsize=10, y=1.0)
save(fig, "gradient-flow.png")
