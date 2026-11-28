"""Replay the recorded demo GIFs through the best model and show what each layer sees.

The drawing is read back from each recorded frame (28x28 grid of 21 px cells),
preprocessed exactly like the app does, and passed through LeNet-1.
"""
from pathlib import Path
import numpy as np
import matplotlib
from PIL import Image, ImageDraw, ImageFont, ImageSequence
from _internals import load_best, forward_internals
from vanillamnist.nn.lenet1 import LeNet1

SOURCES = {
    "demo/1-digits0to9.gif": "demo-digits.gif",
    "demo/2-dotted.gif": "demo-dotted.gif",
    "demo/3-transitions.gif": "demo-transitions.gif",
}
OUT_DIR = Path("docs/img")
STEP = 3                      # keep every 3rd recorded frame
CANVAS_X0, CANVAS_Y0, CELL = 1, 89, 21   # drawing area inside the recorded window
BAR_Y = 60                    # a row inside the app's own 0-9 prediction bar
CROP = (0, 28, 590, 708)      # prediction bar + canvas + clear button, no title bar / preview box
SCALE = 0.5                   # recorded window is shown at half size

BG, FG, DIM, GAP = (0, 0, 0), (230, 230, 230), (128, 128, 128), (48, 48, 48)
ACCENT = tuple(int(255 * c) for c in matplotlib.colors.to_rgb("#ff7f0e"))
# fixed palette: 64 greys + the accent, so the accent survives quantisation
_pal = [v for g in np.linspace(0, 255, 64).astype(int) for v in (g, g, g)] + list(ACCENT)
PALETTE = Image.new("P", (1, 1))
PALETTE.putpalette(_pal + [0] * (768 - len(_pal)))
FONT = ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSansMono.ttf"), 11)


def read_drawing(frame):
    a = np.asarray(frame.convert("L"), dtype=float)
    ys = CANVAS_Y0 + CELL * np.arange(28) + CELL // 2
    xs = CANVAS_X0 + CELL * np.arange(28) + CELL // 2
    cells = np.stack([[a[y - 2:y + 3, x - 2:x + 3].mean() for x in xs] for y in ys])
    return Image.fromarray(np.where(cells > 200, 255, 0).astype(np.uint8), mode="L")


def app_prediction(frame):
    """argmax of the app's own prediction bar (brightness of each digit cell)."""
    a = np.asarray(frame.convert("L"), dtype=float)
    w = 588 / 10
    vals = [a[BAR_Y - 3:BAR_Y + 3, int(i * w) + 3:int(i * w) + 10].mean() for i in range(10)]
    return int(np.argmax(vals)), max(vals)


def to_gray(v):
    return np.clip((np.asarray(v) + 1) * 127.5, 0, 255).astype(np.uint8)


def paste_map(canvas, arr, x, y, s):
    img = Image.fromarray(to_gray(arr), mode="L").resize((arr.shape[1] * s, arr.shape[0] * s), Image.NEAREST)
    canvas.paste(img.convert("RGB"), (x, y))


def paste_mosaic(canvas, maps, x, y, s, rows=3, cols=4):
    h, w, _ = maps.shape
    d = ImageDraw.Draw(canvas)
    d.rectangle([x - 1, y - 1, x + cols * (w * s + 1) - 1, y + rows * (h * s + 1) - 1], fill=GAP)
    for k in range(maps.shape[2]):
        r, c = divmod(k, cols)
        paste_map(canvas, maps[:, :, k], x + c * (w * s + 1), y + r * (h * s + 1), s)


def render(frame, act):
    win = frame.convert("RGB").crop(CROP)
    win = win.resize((int(win.width * SCALE), int(win.height * SCALE)), Image.LANCZOS)
    W, H = win.width + 440, win.height
    img = Image.new("RGB", (W, H), BG)
    img.paste(win, (0, 0))
    d = ImageDraw.Draw(img)
    x0 = win.width + 24

    def label(x, y, t, col=FG):
        d.text((x, y), t, font=FONT, fill=col)

    # row 1: input -> H1 -> H2
    y = 20
    label(x0, y, "input 16×16")
    paste_map(img, act["input"][:, :, 0], x0, y + 19, 5)
    label(x0 + 96, y + 50, "→", DIM)
    label(x0 + 112, y, "H1 12@8×8")
    paste_mosaic(img, act["h1"], x0 + 112, y + 19, 4)
    label(x0 + 253, y + 50, "→", DIM)
    label(x0 + 270, y, "H2 12@4×4")
    paste_mosaic(img, act["h2"], x0 + 270, y + 19, 6)

    # row 2: H3 -> output
    y = 148
    label(x0, y, "H3 30")
    paste_mosaic(img, act["h3"].reshape(6, 5, 1), x0, y + 19, 14, rows=1, cols=1)
    label(x0 + 80, y + 50, "→", DIM)
    label(x0 + 100, y, "output (tanh)")
    out = act["out"]
    pred = int(np.argmax(out))
    bx, by, bw, step = x0 + 116, y + 18, 190, 14
    d.line([bx + bw // 2, by - 2, bx + bw // 2, by + 10 * step], fill=GAP)
    for i, v in enumerate(out):
        yy = by + i * step
        col = ACCENT if i == pred else DIM
        label(bx - 14, yy - 1, str(i), ACCENT if i == pred else FG)
        x_mid = bx + bw // 2
        x_end = x_mid + int(v * bw / 2)
        d.rectangle([min(x_mid, x_end), yy + 2, max(x_mid, x_end), yy + 10], fill=col)
        label(bx + bw + 6, yy - 1, f"{v:+.2f}", col)
    label(bx - 4, by + 10 * step + 2, "-1" + " " * 13 + "0" + " " * 13 + "+1", DIM)
    return img


def make(src, dst, net):
    frames, durs, agree, checked = [], [], 0, 0
    rec = [(f.copy(), f.info.get("duration", 40)) for f in ImageSequence.Iterator(Image.open(src))]
    # The cursor and the grey brush preview hide some white cells. Strokes only add
    # pixels until "Clear", so keep cells from earlier frames unless the canvas emptied.
    drawings, state = [], np.zeros((28, 28), bool)
    for frame, _ in rec:
        cur = np.asarray(read_drawing(frame)) > 0
        state = cur if cur.sum() < 0.5 * state.sum() else (state | cur)
        drawings.append(Image.fromarray(state.astype(np.uint8) * 255, mode="L"))
    for i in range(0, len(rec), STEP):
        frame = rec[i][0]
        drawing = drawings[i]
        act = forward_internals(net, LeNet1.preprocess(drawing))
        app_pred, app_max = app_prediction(frame)
        if np.asarray(drawing).any() and app_max > 60:  # skip empty canvas / unlit bar
            checked += 1
            agree += app_pred == int(np.argmax(act["out"]))
        frames.append(render(frame, act).quantize(palette=PALETTE, dither=Image.Dither.NONE))
        durs.append(sum(d for _, d in rec[i:i + STEP]))
    out = OUT_DIR / dst
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durs, loop=0, optimize=True)
    print(f"{out}: {len(frames)} frames, {out.stat().st_size / 1e6:.1f} MB, "
          f"prediction matches recorded app in {agree}/{checked} frames")


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    net = load_best()
    for src, dst in SOURCES.items():
        make(src, dst, net)
