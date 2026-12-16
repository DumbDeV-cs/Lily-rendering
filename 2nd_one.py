import sys
import numpy as np
import matplotlib

SAVE = "--save" in sys.argv
if SAVE:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba, LinearSegmentedColormap

# --- Configuration ---
SEED = 42  # Change for a new organic arrangement
rng = np.random.default_rng(SEED)
BG = "#050811"

# Storage for all line segments
segments, colors, widths, progress_order = [], [], [], []
current_step = 0


def add_thread(x, y, c_start, c_end, width, alpha, step_offset=0):
    """Adds a multi-segment curve with a smooth color gradient along its length."""
    global current_step
    pts = np.column_stack([x, y])
    if len(pts) < 2:
        return

    # Break curve into individual segments for smooth gradient & progressive drawing
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    n_segs = len(segs)

    cmap = LinearSegmentedColormap.from_list("grad", [c_start, c_end])
    grad_colors = cmap(np.linspace(0, 1, n_segs))
    grad_colors[:, 3] = alpha * np.sin(np.linspace(0.15, np.pi - 0.15, n_segs)) ** 0.4

    segments.extend(segs)
    colors.extend(grad_colors)
    widths.extend([width] * n_segs)

    # Order determines when each segment appears during animation
    orders = current_step + step_offset + np.linspace(0, 1.0, n_segs)
    progress_order.extend(orders)


def bezier(p0, p1, p2, n=70):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * np.array(p0) + 2 * (1 - t) * t * np.array(p1) + t ** 2 * np.array(p2)


def draw_stem_and_foliage(base, head, step_base):
    global current_step
    current_step = step_base

    # Graceful S-curve stem
    ctrl = (
        (base[0] + head[0]) / 2 + rng.uniform(-1.3, 1.3),
        (base[1] + head[1]) / 2 + rng.uniform(-0.5, 0.5),
    )
    for i in range(9):
        jitter = rng.normal(0, 0.05, 2)
        p = bezier(base, np.array(ctrl) + jitter, head, n=80)
        add_thread(p[:, 0], p[:, 1], "#174d4d", "#45b89b", width=0.65, alpha=0.5, step_offset=i * 0.03)

    # Two alternating serrated/curved leaves per stem
    spine = bezier(base, ctrl, head, n=80)
    for idx, side in zip([28, 48], [-1, 1]):
        if rng.random() < 0.2:
            side *= -1
        start = spine[idx]
        length = rng.uniform(1.4, 2.0)
        tip = start + np.array([side * length, rng.uniform(0.6, 1.2)])

        # Central vein
        vein_ctrl = (start + tip) / 2 + np.array([-side * 0.2, 0.45])
        vein = bezier(start, vein_ctrl, tip, n=45)
        add_thread(vein[:, 0], vein[:, 1], "#2d8a7e", "#8ef0d0", width=0.7, alpha=0.65, step_offset=0.4)

        # Leaf blade threads
        for bend in np.linspace(-0.65, 0.65, 18):
            ctrl_leaf = (start + tip) / 2 + np.array([-side * bend * 0.7, bend * 1.35 + 0.2])
            p = bezier(start, ctrl_leaf, tip, n=45)
            add_thread(p[:, 0], p[:, 1], "#1d635d", "#6de0be", width=0.42, alpha=0.38, step_offset=0.45 + abs(bend) * 0.2)


def draw_flower(cx, cy, size, petals, palette, step_base):
    global current_step
    current_step = step_base
    turn = rng.uniform(0, 2 * np.pi)

    # 4 concentric layers from outer dark petals to bright inner highlights
    layers = [
        (1.05, palette[0], palette[1], 0.42, 26),
        (0.82, palette[1], palette[2], 0.48, 22),
        (0.58, palette[2], palette[3], 0.55, 18),
        (0.35, palette[3], "#ffffff", 0.60, 14),
    ]

    for layer_idx, (scale, c_in, c_out, alpha, density) in enumerate(layers):
        for k in range(petals):
            base_angle = turn + 2 * np.pi * (k + 0.5 * layer_idx) / petals
            petal_curl = rng.uniform(-0.18, 0.22)

            for w in np.linspace(-1, 1, density):
                t = np.linspace(0, 1, 55)
                # Ruffled edge profile
                ruffle = 1.0 + 0.06 * np.sin(w * 5 * np.pi) * (t ** 1.5)
                r = size * scale * t * (1 - 0.16 * (w ** 2) * t) * ruffle

                spread = (1.42 * np.pi / petals) * np.sin(np.pi * (t ** 0.85))
                ang = base_angle + w * spread + petal_curl * (t ** 2)

                px = cx + r * np.cos(ang)
                py = cy + r * np.sin(ang) * 0.92  # Slight perspective foreshortening

                # Outer edges of petals glow brighter
                edge_boost = 0.45 if abs(w) > 0.85 else 0.35
                add_thread(
                    px, py, c_in, c_out,
                    width=edge_boost,
                    alpha=alpha,
                    step_offset=layer_idx * 0.28 + abs(w) * 0.15
                )

    # Luminous stamen filaments & glowing pollen tips
    for i in range(110):
        a = rng.uniform(0, 2 * np.pi)
        r = size * 0.24 * np.sqrt(rng.uniform(0.05, 1.0))
        t = np.linspace(0, 1, 12)
        curve = np.sin(t * np.pi) * 0.08 * size
        sx = cx + r * t * np.cos(a) - curve * np.sin(a)
        sy = cy + (r * t * np.sin(a) + curve * np.cos(a)) * 0.92
        add_thread(sx, sy, "#ff9d3b", "#fff5b8", width=0.55, alpha=0.75, step_offset=1.15)


def draw_ribbon_knot(x0, y0, step_base):
    """Ties the stems together near the bottom with flowing silk threads."""
    global current_step
    current_step = step_base
    for i in range(16):
        dy = (i - 8) * 0.025
        t = np.linspace(-1, 1, 40)
        x = x0 + t * 0.65
        y = y0 + dy - 0.12 * np.cos(t * np.pi * 0.5)
        add_thread(x, y, "#4f7cff", "#c2e0ff", width=0.5, alpha=0.5, step_offset=0.1)

    # Flowing ribbon tails
    for side in [-1, 1]:
        for strand in range(8):
            offset = (strand - 4) * 0.03
            p0 = [x0 + side * 0.2, y0 + offset]
            p1 = [x0 + side * rng.uniform(0.9, 1.5), y0 - rng.uniform(0.8, 1.4)]
            p2 = [x0 + side * rng.uniform(0.5, 1.3), y0 - rng.uniform(2.2, 3.0)]
            curve = bezier(p0, p1, p2, n=50)
            add_thread(curve[:, 0], curve[:, 1], "#3b66f5", "#9ec5ff", width=0.45, alpha=0.42, step_offset=0.25)


# --- Build the Composition ---
bouquet = [
    # (x, y, size, petals, palette, animation_start_time)
    (-0.2, 3.7, 2.55, 7, ("#1a36b8", "#3273ff", "#70b5ff", "#d6eeff"), 0.6),   # Hero Sapphire Bloom
    (-2.8, 1.2, 1.85, 6, ("#4b23b5", "#7c4dff", "#b394ff", "#ede3ff"), 0.85),  # Amethyst Bloom
    (2.7, 1.6, 2.00, 5, ("#095d9e", "#1ca3de", "#6be0ff", "#dffaff"), 0.95),   # Cyan/Aquamarine Bloom
    (-1.4, -0.7, 1.45, 6, ("#1b499e", "#3d8bff", "#8cc4ff", "#e3f2ff"), 1.15), # Lower Accent Bloom
    (1.4, -0.4, 1.35, 5, ("#3a289c", "#6c5ce7", "#a29bfe", "#ebe8ff"), 1.25),  # Right Accent Bloom
]

knot_point = (0.0, -4.6)

for x, y, size, petals, pal, t_start in bouquet:
    base_pt = (x * 0.25 + rng.uniform(-0.15, 0.15), -7.3)
    draw_stem_and_foliage(base_pt, (x, y), step_base=0.0)
    draw_flower(x, y, size, petals, pal, step_base=t_start)

draw_ribbon_knot(knot_point[0], knot_point[1], step_base=0.5)

# Sort all segments by their growth timeline so threads draw smoothly from root to tip
sort_idx = np.argsort(progress_order)
segments = np.array(segments)[sort_idx]
colors = np.array(colors)[sort_idx]
widths = np.array(widths)[sort_idx]

# Subtle glow layer colors
glow_colors = colors.copy()
glow_colors[:, 3] *= 0.09

# Ambient floating light motes (fireflies/pollen)
n_motes = 65
mote_x = rng.uniform(-4.8, 4.8, n_motes)
mote_y = rng.uniform(-6.5, 7.2, n_motes)
mote_sizes = rng.uniform(4, 28, n_motes)
mote_phases = rng.uniform(0, 2 * np.pi, n_motes)

# --- Setup Figure & Rendering ---
fig = plt.figure(figsize=(6.5, 9.5), facecolor=BG)
ax = fig.add_axes([0, 0, 1, 1], facecolor=BG)
ax.set_xlim(-5.2, 5.2)
ax.set_ylim(-8.0, 8.0)
ax.axis("off")

# Soft radial background glow behind the main bouquet
bg_x = np.linspace(-5.2, 5.2, 200)
bg_y = np.linspace(-8.0, 8.0, 200)
BX, BY = np.meshgrid(bg_x, bg_y)
dist = np.sqrt((BX / 4.5) ** 2 + ((BY - 1.2) / 5.5) ** 2)
aura = np.exp(-dist ** 2 * 1.4)
ax.imshow(
    aura, extent=[-5.2, 5.2, -8.0, 8.0], origin="lower",
    cmap=LinearSegmentedColormap.from_list("aura", [BG, "#0d1a38"]),
    alpha=0.85, zorder=0
)

# Line collections: wide soft bloom + crisp thread core
outer_glow = LineCollection([], capstyle="round", zorder=1)
inner_glow = LineCollection([], capstyle="round", zorder=2)
core = LineCollection([], capstyle="round", zorder=3)

ax.add_collection(outer_glow)
ax.add_collection(inner_glow)
ax.add_collection(core)

motes_scatter = ax.scatter(
    mote_x, mote_y, s=mote_sizes, c="#9ecbff", alpha=0.0, edgecolors="none", zorder=4
)

title = ax.text(
    0, -7.65, "bioluminescent thread", color="#7aa7ff",
    ha="center", style="italic", fontsize=12, alpha=0.0, family="serif"
)

total_segs = len(segments)
FRAMES = 240


def update(frame):
    # Ease-out cubic curve for graceful deceleration as the bouquet finishes blooming
    t = (frame + 1) / FRAMES
    eased = 1 - (1 - t) ** 2.4
    count = int(total_segs * eased)

    segs = segments[:count]
    cols = colors[:count]
    g_cols = glow_colors[:count]
    w = widths[:count]

    outer_glow.set_segments(segs)
    outer_glow.set_color(g_cols)
    outer_glow.set_linewidth(w * 9.0)

    inner_glow.set_segments(segs)
    inner_glow.set_color(g_cols * [1, 1, 1, 1.8])
    inner_glow.set_linewidth(w * 3.5)

    core.set_segments(segs)
    core.set_color(cols)
    core.set_linewidth(w)

    # Gently drift & twinkle ambient motes
    drift_y = mote_y + np.sin(t * 4 + mote_phases) * 0.25
    drift_x = mote_x + np.cos(t * 3 + mote_phases) * 0.15
    motes_scatter.set_offsets(np.column_stack([drift_x, drift_y]))
    motes_scatter.set_alpha(min(0.35, t * 0.5))

    # Fade in signature title near the end
    if t > 0.65:
        title.set_alpha(min(0.85, (t - 0.65) * 2.5))

    return outer_glow, inner_glow, core, motes_scatter, title


if SAVE:
    update(FRAMES - 1)
    fig.savefig("bioluminescent_bouquet.png", dpi=220, facecolor=BG)
    print("Saved bioluminescent_bouquet.png")
else:
    anim = FuncAnimation(fig, update, frames=FRAMES, interval=25, blit=False, repeat=False)
    plt.show()
