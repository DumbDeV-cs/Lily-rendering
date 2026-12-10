import sys
import numpy as np
import matplotlib
SAVE = "--save" in sys.argv
if SAVE:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection

SEED = 7            # change for a different bouquet
rng = np.random.default_rng(SEED)
BG = "#070b18"

threads, colors, widths = [], [], []

def add(x, y, color, width, alpha):
    threads.append(np.column_stack([x, y]))
    colors.append(matplotlib.colors.to_rgba(color, alpha))
    widths.append(width)

def bezier(p0, p1, p2, n=60):
    t = np.linspace(0, 1, n)[:, None]
    return (1-t)**2*np.array(p0) + 2*(1-t)*t*np.array(p1) + t**2*np.array(p2)

def stem(base, head):
    mid = ((base[0]+head[0])/2 + rng.uniform(-1, 1), (base[1]+head[1])/2)
    for _ in range(6):
        p = bezier(base, mid + rng.normal(0, .06, 2), head)
        add(p[:, 0], p[:, 1], "#2f8f83", .7, .55)
    # one leaf partway up the stem
    start = bezier(base, mid, head)[25]
    side = rng.choice([-1, 1])
    tip = start + [side*1.4, .7]
    for bend in np.linspace(-.5, .5, 14):
        p = bezier(start, (start+tip)/2 + [-side*bend*.6, bend*1.4], tip)
        add(p[:, 0], p[:, 1], "#3fae98", .5, .45)

def flower(cx, cy, size, petals, palette):
    turn = rng.uniform(0, 2*np.pi)
    for layer, (scale, color) in enumerate(zip((1.0, .72, .45), palette)):
        for k in range(petals):
            a = turn + 2*np.pi*(k + .5*layer)/petals
            for w in np.linspace(-1, 1, 22):          # threads in one petal
                t = np.linspace(0, 1, 60)
                r = size*scale*t*(1 - .12*w*w*t)
                ang = a + w*(1.35*np.pi/petals)*np.sin(np.pi*t*.88)
                ang += .12*t*t                         # slight curl
                add(cx + r*np.cos(ang), cy + r*np.sin(ang)*.9, color, .55, .5)
    for _ in range(90):                                # pollen centre
        a, r = rng.uniform(0, 2*np.pi), size*.2*np.sqrt(rng.uniform())
        add([cx, cx + r*np.cos(a)], [cy, cy + r*np.sin(a)*.9], "#ffd98a", .6, .7)

heads = [(0, 3.2, 2.5, 7), (-2.9, .6, 1.7, 6), (2.8, 1.1, 1.9, 5)]
palettes = [("#2b59ff", "#4f9dff", "#bfe4ff"),
            ("#6a45e0", "#9b7bff", "#e0d4ff"),
            ("#0f7fc4", "#35c3f0", "#d2f6ff")]
for (x, y, s, n), pal in zip(heads, palettes):
    stem((x*.12, -7.5), (x, y))
    flower(x, y, s, n, pal)

fig = plt.figure(figsize=(6, 9), facecolor=BG)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(-5.4, 5.4); ax.set_ylim(-8, 8.2); ax.axis("off")

glow = LineCollection([], capstyle="round")
core = LineCollection([], capstyle="round")
ax.add_collection(glow); ax.add_collection(core)
faint = [(r, g, b, a*.08) for r, g, b, a in colors]
title = ax.text(0, -7.75, "blue thread", color="#8fb8ff", ha="center",
                style="italic", fontsize=13)

def draw(count):
    glow.set_segments(threads[:count]); core.set_segments(threads[:count])
    glow.set_color(faint[:count]); core.set_color(colors[:count])
    glow.set_linewidth([w*6 for w in widths[:count]])
    core.set_linewidth(widths[:count])
    return glow, core

FRAMES = 200
anim = FuncAnimation(fig, lambda i: draw(int(len(threads)*(i+1)/FRAMES)),
                     frames=FRAMES, interval=30, repeat=False)

if SAVE:
    draw(len(threads))
    fig.savefig("thread_flowers.png", dpi=150, facecolor=BG)
else:
    plt.show()
#kinda ok
