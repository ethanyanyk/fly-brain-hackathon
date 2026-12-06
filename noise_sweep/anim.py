import math
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge, Polygon
from PIL import Image
from flybrain_models.pursuit_tasks import Rig, make_episode, benchmark_set
from noise_sweep import World, Fly, Simple, harsher

bad = dict(noise_deg=15, shake_deg=15, dropout=0.3)
gains = [-18512, 14221, -8973, 13856, -8743, -46500, -14221, -13856, -6544, 5516]
w = World(harsher(benchmark_set(), seed=11, **bad))
scores = [w.run(Fly("rewired", s, g))["mae_deg"] for s, g in enumerate(gains)]
mid = int(np.argsort(scores)[len(scores) // 2])
print("typical shuffle:", mid, np.round(scores, 1))

ep = make_episode("walk", np.random.default_rng(0), Rig(fov_half_deg=60), duration=20)
ep = harsher([ep], seed=11, **bad)[0]
models = [("Fly wiring", "#2a78d6", Fly()), ("Shuffled wiring", "#eb6834", Fly("rewired", mid, gains[mid])),
          ("Simple rule", "#1b1b1a", Simple(6.086439774215445))]
runs = []
for name, col, m in models:
    az = World([ep]).run(m, trace=True)["az"][:, 0]
    runs.append((name, col, az))
    print(name, "mean error on this run: %.1f" % np.degrees(np.abs(az)).mean())

dt = ep.rig.world_dt
frames = []
fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.8), facecolor="white")
for i in range(0, len(ep.t), 15):  # 10 pictures per simulated second
    for ax, (name, col, az) in zip(axes, runs):
        ax.clear(); ax.set_aspect("equal"); ax.set_xlim(-1.25, 1.25); ax.set_ylim(-1.25, 1.25); ax.axis("off")
        theta = ep.theta[i]; h = theta - az[i]
        pt = lambda b, r: (-r * math.sin(b), r * math.cos(b))  # + bearing = left
        deg = 90 + math.degrees(h)
        ax.add_patch(Wedge((0, 0), 1.1, deg - 60, deg + 60, color=col, alpha=0.10))
        ax.add_patch(Polygon([pt(h, .32), pt(h + 2.5, .22), pt(h - 2.5, .22)], color=col))
        ax.plot(*zip((0, 0), pt(h, .95)), color=col, lw=1.2)
        ax.plot(*pt(theta, .95), "o", ms=13, color="#d62f4b")
        k = i // 10; j = i - round(ep.rig.delay_s / dt)
        if j >= 0 and not ep.drop[k] and abs(az[j]) <= math.radians(60):
            seen = h + az[j] + ep.noise[k]
            ax.plot(*pt(seen, .95), "x", ms=10, mew=2, color="#777")
        err = np.degrees(np.abs(az[: i + 1])).mean()
        ax.set_title(f"{name}\naverage error so far: {err:.0f} deg", fontsize=10)
    fig.suptitle(f"Simulated dog, bad camera.  Red = target, grey x = what the camera reports.  t = {ep.t[i]:4.1f} s", fontsize=9.5)
    fig.tight_layout(); fig.canvas.draw()
    frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
frames[0].save("dog_bad_camera.gif", save_all=True, append_images=frames[1:], duration=100, loop=0, optimize=True)
