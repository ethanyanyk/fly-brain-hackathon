"""Print exactly what a controller receives: one bearing per frame, or nothing.

From the flybrain folder:   uv run python <path>/param_map/input_example.py
"""
import math
import param_map as p
from noise_sweep import World
from flybrain_models.pursuit_tasks import WORLD_SUBSTEPS


def main(loss=0.8, noise=10, start=1.0, stop=2.7):
    ep = [e for e in p.benchmark_set() if e.kind == "walk" and e.rig.fov_half_deg == 60][0]
    cam = p.camera([ep], loss, noise, None, 11)[0]
    az = World([cam]).run(p.Fly(), trace=True)["az"][:, 0]
    delay = round(cam.rig.delay_s / cam.rig.world_dt)
    fov = math.radians(cam.rig.fov_half_deg)
    print(f"{ep.name}, {loss:.0%} frames lost, {noise} deg noise (+ = left)")
    for k in range(round(start * 15), round(stop * 15)):
        j = k * WORLD_SUBSTEPS - delay
        true = math.degrees(az[j])
        seen = not cam.drop[k] and abs(az[j]) <= fov
        rep = f"{true + math.degrees(cam.noise[k]):+6.1f}" if seen else "  none"
        print(f"{k / 15:5.2f} s   true {true:+6.1f}   controller receives {rep}")


if __name__ == "__main__":
    main()
