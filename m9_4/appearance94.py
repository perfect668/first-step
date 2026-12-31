"""Compare H1 mesh topology, M7 albedo and depth before and after studio lighting.

This reads the recorded trajectory only. Both depth passes use one camera and
the two independently solved finger transforms at the same physical step.
"""

from pathlib import Path
import argparse
import numpy as np
from appearance7 import Rig
from core94 import HERE, PROJECT, Z, read, dump, sha
from metrology94 import actual
from render import library, blanket
from shots import raster
from studio94 import Replay, VIEW, FINISH


def inspect(tag):
    root = Z / tag
    view = Replay(root, 2)
    c = view.cam
    ref = Rig(c.room, view.raw["j"], np.zeros(len(view.raw["j"])))
    assert ref.colors == view.appearance and ref.finish == FINISH
    nfaces = 0
    for (name, v, (points, faces)), (old, v0, (points0, faces0)) in zip(
        c.geom, ref.links, strict=True
    ):
        assert old == name
        np.testing.assert_array_equal(v0, v)
        np.testing.assert_array_equal(faces0, faces)
        np.testing.assert_array_equal(points0[:, :11], points[:, :11])
        nfaces += len(faces)
    source = read(Z / "environment.json")["assets"]
    original = read(PROJECT / "m4/evidence/assets.json")
    care = Path(c.room.cfg["care_root"])
    h1 = {k: h for k, h in source.items() if k.startswith("assets/h1/")}
    assert len(h1) == 106
    for k, h in h1.items():
        assert sha(care / k) == original[k] == h, k
    cam = c.main
    studio = cam.lib
    results = []
    for event in read(root / "steps.json")["events"]:
        if event["phase"] not in {
            "S0",
            "close",
            "proof",
            "place",
            "S1",
            "re_close",
            "re_proof",
            "re_hold",
            "S2",
        }:
            continue
        i = int(event["tick"]) - view.t0
        _, F, _ = actual(view.raw["pose"][i], view.mesh["com"], view.mesh["rest_link"])
        cloth = blanket(c.room, view.raw["q"][i])
        images = []
        for lib, geom in [(library(), ref.links), (studio, c.geom)]:
            cam.lib = lib
            depth = cam.cache.copy()
            raster(cam, cloth, depth, cam.shadow, 0)
            for key, v, g in geom:
                transform = (
                    F[0]
                    if key == "R_gripper_link1"
                    else F[1]
                    if key == "R_gripper_link2"
                    else c.H[key][i]
                )
                g[0][:, :3] = v @ transform[:3, :3].T + transform[:3, 3]
                raster(cam, g, depth, cam.shadow, 0)
            images.append(depth)
        changed = int(np.count_nonzero(images[0][:, :, 0] != images[1][:, :, 0]))
        err = float(np.max(np.abs(images[0][:, :, 0] - images[1][:, :, 0])))
        assert err <= 1.0e-6
        arm = images[1][:, :, 1] < 0
        assert arm.sum() > 50
        results.append(
            dict(
                phase=event["phase"],
                tick=event["tick"],
                changed_z_samples=changed,
                samples=int(arm.size),
                max_z_delta_m=err,
                arm_samples=int(arm.sum()),
            )
        )
        print(event["phase"], event["tick"], changed, err, flush=True)
    return dict(
        tag=tag,
        materials=FINISH,
        links=view.appearance,
        camera=VIEW,
        cad_triangles=nfaces,
        visual_parts=len(c.geom),
        asset_files=len(h1),
        compared_meshes=sum(k.endswith(".stl") for k in h1),
        depth=results,
        reference="M7 Rig, same transform, same camera, M4 rasterizer",
        source=sha(root / "raw.npz"),
        motion=sha(root / "motion.npz"),
        studio=sha(HERE / "studio94.py"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("va00", "va01", "va02", "va03"), default="va03", nargs="?")
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O")
    result = inspect(args.case)
    dst = Z / args.case / "appearance.json"
    if dst.exists():
        assert result == read(dst)
    else:
        dump(dst, result)
    print(sha(dst), flush=True)
