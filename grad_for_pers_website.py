from gradients import generate_gradient, save_image, add_grain
from pathlib import Path
import numpy as np
import os


def generate_assets():
    out_dir = Path(os.getcwd()) / "assets"
    os.makedirs(out_dir, exist_ok=True)

    # Pride color codes (9 colors) to use with a single set of random positions
    pride_colors = [
        (213, 45, 0),
        (239, 118, 39),
        (255, 154, 86),
        (209, 98, 164),
        (181, 86, 144),
        (163, 2, 98),
        (91, 206, 250),
        (245, 169, 184),
        (255, 255, 255),
    ]

    images = []

    rng = np.random.RandomState()
    for _ in range(10):
        pts = rng.rand(len(pride_colors), 2)
        seeds_all = [
            (float(x), float(y), (int(c[0]), int(c[1]), int(c[2])))
            for (x, y), c in zip(pts, pride_colors)
        ]

        images.append(
            generate_gradient(
                seeds_all,
                size=(2560, 1080),
                method="rbf",
                kernel="gaussian",
                sigma=0.32,
            )
        )

    images = [
        add_grain(out, amount=0.03, mode="gaussian", monochrome=True) for out in images
    ]

    for i, out in enumerate(images):
        save_image(out, out_dir / f"_{i}.png")


generate_assets()
