"""Render an original camera dolly shot of a blue sphere and its tracking mask."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from video_io import write_video


def render(t):
    w, h = 1024, 576
    y, x = np.mgrid[:h, :w].astype(np.float32)
    f = 1.05 * w
    x, y = (x - w / 2) / f, (y - h / 2) / f
    eye_x = 0.48 * np.sin(np.pi * (t - 0.5))
    eye_y, eye_z, r = 1.85, 5.5, 0.68
    a = np.arctan((eye_y - r) / eye_z)
    ca, sa = np.cos(a), np.sin(a)
    dx, dy, dz = x, -sa - ca * y, -ca + sa * y
    floor_depth = eye_y / np.maximum(-dy, 1e-5)
    wall_depth = (eye_z + 3.5) / -dz
    floor = floor_depth < wall_depth
    depth = np.minimum(floor_depth, wall_depth)
    X, Y, Z = eye_x + dx * depth, eye_y + dy * depth, eye_z + dz * depth

    # Light oak with long grain and a soft contact shadow.
    grain = Z * 44 + 1.8*np.sin(X*1.4 + Z*4) + .4*np.sin(X*3 + Z*8)
    wood = .96 + .024*np.sin(grain) + .013*np.sin(3.1*grain + X) + .009*np.cos(9*grain)
    wood *= 1 - .22*np.exp(-((X-.43)**2/1.12 + (Z+.22)**2/.34))
    wood *= 1 - .54*np.exp(-(X*X + Z*Z)/.19)
    wood *= 1 - .64*np.exp(-(X*X + Z*Z)/.035)
    wall = .82 + .15*Y - .035*X
    slant = X + .62*Y
    wall *= 1 - .18*np.exp(-((slant+2.2)/.18)**2) - .17*np.exp(-((slant-3.6)/.22)**2)
    wall *= 1 - .12*np.exp(-Y*9)
    rgb = np.where(floor[:, :, None], wood[:, :, None] * [222, 179, 132],
                   wall[:, :, None] * [150, 184, 179])

    # Ray-sphere intersection, broad key light, edge light and reflected tabletop.
    b = dx * eye_x + dy * (eye_y-r) + dz * eye_z
    c = eye_x**2 + (eye_y-r)**2 + eye_z**2 - r*r
    disc = b*b - (1+x*x+y*y)*c
    hit = disc >= 0
    d = (-b[hit] - np.sqrt(disc[hit])) / (1+x[hit]**2+y[hit]**2)
    nx, ny, nz = (eye_x+d*dx[hit])/r, (eye_y-r+d*dy[hit])/r, (eye_z+d*dz[hit])/r
    light = np.clip(-.55*nx + .75*ny + .36*nz, 0, 1)
    rim = np.maximum(0, 1 - np.sqrt(disc[hit])/r)**3
    shine = np.maximum(0, -.34*nx + .56*ny + .756*nz)**55
    blue = (.44 + .66*light[:, None]) * [24, 106, 226]
    blue += shine[:, None]*[170, 164, 140] + rim[:, None]*[72, 78, 76]
    blue += np.maximum(0, -ny[:, None])**3 * [42, 27, 9]
    rgb[hit] = blue
    image = Image.fromarray(rgb.clip(0, 255).astype(np.uint8))
    left, top, right, bottom = Image.fromarray(hit).getbbox()
    mask = Image.new("L", (w, h))
    ImageDraw.Draw(mask).ellipse((left-52, top-98, right+52, bottom+36), fill=255)
    return image.resize((512, 288), Image.Resampling.LANCZOS), mask.resize((512, 288), Image.Resampling.NEAREST)


if __name__ == "__main__":
    demo = Path(__file__).resolve().parent / "demo"
    source, masks = zip(*(render(t) for t in np.linspace(0, 1, 17)))
    write_video(demo / "source.mp4", source, 12)
    write_video(demo / "mask.mp4", masks, 12)
