from PIL import Image
import numpy as np
from scipy import ndimage
import sys

path = sys.argv[1]
img = Image.open(path).convert("L")
a = np.array(img).astype(np.float32)


ys, xs = np.where(a > 20)
a = a[ys.min():ys.max()+1, xs.min():xs.max()+1]


h, w = a.shape
s = 20.0 / max(h, w)
img = Image.fromarray(a.astype(np.uint8)).resize(
    (max(1, round(w*s)), max(1, round(h*s))), Image.Resampling.LANCZOS)


canvas = np.zeros((28, 28), dtype=np.float32)
r = (28 - img.size[1]) // 2
c = (28 - img.size[0]) // 2
canvas[r:r+img.size[1], c:c+img.size[0]] = np.array(img)


cy, cx = ndimage.center_of_mass(canvas)
canvas = ndimage.shift(canvas, (14 - cy, 14 - cx), order=1)

# Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8)).save("preview.png")

row = np.insert(canvas.flatten().round().astype(int), 0, 0)
header = ",".join(
    ["label"] + [f"{r}x{c}" for r in range(1, 29) for c in range(1, 29)])
path = path.replace(".png", ".csv")
np.savetxt(path, [row], delimiter=",", fmt="%d",
           header=header, comments="")
