from PIL import Image, ImageOps
import numpy as np
import sys


if len(sys.argv) < 2:
    print("Provide an image path!")
    exit(1)


img = Image.open(sys.argv[1]).convert("L")
img = ImageOps.invert(img)
img = img.resize((28, 28), Image.Resampling.LANCZOS)

pixels = np.array(img).flatten()
row = np.insert(pixels, 0, 0)

header_cols = ["label"] + \
    [f"{r}x{c}" for r in range(1, 29) for c in range(1, 29)]
header_str = ",".join(header_cols)


np.savetxt("examples/mnist/test.csv",
           [row], delimiter=",", fmt="%d", header=header_str, comments="")
