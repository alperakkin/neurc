import sys
from PIL import Image
import numpy as np
from neurc.matrix import Matrix
from neurc.network import Net
from neurc.utils import seed
from scipy import ndimage

# uv run mnist.py data/mnist examples/mnist/1.png
PATH = sys.argv[1]
IMAGE_PATH = sys.argv[2]


img = Image.open(IMAGE_PATH).convert("L")
a = np.array(img).astype(np.float32)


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


network = Net.load_model(path=PATH)

x_scale = float(1.0 / 255.0)
onehot = True
number_of_classes = 10  # MNIST classes (0-9)

input_matrix = Matrix((1, 784), canvas.reshape(1, 784))
input_matrix *= x_scale


raw_prediction = network.predict(input_matrix).to_numpy()
prediction = np.argmax(raw_prediction)


print(f"Number in the image is: {prediction}")
print("-"*20)
print("\n\n")
print(raw_prediction)
