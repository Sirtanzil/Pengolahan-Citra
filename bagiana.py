import cv2, numpy as np, matplotlib.pyplot as plt
from skimage import exposure, data, img_as_ubyte
from skimage.measure import shannon_entropy

img = img_as_ubyte(data.camera())
eq = cv2.equalizeHist(img)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(img)

def rms_contrast(im): return np.std(im.astype(np.float32))

for title, im in [('Original', img), ('Equalized', eq), ('CLAHE', clahe)]:
    plt.figure(); plt.imshow(im, cmap='gray')
    plt.title(f'{title} | Entropy={shannon_entropy(im):.3f} | RMS Contrast={rms_contrast(im):.2f}')
    plt.axis('off')
    plt.figure(); plt.hist(im.ravel(), bins=256, range=(0,255)); plt.title(f'Histogram {title}')
plt.show()