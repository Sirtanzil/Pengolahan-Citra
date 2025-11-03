import cv2, numpy as np
import matplotlib.pyplot as plt

img = cv2.imread('image5.jpg', cv2.IMREAD_GRAYSCALE)

def adjust(img, alpha=1.0, beta=0):
    return cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

variants = [(1.0,0), (1.0,50), (1.5,0), (1.5,50)]
for a,b in variants:
    out = adjust(img, a, b)
    plt.figure(); plt.imshow(out, cmap='gray'); plt.title(f'alpha={a}, beta={b}'); plt.axis('off')
    # Histogram (ditampilkan terpisah sesuai panduan)
    plt.figure(); plt.hist(out.ravel(), bins=256, range=(0,255)); plt.title(f'Histogram alpha={a}, beta={b}'); plt.xlabel('Intensitas'); plt.ylabel('Frekuensi')

plt.show() 