import cv2
import numpy as np
import matplotlib.pyplot as plt

# Baca gambar berwarna
img = cv2.imread('image7.jpg').astype(np.float32)

# --- Normalisasi & Standardisasi ---
minmax = (img - img.min(axis=(0,1), keepdims=True)) / (
    img.max(axis=(0,1), keepdims=True) - img.min(axis=(0,1), keepdims=True) + 1e-8
)
mean = img.mean(axis=(0,1), keepdims=True)
std  = img.std(axis=(0,1), keepdims=True) + 1e-8
zscore = (img - mean) / std
standard = (img - img.mean()) / (img.std() + 1e-8)

# --- Tampilkan hasil ---
plt.figure(figsize=(10,6))

plt.subplot(1,3,1)
plt.imshow(cv2.cvtColor((minmax*255).astype(np.uint8), cv2.COLOR_BGR2RGB))
plt.title('Min-Max Normalization')
plt.axis('off')

plt.subplot(1,3,2)
plt.imshow(cv2.cvtColor(((zscore - zscore.min()) / (zscore.max()-zscore.min()) * 255).astype(np.uint8), cv2.COLOR_BGR2RGB))
plt.title('Z-Score Normalization')
plt.axis('off')

plt.subplot(1,3,3)
plt.imshow(cv2.cvtColor(((standard - standard.min()) / (standard.max()-standard.min()) * 255).astype(np.uint8), cv2.COLOR_BGR2RGB))
plt.title('Per-Image Standardization')
plt.axis('off')

plt.tight_layout()
plt.show()
