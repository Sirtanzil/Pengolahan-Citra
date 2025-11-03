import cv2, numpy as np, matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim

img = cv2.imread('image5.jpg', cv2.IMREAD_GRAYSCALE)

gauss = img + np.random.normal(0, 15, img.shape).astype(np.float32)
gauss = np.clip(gauss, 0, 255).astype(np.uint8)

sp = img.copy()
p = 0.02
coords = (np.random.rand(*img.shape) < p/2)
sp[coords] = 0
coords = (np.random.rand(*img.shape) < p/2)
sp[coords] = 255

median_sp = cv2.medianBlur(sp, 3)
gauss_blur = cv2.GaussianBlur(gauss, (3,3), 0)
bilateral = cv2.bilateralFilter(gauss, 9, 75, 75)

def report(ref, degraded, restored, name):
    print(name, 'PSNR:', psnr(ref, restored), 'SSIM:', ssim(ref, restored))

report(img, sp, median_sp, 'Median vs S&P')
report(img, gauss, gauss_blur, 'GaussianBlur vs Gaussian')
report(img, gauss, bilateral, 'Bilateral vs Gaussian')

for title, im in [('Original',img), ('Gaussian Noise',gauss), ('GaussianBlur',gauss_blur),
                  ('S&P Noise',sp), ('Median (S&P)',median_sp), ('Bilateral (Gaussian)',bilateral)]:
    plt.figure(); plt.imshow(im, cmap='gray'); plt.title(title); plt.axis('off')
plt.show()