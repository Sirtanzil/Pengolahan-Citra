import cv2, numpy as np, matplotlib.pyplot as plt
img = cv2.imread('image5.jpg', cv2.IMREAD_GRAYSCALE)
rows, cols = img.shape

M_t = np.float32([[1,0,60],[0,1,40]])
translated = cv2.warpAffine(img, M_t, (cols, rows))

M_r = cv2.getRotationMatrix2D((cols/2, rows/2), 30, 1.0)
rotated = cv2.warpAffine(img, M_r, (cols, rows))

scaled = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_LINEAR)

for title, im in [('Translasi',translated), ('Rotasi 30°',rotated), ('Scaling 0.5x',scaled)]:
    plt.figure(); plt.imshow(im, cmap='gray'); plt.title(title); plt.axis('off')

plt.show()