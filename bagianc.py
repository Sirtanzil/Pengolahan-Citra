import numpy as np, cv2, matplotlib.pyplot as plt

img = cv2.imread('image5.jpg', cv2.IMREAD_GRAYSCALE)
lin = cv2.convertScaleAbs(img, alpha=1.2, beta=20)
gamma = 1.8
gamma_img = np.power(img/255.0, gamma)

plt.figure(); plt.imshow(lin, cmap='gray'); plt.title('Linear (alpha=1.2, beta=20)'); plt.axis('off')
plt.figure(); plt.imshow(gamma_img, cmap='gray'); plt.title('Gamma 1.8'); plt.axis('off')

plt.show()