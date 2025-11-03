import cv2, numpy as np, matplotlib.pyplot as plt

# Baca dua gambar grayscale
img1 = cv2.imread('image5.jpg', cv2.IMREAD_GRAYSCALE)
img2 = cv2.imread('image6.jpeg', cv2.IMREAD_GRAYSCALE)

# Samakan ukuran agar bisa dioperasikan
img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))

# Bikin citra biner (threshold)
_, m1 = cv2.threshold(img1, 127, 255, cv2.THRESH_BINARY)
_, m2 = cv2.threshold(img2, 127, 255, cv2.THRESH_BINARY)

# Operasi logika
and_img = cv2.bitwise_and(m1, m2)
or_img  = cv2.bitwise_or(m1, m2)
xor_img = cv2.bitwise_xor(m1, m2)

# Tampilkan hasil
for title, im in [('AND', and_img), ('OR', or_img), ('XOR', xor_img)]:
    plt.figure()
    plt.imshow(im, cmap='gray')
    plt.title(title)
    plt.axis('off')

plt.show()
