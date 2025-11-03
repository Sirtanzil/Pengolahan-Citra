import cv2, numpy as np, matplotlib.pyplot as plt

# Baca dua gambar grayscale
A = cv2.imread('image5.jpg', cv2.IMREAD_GRAYSCALE)
B = cv2.imread('image6.jpeg', cv2.IMREAD_GRAYSCALE)

# Samakan ukuran (resize B agar sama seperti A)
B = cv2.resize(B, (A.shape[1], A.shape[0]))

# Operasi aritmatika
added = cv2.add(A, B)           # penjumlahan
subtracted = cv2.subtract(A, B) # pengurangan

# Tampilkan hasil
plt.figure(); plt.imshow(added, cmap='gray'); plt.title('Penjumlahan'); plt.axis('off')
plt.figure(); plt.imshow(subtracted, cmap='gray'); plt.title('Pengurangan'); plt.axis('off')
plt.show()
