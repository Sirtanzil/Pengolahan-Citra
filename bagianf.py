import cv2, numpy as np, matplotlib.pyplot as plt

img = cv2.imread('image7.jpg')
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

lower1 = np.array([0, 90, 50]); upper1 = np.array([10, 255, 255])
lower2 = np.array([160, 90, 50]); upper2 = np.array([179, 255, 255])

mask1 = cv2.inRange(hsv, lower1, upper1)
mask2 = cv2.inRange(hsv, lower2, upper2)
mask = cv2.bitwise_or(mask1, mask2)

kernel = np.ones((5,5), np.uint8)
mask_open = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
mask_close = cv2.morphologyEx(mask_open, cv2.MORPH_CLOSE, kernel)
seg = cv2.bitwise_and(img, img, mask=mask_close)

plt.figure(); plt.imshow(cv2.cvtColor(seg, cv2.COLOR_BGR2RGB)); plt.title('Segmentasi Buah Merah'); plt.axis('off')
plt.show()
