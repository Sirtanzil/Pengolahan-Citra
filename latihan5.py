import cv2, numpy as np, matplotlib.pyplot as plt

def letterbox(im, new_w, new_h):
    h, w = im.shape[:2]
    scale = min(new_w/w, new_h/h)
    resized = cv2.resize(im, (int(w*scale), int(h*scale)))
    pad_w, pad_h = new_w - resized.shape[1], new_h - resized.shape[0]
    top = pad_h//2; bottom = pad_h - top; left = pad_w//2; right = pad_w - left
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(0,0,0))
    return padded

img = cv2.imread('image5.jpg')
crop = img[80:320, 120:360]
resized_preserve = letterbox(img, 256, 256)

plt.figure(); plt.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)); plt.title('ROI Crop'); plt.axis('off')
plt.figure(); plt.imshow(cv2.cvtColor(resized_preserve, cv2.COLOR_BGR2RGB)); plt.title('Resize 256x256 (Letterbox)'); plt.axis('off')

plt.show()