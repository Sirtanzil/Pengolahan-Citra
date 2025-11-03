from skimage import exposure, io, img_as_float
import matplotlib.pyplot as plt

source = img_as_float(io.imread('image5.jpg', as_gray=True))
reference = img_as_float(io.imread('image6.jpeg', as_gray=True))
matched = exposure.match_histograms(source, reference)

for title, im in [('Source', source), ('Reference', reference), ('Matched', matched)]:
    plt.figure(); plt.imshow(im, cmap='gray'); plt.title(title); plt.axis('off')

plt.show()