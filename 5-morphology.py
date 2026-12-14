import cv2
import numpy as np
import matplotlib.pyplot as plt

image_path = "images/Susunan Bentuk Geometris Putih.png"

img = cv2.imread(image_path)

if img is None:
    print("Gambar tidak ditemukan!")
    exit()

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

_, binary = cv2.threshold(
    gray, 127, 255, cv2.THRESH_BINARY
)

kernel = np.ones((15, 15), np.uint8)

erosion = cv2.erode(binary, kernel, iterations=2)

dilation = cv2.dilate(binary, kernel, iterations=2)

opening = cv2.morphologyEx(
    binary, cv2.MORPH_OPEN, kernel, iterations=2
)

closing = cv2.morphologyEx(
    binary, cv2.MORPH_CLOSE, kernel, iterations=2
)

plt.figure(figsize=(15, 10))

plt.subplot(2, 3, 1)
plt.imshow(binary, cmap="gray")
plt.title("Gambar Biner Asli")
plt.axis("off")

plt.subplot(2, 3, 2)
plt.imshow(erosion, cmap="gray")
plt.title("Erosion")
plt.axis("off")

plt.subplot(2, 3, 3)
plt.imshow(dilation, cmap="gray")
plt.title("Dilation")
plt.axis("off")

plt.subplot(2, 3, 4)
plt.imshow(opening, cmap="gray")
plt.title("Opening")
plt.axis("off")

plt.subplot(2, 3, 5)
plt.imshow(closing, cmap="gray")
plt.title("Closing")
plt.axis("off")

plt.tight_layout()
plt.show()

print("Erosion berhasil!")
print("Dilation berhasil!")
print("Opening berhasil!")
print("Closing berhasil!")
print("Morphological Processing selesai!")
