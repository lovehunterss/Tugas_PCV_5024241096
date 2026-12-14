import cv2
import numpy as np
import matplotlib.pyplot as plt

image_path = "images/gambarbungan_pcv.jpg"

img = cv2.imread(image_path)

if img is None:
    print("Gambar tidak ditemukan!")
    exit()

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

negative = 255 - gray

gray_float = gray.astype(np.float64) / 255.0
log_transform = 255 * (np.log1p(gray_float) / np.log(2))
log_transform = np.uint8(np.clip(log_transform, 0, 255))

gamma = 0.5
gamma_transform = 255 * np.power(gray_float, gamma)
gamma_transform = np.uint8(np.clip(gamma_transform, 0, 255))

histogram = np.zeros(256, dtype=np.int64)

for pixel in gray.flatten():
    histogram[pixel] += 1

cdf = np.zeros(256, dtype=np.int64)
cdf[0] = histogram[0]

for i in range(1, 256):
    cdf[i] = cdf[i - 1] + histogram[i]

cdf_min = 0

for value in cdf:
    if value > 0:
        cdf_min = value
        break

total_pixels = gray.size
mapping = np.zeros(256, dtype=np.uint8)

if total_pixels > cdf_min:
    for i in range(256):
        mapping[i] = round(
            ((cdf[i] - cdf_min) / (total_pixels - cdf_min)) * 255
        )

equalized = mapping[gray]

plt.figure(figsize=(15, 10))

plt.subplot(2, 3, 1)
plt.imshow(gray, cmap="gray")
plt.title("Grayscale Asli")
plt.axis("off")

plt.subplot(2, 3, 2)
plt.imshow(negative, cmap="gray")
plt.title("Negative Transformation")
plt.axis("off")

plt.subplot(2, 3, 3)
plt.imshow(log_transform, cmap="gray")
plt.title("Log Transformation")
plt.axis("off")

plt.subplot(2, 3, 4)
plt.imshow(gamma_transform, cmap="gray")
plt.title("Gamma Transformation")
plt.axis("off")

plt.subplot(2, 3, 5)
plt.imshow(equalized, cmap="gray")
plt.title("Histogram Equalization")
plt.axis("off")

plt.subplot(2, 3, 6)
plt.plot(histogram)
plt.title("Histogram Gambar Asli")
plt.xlabel("Intensitas")
plt.ylabel("Jumlah Piksel")

plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.hist(gray.flatten(), bins=256, range=(0, 256))
plt.title("Histogram Sebelum Equalization")
plt.xlabel("Intensitas")
plt.ylabel("Jumlah Piksel")

plt.subplot(1, 2, 2)
plt.hist(equalized.flatten(), bins=256, range=(0, 256))
plt.title("Histogram Setelah Equalization")
plt.xlabel("Intensitas")
plt.ylabel("Jumlah Piksel")

plt.tight_layout()
plt.show()

print("Intensity Transformation berhasil!")
print("Histogram Equalization berhasil!")
