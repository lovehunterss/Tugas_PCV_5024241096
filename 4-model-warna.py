import cv2
import numpy as np
import matplotlib.pyplot as plt

image_path = "images/gambarbungan_pcv.jpg"

img = cv2.imread(image_path)

if img is None:
    print("Gambar tidak ditemukan!")
    exit()

rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

rgb_normalized = rgb.astype(np.float32) / 255.0

r = rgb_normalized[:, :, 0]
g = rgb_normalized[:, :, 1]
b = rgb_normalized[:, :, 2]

k = 1 - np.maximum(np.maximum(r, g), b)

denominator = 1 - k

c = np.zeros_like(k)
m = np.zeros_like(k)
y = np.zeros_like(k)

valid = denominator > 0

c[valid] = (1 - r[valid] - k[valid]) / denominator[valid]
m[valid] = (1 - g[valid] - k[valid]) / denominator[valid]
y[valid] = (1 - b[valid] - k[valid]) / denominator[valid]

cmyk = np.stack((c, m, y, k), axis=2)
cmyk_display = np.clip(cmyk * 255, 0, 255).astype(np.uint8)

max_value = np.max(rgb_normalized, axis=2)
min_value = np.min(rgb_normalized, axis=2)
delta = max_value - min_value

h = np.zeros_like(max_value)
s = np.zeros_like(max_value)
i = (r + g + b) / 3

nonzero = delta > 0

red_max = (max_value == r) & nonzero
green_max = (max_value == g) & nonzero
blue_max = (max_value == b) & nonzero

h[red_max] = 60 * (((g[red_max] - b[red_max]) / delta[red_max]) % 6)
h[green_max] = 60 * (((b[green_max] - r[green_max]) / delta[green_max]) + 2)
h[blue_max] = 60 * (((r[blue_max] - g[blue_max]) / delta[blue_max]) + 4)

s[max_value > 0] = delta[max_value > 0] / max_value[max_value > 0]

hsi = np.stack((h / 360, s, i), axis=2)
hsi_display = np.clip(hsi * 255, 0, 255).astype(np.uint8)

hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

hsv_display = hsv.copy()
hsv_display[:, :, 0] = hsv_display[:, :, 0] * 255 // 180

plt.figure(figsize=(15, 10))

plt.subplot(2, 3, 1)
plt.imshow(rgb)
plt.title("Model Warna RGB")
plt.axis("off")

plt.subplot(2, 3, 2)
plt.imshow(cmyk_display[:, :, 0], cmap="gray")
plt.title("Komponen Cyan (CMYK)")
plt.axis("off")

plt.subplot(2, 3, 3)
plt.imshow(cmyk_display[:, :, 1], cmap="gray")
plt.title("Komponen Magenta (CMYK)")
plt.axis("off")

plt.subplot(2, 3, 4)
plt.imshow(cmyk_display[:, :, 2], cmap="gray")
plt.title("Komponen Yellow (CMYK)")
plt.axis("off")

plt.subplot(2, 3, 5)
plt.imshow(cmyk_display[:, :, 3], cmap="gray")
plt.title("Komponen Black (CMYK)")
plt.axis("off")

plt.subplot(2, 3, 6)
plt.imshow(hsi_display)
plt.title("Model Warna HSI")
plt.axis("off")

plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(hsv_display)
plt.title("Model Warna HSV")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(hsi_display)
plt.title("Model Warna HSI")
plt.axis("off")

plt.tight_layout()
plt.show()

print("Konversi RGB berhasil!")
print("Konversi CMYK berhasil!")
print("Konversi HSI berhasil!")
print("Konversi HSV berhasil!")
