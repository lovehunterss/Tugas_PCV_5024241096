import cv2
import numpy as np
import matplotlib.pyplot as plt

image_path = "images/gambarbungan_pcv.jpg"

img = cv2.imread(image_path)

if img is None:
    print("Gambar tidak ditemukan!")
    exit()

print("Gambar berhasil dibaca!")
print("Ukuran gambar:", img.shape)

img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(8, 5))
plt.imshow(img_rgb)
plt.title("Gambar Asli")
plt.axis("off")
plt.show()

hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

lower_red1 = np.array([0, 100, 100])
upper_red1 = np.array([10, 255, 255])

lower_red2 = np.array([160, 100, 100])
upper_red2 = np.array([180, 255, 255])

mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
mask2 = cv2.inRange(hsv, lower_red2, upper_red2)

mask = cv2.bitwise_or(mask1, mask2)

result = cv2.bitwise_and(img, img, mask=mask)

result_rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(img_rgb)
plt.title("Gambar Asli")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(result_rgb)
plt.title("Filter Warna Merah")
plt.axis("off")

plt.show()

video_path = "vidio/vidio_airterjun_pcv.mp4"

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Video tidak dapat dibuka!")
    exit()

print("Video berhasil dibuka!")

while True:
    ret, frame = cap.read()

    if not ret:
        break

    hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    lower_green = np.array([35, 40, 40])
    upper_green = np.array([85, 255, 255])

    mask = cv2.inRange(hsv_frame, lower_green, upper_green)

    filtered_frame = cv2.bitwise_and(
        frame, frame, mask=mask
    )

    combined = np.hstack((frame, filtered_frame))

    cv2.imshow("Filter Warna Hijau pada Video", combined)

    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()