import cv2
import numpy as np
import matplotlib.pyplot as plt


def show_signal_processing(image_path):
    # 1. Load image
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 2. Add noise (for demonstration)
    noise = np.random.normal(0, 25, gray.shape).astype(np.uint8)
    noisy = cv2.add(gray, noise)

    # 3. Apply Gaussian filter
    filtered = cv2.GaussianBlur(noisy, (5, 5), 0)

    # 4. Edge Detection
    edges = cv2.Canny(filtered, 100, 200)

    # 5. FFT
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    magnitude = np.log1p(np.abs(fshift))

    # 6. Plot everything
    plt.figure(figsize=(12, 8))

    plt.subplot(2, 3, 1)
    plt.imshow(gray, cmap='gray')
    plt.title("Original")

    plt.subplot(2, 3, 2)
    plt.imshow(noisy, cmap='gray')
    plt.title("Noisy")

    plt.subplot(2, 3, 3)
    plt.imshow(filtered, cmap='gray')
    plt.title("Filtered")

    plt.subplot(2, 3, 4)
    plt.imshow(edges, cmap='gray')
    plt.title("Edges")

    plt.subplot(2, 3, 5)
    plt.imshow(magnitude, cmap='gray')
    plt.title("FFT Spectrum")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    show_signal_processing("Test2.jpeg")