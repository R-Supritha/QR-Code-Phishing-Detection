import cv2
import numpy as np
import matplotlib.pyplot as plt


def compute_snr(original, noisy):
    noise = noisy - original
    signal_power = np.mean(original ** 2)
    noise_power = np.mean(noise ** 2)
    return 10 * np.log10(signal_power / (noise_power + 1e-8))


def compute_entropy(image):
    hist = np.histogram(image.flatten(), bins=256)[0]
    prob = hist / np.sum(hist)
    prob = prob[prob > 0]
    return -np.sum(prob * np.log2(prob))


def show_signal_processing(image_path):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Image not found")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Add noise
    noise = np.random.normal(0, 25, gray.shape).astype(np.uint8)
    noisy = cv2.add(gray, noise)

    # Filter
    filtered = cv2.GaussianBlur(noisy, (5, 5), 0)

    # Edge detection
    edges = cv2.Canny(filtered, 100, 200)

    # FFT
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    magnitude = np.log1p(np.abs(fshift))

    # 📊 NUMERICAL RESULTS

    print("\n📊 SIGNAL PROCESSING NUMERICAL RESULTS\n")

    # Mean & Std
    print(f"Original Mean Intensity: {np.mean(gray):.2f}")
    print(f"Noisy Std Dev: {np.std(noisy):.2f}")

    # SNR
    snr_value = compute_snr(gray.astype(float), noisy.astype(float))
    print(f"SNR (dB): {snr_value:.2f}")

    # Edge Density
    edge_density = np.sum(edges > 0) / edges.size
    print(f"Edge Density: {edge_density:.4f}")

    # FFT Energy
    fft_energy = np.sum(magnitude)
    print(f"FFT Energy: {fft_energy:.2f}")

    # Entropy
    entropy_val = compute_entropy(gray)
    print(f"Entropy: {entropy_val:.4f}")

if __name__ == "__main__":
    show_signal_processing("Test1.jpeg")