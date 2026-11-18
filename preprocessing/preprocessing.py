from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from skimage import metrics
from skimage.color import rgba2rgb
from skimage.filters import median
from skimage.morphology import disk
from skimage.restoration import denoise_bilateral

from utils.configuration import Configuration


class Preprocessor:
    """Denoise and enhance an image, keeping the filter combination with the best quality metric."""

    def __init__(self, conf: Configuration):
        self.output_dir_selection = Path(conf.get('preprocessed_selection'))
        self.output_dir_selection.mkdir(parents=True, exist_ok=True)
        Path(conf.get('preprocessedfolder')).mkdir(parents=True, exist_ok=True)

    @staticmethod
    def ensure_rgb(img: np.ndarray) -> np.ndarray:
        """Convert the image to RGB, or leave it unchanged if it is grayscale."""
        if img.ndim == 2 or img.shape[2] == 3:
            return img
        if img.shape[2] == 4:  # RGBA
            return rgba2rgb(img)
        if img.shape[2] == 2:  # LA: alpha is ignored
            return np.stack([img[..., 0]] * 3, axis=-1)
        raise ValueError(f"Unsupported number of channels: {img.shape[2]}")

    def execute(self, image: Image.Image, image_name: str) -> Image.Image:
        img_array = self.ensure_rgb(np.array(image).astype(np.float32) / 255.0)
        processed_array = self.preprocessing(img_array, image_name)
        return Image.fromarray(np.clip(processed_array * 255, 0, 255).astype(np.uint8))

    # -------------------- Metrics --------------------

    @staticmethod
    def rms_contrast(img: np.ndarray):
        return np.std(img) / np.mean(img)

    @staticmethod
    def image_quality_index(original, enhanced):
        mu_x, mu_y = np.mean(original), np.mean(enhanced)
        sigma_x, sigma_y = np.var(original), np.var(enhanced)
        sigma_xy = np.mean((original - mu_x) * (enhanced - mu_y))
        return (4 * sigma_xy * mu_x * mu_y) / ((mu_x ** 2 + mu_y ** 2) * (sigma_x + sigma_y))

    def combined_quality_metric(self, original, denoised, alpha=0.15, beta=0.65, gamma=0.20):
        psnr = np.clip(metrics.peak_signal_noise_ratio(original, denoised) / 100.0, 0, 1)
        return alpha * psnr + beta * self.rms_contrast(denoised) + gamma * self.image_quality_index(original, denoised)

    # -------------------- Filters --------------------

    @staticmethod
    def _per_channel(image, operation):
        if image.ndim == 2:
            return operation(image)
        result = np.zeros_like(image)
        for channel in range(image.shape[2]):
            result[..., channel] = operation(image[..., channel])
        return result

    def _enhance(self, image, operation):
        """Apply an 8-bit OpenCV operation to each channel of an image in [0, 1]."""
        return self._per_channel(image, lambda channel: operation((channel * 255).astype(np.uint8))
                                 .astype(np.float32) / 255.0)

    def filter_median(self, image, radius=2):
        return self._per_channel(image, lambda channel: median(channel, disk(radius)))

    @staticmethod
    def filter_bilateral(image, sigma_color=0.05, sigma_spatial=15):
        channel_axis = -1 if image.ndim == 3 else None
        return denoise_bilateral(image, sigma_color=sigma_color, sigma_spatial=sigma_spatial, channel_axis=channel_axis)

    # -------------------- Complete preprocessing --------------------

    def preprocessing(self, img: np.ndarray, filename: str) -> np.ndarray:
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        candidates = {}
        for name, filtered_img in (("Median", self.filter_median(img)), ("Bilateral", self.filter_bilateral(img))):
            candidates[name] = filtered_img
            candidates[name + '+CLAHE'] = self._enhance(filtered_img, clahe.apply)
            candidates[name + '+HE'] = self._enhance(filtered_img, cv2.equalizeHist)

        scores = {name: self.combined_quality_metric(img, candidate) for name, candidate in candidates.items()}
        best_img = candidates[max(scores, key=scores.get)]

        if metrics.peak_signal_noise_ratio(img, best_img) < 0.55:
            best_img = self.filter_bilateral(best_img)

        save_path = self.output_dir_selection / f"{filename}.png"
        if best_img.ndim == 3:
            plt.imsave(save_path, best_img)
        else:
            plt.imsave(save_path, best_img, cmap='gray')
        return best_img
