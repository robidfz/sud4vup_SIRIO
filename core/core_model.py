import os
import pickle

import cv2
import numpy as np
from matplotlib import pyplot as plt
from PIL import Image

from utils.utils import cv2_to_pil, pil_to_cv2

# Labels of the manual annotation (values of label_segmentation)
MASK_LABELS = {
    1: 'bladder',
    2: 'urethra',
    3: 'bladder_and_urethra',
    4: 'other',
    5: 'vup',
}
OVERLAY_ALPHA = 0.35
BLUR_KERNEL = (51, 51)


def save_figure(image, output_path):
    fig = plt.figure()
    plt.axis('off')
    plt.imshow(image)
    plt.savefig(output_path, format='png', dpi=600, bbox_inches='tight', pad_inches=0, transparent=True)
    plt.close(fig)


class State:
    """Images of the dataset with their preprocessed version and masks, kept in memory and in the pickles."""

    def __init__(self, conf):
        self.conf = conf
        self.input_directory = conf.get('srcfolder')
        self.filetype = conf.get('imagetype')
        self.preprocessed_directory = conf.get('preprocessedfolder')
        self.mask_directory = conf.get("maskfolder")
        self.pickle = conf.get('picklefolder')
        self.save_flag = conf.get('save_images')
        self.images = {}
        self._load_source_images()

    def _load_source_images(self):
        for filename in os.listdir(self.input_directory):
            if filename.lower().endswith(self.filetype):
                image_name = filename.split('.')[0]
                self.images[image_name] = {
                    'original': Image.open(os.path.join(self.input_directory, filename)),
                    'masks': [],
                    'preprocessed': None,
                }

    def make_overall_image(self, image_name, masks):
        """Blend the masks over the original image: red for a single mask, random colors for several."""
        try:
            base_image = self.get_original(image_name)
        except KeyError:
            base_image = Image.open(os.path.join(self.input_directory, image_name + self.filetype))
        if len(masks) == 0:
            return base_image
        h, w = masks[0]['segmentation'].shape
        overlay = np.zeros((h, w, 3), dtype=np.uint8)
        for mask in masks:
            color = [255, 0, 0] if len(masks) == 1 else np.random.randint(0, 255, (3,), dtype=np.uint8)
            overlay[mask['segmentation'].astype(np.uint8) > 0] = color
        return cv2.addWeighted(pil_to_cv2(base_image), 1 - OVERLAY_ALPHA, overlay, OVERLAY_ALPHA, 0)

    def remove(self, image_name: str):
        del self.images[image_name]

    def get_base_images(self):
        return list(self.images.keys())

    def get_original(self, image_name: str) -> Image:
        return self.images[image_name]['original']

    def get_preprocessed(self, image_name: str) -> Image:
        return self.images[image_name]['preprocessed']

    def set_original(self, image_name: str, image: Image):
        self.images[image_name]['original'] = image

    def whole_image(self, image_name, channel):
        """Whole image ('original' or 'preprocessed') as a 3-channel array; images may be grayscale or RGBA."""
        return pil_to_cv2(self.images[image_name][channel].convert('RGB'))

    def add_preprocessed(self, image_name, image):
        self.images[image_name]['preprocessed'] = image
        self._save_image(image, self.preprocessed_directory, f"{image_name}_preprocessed.png")

    def add_mask(self, image_name, mask):
        self.images[image_name]['masks'].append(mask)
        output_path = os.path.join(self.mask_directory, f"{image_name}_mask_{mask['id']}.png")
        save_figure(self.make_overall_image(image_name, [mask]), output_path)

    def add_masks(self, image_name, masks):
        for mask in masks:
            self.add_mask(image_name, mask)
        merged = self.make_overall_image(image_name, masks)
        self.images[image_name]['merged'] = merged
        self._save_image(cv2_to_pil(merged), self.mask_directory, f"{image_name}_mergedmasks.png")

    def _save_image(self, image, directory, filename):
        if self.save_flag:
            output_path = os.path.join(directory, filename)
            image.save(output_path)
            print(f"Image saved: {output_path}")

    def _pickle_path(self, image_name):
        return os.path.join(self.pickle, f'{image_name}.pickle')

    def save_pickle(self, image_name):
        with open(self._pickle_path(image_name), "wb") as file:
            pickle.dump(self.images[image_name], file)

    def check_pickle(self, image_name):
        return os.path.exists(self._pickle_path(image_name))

    def load_pickle(self, image_names=None):
        """Replace the images with the pickled ones, restricted to image_names when given."""
        self.images = {}
        for filename in os.listdir(self.pickle):
            image_name = os.path.splitext(filename)[0]
            if image_names is not None and image_name not in image_names:
                continue
            try:
                with open(os.path.join(self.pickle, filename), "rb") as file:
                    self.images[image_name] = pickle.load(file)
            except Exception as error:
                print(f"ERROR pickle {image_name}: {error}")

    def _prepare_mask_and_image(self, image_name, masks):
        try:
            base_image = self.get_preprocessed(image_name)
        except KeyError:
            base_image = Image.open(os.path.join(self.input_directory, image_name + self.filetype))
        base_img = pil_to_cv2(base_image)
        h, w = base_img.shape[:2]
        gray = cv2.cvtColor(base_img, cv2.COLOR_BGR2GRAY)

        union_mask = np.zeros((h, w), dtype=np.uint8)
        bladder_mask = None
        for mask in masks:
            seg = mask["segmentation"].astype(np.uint8)
            if seg.shape != (h, w):
                seg = cv2.resize(seg, (w, h), interpolation=cv2.INTER_NEAREST)
            cv2.bitwise_or(union_mask, seg, union_mask)
            if bladder_mask is None and mask.get("mask_label_predicted") == 1:
                bladder_mask = seg

        considered_mask = bladder_mask if bladder_mask is not None else union_mask
        if self.is_mostly_dark(gray, considered_mask):
            base_img = cv2.bitwise_not(base_img)
        return base_img, union_mask

    def mask_cropping(self, image_name, masks):
        base_img, union_mask = self._prepare_mask_and_image(image_name, masks)
        return base_img * union_mask[..., None]

    def mask_blurring(self, image_name, masks):
        base_img, union_mask = self._prepare_mask_and_image(image_name, masks)
        blurred = cv2.GaussianBlur(base_img, BLUR_KERNEL, 0)
        alpha = cv2.GaussianBlur(union_mask.astype(np.float32), BLUR_KERNEL, 0)
        if alpha.max() > 1:
            alpha /= 255.0
        alpha = alpha[..., None]
        return (base_img.astype(np.float32) * alpha + blurred.astype(np.float32) * (1.0 - alpha)).astype(np.uint8)

    @staticmethod
    def is_mostly_dark(img_gray: np.ndarray, mask: np.ndarray) -> bool:
        """Return True if most of the masked region is darker than the median of the image."""
        values = img_gray[mask.astype(bool)]
        if values.size == 0:
            return False
        return np.count_nonzero(values < np.median(img_gray)) > values.size / 2

    def concat_mask(self, image_name, masks):
        """Two-channel image: grayscale preprocessed image and union of the masks."""
        base_image = cv2.cvtColor(pil_to_cv2(self.get_preprocessed(image_name)), cv2.COLOR_BGR2GRAY)
        mask_channel = np.zeros(base_image.shape[:2], dtype=np.uint8)
        for mask in masks:
            mask_channel = np.maximum(mask_channel, mask["segmentation"])
        return np.dstack((base_image, mask_channel))

    def overlay(self, option, image_name, masks):
        operations = {
            'blur': self.mask_blurring,
            'crop': self.mask_cropping,
            'concat_mask': self.concat_mask,
        }
        return operations[option](image_name, masks)

    def save_overlay(self, image_name, masks):
        output_dir = os.path.join(self.mask_directory, 'concat_mask')
        os.makedirs(output_dir, exist_ok=True)
        save_figure(self.mask_cropping(image_name, masks), os.path.join(output_dir, f"{image_name}.png"))
