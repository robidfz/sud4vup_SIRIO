import numpy as np
from skimage.measure import label, regionprops

from segmentation.evaluator import filter_masks

# urethral_ratio is no longer computed: the column stays empty to keep the format of the features csv
FEATURE_CSV_COLUMNS = ['Record_ID', 'eccentricity', 'HRW', 'circularity', 'solidity', 'urethral_ratio', 'PUV']
BLADDER_LABEL = 1


class MaskFeatures:
    """Morphometric features of the bladder of an image."""

    def __init__(self, image, label_attribute="label_segmentation"):
        """label_attribute: "label_segmentation" (manual labels, no filter) or
        "mask_label_predicted" (discriminator labels, masks filtered as in its training).
        """
        self.image = image
        self.label_attribute = label_attribute
        # True if no mask is predicted as bladder and the most likely one has been used
        self.bladder_fallback = False

    def merge_bladder_masks(self, masks):
        """Union of the masks labelled as bladder; masks without a label are ignored."""
        merged = None
        for mask in masks:
            value = mask.get(self.label_attribute)
            if value is None or int(float(value)) != BLADDER_LABEL:
                continue
            if merged is None:
                merged = mask['segmentation'].copy()
            else:
                merged |= mask['segmentation']
        return merged

    def compute_mask_features(self):
        predicted = self.label_attribute == "mask_label_predicted"
        # With manual labels the bladder must be kept whatever its area
        masks = filter_masks(self.image["masks"]) if predicted else self.image["masks"]
        bladder = self.merge_bladder_masks(masks)
        if bladder is None and predicted:
            bladder = self.most_likely_bladder(masks)
            self.bladder_fallback = bladder is not None
        return {} if bladder is None else self.bladder_features(bladder)

    @staticmethod
    def most_likely_bladder(masks):
        """Mask with the highest bladder probability (stored by test_discriminator), None if not available."""
        candidates = [mask for mask in masks if mask.get("mask_bladder_proba") is not None]
        if not candidates:
            return None
        return max(candidates, key=lambda mask: mask["mask_bladder_proba"])['segmentation'].copy()

    def bladder_features(self, mask):
        label_img = label(mask)
        regions = regionprops(label_img)
        if not regions:
            return {}
        # Disconnected bladder masks: the largest connected component is used
        props = max(regions, key=lambda region: region.area)
        return {
            "eccentricity": props.eccentricity,
            "HRW": self.height_width_ratio(label_img == props.label),
            # Similarity to a perfect circle
            "circularity": (4 * np.pi * props.area) / (props.perimeter ** 2),
            # Convexity: area over the area of the convex hull
            "solidity": props.solidity,
        }

    @staticmethod
    def height_width_ratio(mask):
        """Maximum height of the bladder over its maximum width."""
        rows, columns = np.where(mask)
        return (rows.max() - rows.min() + 1) / (columns.max() - columns.min() + 1)
