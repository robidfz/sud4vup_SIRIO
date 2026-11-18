from analysis.loader import AbstractProcessor, SampleDataset
from segmentation.evaluator import filter_masks
from utils.utils import cv2_to_pil

# Manual labels merged into "other": urethra, bladder + urethra, other and vup
OTHER_LABELS = {2.0, 3.0, 4.0, 5.0}
BLADDER_LABEL = 1.0


class MaskProcessor(AbstractProcessor):

    @staticmethod
    def remapping_labels(mask):
        """Map the 5 manual labels to the 2 classes of the model: 0 bladder, 1 other (None if not labelled)."""
        if mask.get('label_segmentation') is None:
            return None
        label = float(mask['label_segmentation'])
        if label == BLADDER_LABEL:
            return 0
        if label in OTHER_LABELS:
            return 1
        # Labels outside 1-5 (e.g. NaN) must not fall into any class
        print(f"[WARNING] Invalid label_segmentation for mask {mask.get('id')}: {mask['label_segmentation']}")
        return None

    def load_dataset(self, mean=None, std=None, keep_unlabeled=False):
        """Dataset of the filtered masks; the filter and the labels never modify the pickles.

        With keep_unlabeled the masks without a label are kept (label -1) to predict them anyway.
        """
        self.manager.load_pickle()
        images, labels, codes = [], [], []
        seen_codes = set()
        for image_name, image in self.manager.images.items():
            for mask in filter_masks(image['masks']):
                code = f"{image_name}_{mask['id']}"
                if code in seen_codes:
                    continue
                label = self.remapping_labels(mask)
                if label is None:
                    if not keep_unlabeled:
                        continue
                    label = -1
                images.append(cv2_to_pil(mask['segmentation']))
                labels.append(label)
                codes.append(code)
                seen_codes.add(code)
        self.dataset = SampleDataset(images, labels, codes, mean=mean, std=std)
