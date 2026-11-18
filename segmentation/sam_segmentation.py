import gc

import cv2
import torch
from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

from segmentation.evaluator import MaskFeaturing
from utils.configuration import Configuration
from utils.utils import pil_to_cv2


class Segmenter:
    def __init__(self):
        configuration = Configuration()
        platform = configuration.get('sam_platform')
        # The checkpoint is loaded manually to pass weights_only=False
        sam = sam_model_registry[configuration.get('sam_kind')](checkpoint=None)
        state_dict = torch.load(configuration.get('sam_model'), map_location=torch.device(platform),
                                weights_only=False)
        sam.load_state_dict(state_dict)
        self.mask_generator = SamAutomaticMaskGenerator(
            model=sam.to(platform),
            points_per_side=configuration.get('points_per_side'),
            pred_iou_thresh=configuration.get('min_mask_quality'),
            stability_score_thresh=configuration.get('min_mask_stability'),
            crop_n_layers=configuration.get('layers'),
            crop_n_points_downscale_factor=configuration.get('crop_n_points_downscale_factor'),
            min_mask_region_area=configuration.get('min_mask_region_area')
        )

    def mask_generation(self, image):
        gc.collect()
        rgb_image = cv2.cvtColor(pil_to_cv2(image), cv2.COLOR_BGR2RGB)
        featuring = MaskFeaturing()
        return [{**mask, **featuring.evaluation(mask), 'id': mask_id}
                for mask_id, mask in enumerate(self.mask_generator.generate(rgb_image))]
