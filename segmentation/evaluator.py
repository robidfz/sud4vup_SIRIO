from operator import ge, le

from segmentation.mask_evaluation import compute_iou, compute_percentage, compute_pixels, compute_stability
from utils.configuration import Configuration

MASK_PROPERTIES = {
    'stability': compute_stability,
    'iou': compute_iou,
    'percentage': compute_percentage,
    'pixels': compute_pixels,
}


class MaskFeaturing:
    """Evaluate the filters of the [filters] section, named min_<property> or max_<property>."""

    def __init__(self):
        self.configuration = Configuration()
        self.filters = self.configuration.get('filters') or []
        unknown = [name for name in self.filters if self._parse(name)[0] not in MASK_PROPERTIES]
        if unknown:
            raise ValueError(f"Unsupported mask filters: {unknown} (properties: {list(MASK_PROPERTIES)})")

    @staticmethod
    def _parse(filter_name):
        bound, mask_property = filter_name.split('_', 1)
        return mask_property, ge if bound == 'min' else le

    def single_filter(self, mask, filter_name) -> bool:
        mask_property, comparison = self._parse(filter_name)
        # Properties stored in the mask are reused, the others are computed on the fly
        value = mask[mask_property] if mask_property in mask else MASK_PROPERTIES[mask_property](mask)
        return comparison(value, self.configuration.get(filter_name))

    def single_evaluation(self, mask: dict, filter_name: str):
        mask_property, _ = self._parse(filter_name)
        return mask_property, MASK_PROPERTIES[mask_property](mask)

    def passes(self, mask) -> bool:
        return all(self.single_filter(mask, filter_name) for filter_name in self.filters)

    def evaluation(self, mask: dict) -> dict:
        return dict(self.single_evaluation(mask, filter_name) for filter_name in self.filters)


def filter_masks(masks):
    """Masks passing the [filters] section (only when [discriminator] mask_filters is enabled).

    The pickles are not modified: call it whenever predicted masks are used or the discriminator is trained,
    never on the physicians' labels (label_segmentation) used for the features.
    """
    if not Configuration().get('discriminator_mask_filters'):
        return list(masks)
    featuring = MaskFeaturing()
    return [mask for mask in masks if featuring.passes(mask)]


def predicted_bladder_masks(masks):
    """Filtered masks predicted as bladder, one per id (the pickles may contain duplicates)."""
    masks_by_id = {}
    for mask in filter_masks(masks):
        if mask.get('mask_label_predicted') == 1:
            masks_by_id.setdefault(mask['id'], mask)
    return list(masks_by_id.values())
