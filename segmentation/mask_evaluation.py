def compute_percentage(mask) -> float:
    return 100 * float(mask['area']) / float(mask['segmentation'].size)


def compute_pixels(mask) -> float:
    return mask['area']


def compute_stability(mask) -> float:
    return mask['stability_score']


def compute_iou(mask) -> float:
    return mask['predicted_iou']
