"""Add back to the pickles the masks of the label csv (label_csv) that are no longer there (e.g. deleted by the old
pixel filter) and update label_segmentation of all the masks.

By default masks are restored only in the images whose bladder is missing (label 1 in the csv): all their missing
masks are added back. In the other images only the labels of the existing masks are updated.

The csv does not contain the mask array: it is rebuilt from the png saved by build in <maskfolder>
(<image>_mask_<id>.png, State.add_mask). The png is the original image with the mask overlaid in red (alpha 0.35),
upscaled by matplotlib: in the mask pixels red is shifted by 0.35*255 with respect to green and blue, so the mask is
obtained by resizing 2R-G-B to the size of the masks and thresholding at half of the jump.
stability, point_coords and crop_box come from the csv (predicted_iou only if it is a valid number, it is not
required); a rebuilt mask is accepted only if its area matches the csv (tolerance AREA_TOLERANCE).

Usage: python restore_labelled_masks.py <config.ini> [--dry-run] [--ids ID_1,ID_2] [--all-images]
  --dry-run     do not write anything, only print what would be done
  --ids         restrict the restoration to these images (to try it on a few images first)
  --all-images  add back the missing masks of all the images, not only those without the bladder

A copy of each pickle is saved in <picklefolder>_backup_<timestamp> before overwriting it.
"""
import argparse
import ast
import os
import shutil
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from core.core_model import OVERLAY_ALPHA, State
from segmentation.evaluator import MaskFeaturing
from utils.configuration import Configuration

# Relative area tolerance to accept a mask (rebuilt from the png or already in the pickle) as the one of the csv
AREA_TOLERANCE = 0.02
# Jump of 2R-G-B in the mask pixels (alpha and color of State.make_overall_image)
MASK_COLOR_JUMP = 2 * OVERLAY_ALPHA * 255
BLADDER_LABEL = 1


def load_labels(csv_path):
    df = pd.read_csv(csv_path, sep=';')
    df.columns = df.columns.str.strip().str.lower()
    df['record id'] = df['record id'].astype(str).str.strip()
    df['label_segmentation'] = df['label_segmentation'].astype(str).str.strip().str.lower()
    df['id'] = df['id'].astype(int)
    df['label_id'] = df['label_id'].astype(int)
    duplicated = df.duplicated(['record id', 'id'])
    if duplicated.any():
        print(f"[WARNING] {duplicated.sum()} duplicated rows (record id, id) in the csv: keeping the first one")
        df = df[~duplicated]
    return df


def same_prompt(row, mask):
    """Same SAM point and crop: they identify the mask up to the 3 multimask outputs."""
    crop_box = ast.literal_eval(row['crop_box'])
    point = np.array(ast.literal_eval(row['point_coords']), dtype=float)
    return (list(mask['crop_box']) == list(crop_box)
            and np.allclose(np.array(mask['point_coords'], dtype=float), point, atol=1e-2))


def area_diff(row, mask):
    return abs(int(mask['area']) - int(row['area'])) / max(int(row['area']), 1)


def mask_shape(image):
    """(h, w) of the masks of an image: from the masks in the pickle, otherwise from the original image."""
    if image['masks']:
        return image['masks'][0]['segmentation'].shape
    width, height = image['original'].size
    return height, width


def segmentation_from_png(png_path, shape):
    rgb = np.array(Image.open(png_path).convert('RGB')).astype(np.float32)
    red_shift = 2 * rgb[..., 0] - rgb[..., 1] - rgb[..., 2]
    # INTER_AREA: mean of the png pixels falling into each mask pixel
    red_shift = cv2.resize(red_shift, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
    return red_shift > MASK_COLOR_JUMP / 2


def mask_from_png(row, image_name, shape, mask_folder, featuring):
    """Mask in the SAM format rebuilt from the png and its source, or (None, reason)."""
    png_path = os.path.join(mask_folder, f"{image_name}_mask_{int(row['id'])}.png")
    if not os.path.exists(png_path):
        return None, f"missing png: {png_path}"
    segmentation = segmentation_from_png(png_path, shape)
    if not segmentation.any():
        return None, 'png without a red mask'
    ys, xs = np.where(segmentation)
    mask = {
        'segmentation': segmentation,
        'area': int(segmentation.sum()),
        'bbox': [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)],
        'point_coords': ast.literal_eval(row['point_coords']),
        'stability_score': float(row['stability_score']),
        'crop_box': ast.literal_eval(row['crop_box']),
    }
    predicted_iou = pd.to_numeric(row.get('predicted_iou'), errors='coerce')
    if pd.notna(predicted_iou):
        mask['predicted_iou'] = float(predicted_iou)
    if area_diff(row, mask) > AREA_TOLERANCE:
        return None, f"rebuilt area {mask['area']} against {row['area']} in the csv"
    # Same properties computed by build (Segmenter.mask_generation), except the iou
    for filter_name in featuring.filters:
        if filter_name not in ('min_iou', 'max_iou'):
            mask_property, value = featuring.single_evaluation(mask, filter_name)
            mask[mask_property] = value
    return mask, png_path


def restore_image(image_name, image, rows, args, conf, featuring, totals):
    """Update the labels and restore the missing masks of an image; return True if it has changed."""
    masks_by_id = {}
    for mask in image['masks']:
        masks_by_id.setdefault(int(mask['id']), []).append(mask)

    # Physicians' labels (1-5 scale, as extractFromDB), only if the mask with that id really is the one of the csv:
    # otherwise pickle and csv come from different segmentations
    changed = False
    for _, row in rows.iterrows():
        for mask in masks_by_id.get(int(row['id']), []):
            if not (same_prompt(row, mask) and area_diff(row, mask) <= AREA_TOLERANCE):
                totals['misaligned'].append((image_name, int(row['id']), row['label_segmentation'],
                                             f"pickle mask differs from the csv (area {mask['area']} / "
                                             f"csv {row['area']})"))
                continue
            if mask.get('label_segmentation') != row['label_id']:
                mask['label_segmentation'] = int(row['label_id'])
                totals['relabelled'] += 1
                changed = True

    missing_rows = rows[~rows['id'].isin(masks_by_id.keys())]
    bladder_missing = (missing_rows['label_id'] == BLADDER_LABEL).any()
    if bladder_missing:
        totals['bladder_missing'].append(image_name)
    if not missing_rows.empty and (bladder_missing or args.all_images):
        shape = mask_shape(image)
        for _, row in missing_rows.iterrows():
            mask, source = mask_from_png(row, image_name, shape, conf.get('maskfolder'), featuring)
            if mask is None:
                totals['unmatched'].append((image_name, int(row['id']), row['label_segmentation'], source))
                continue
            mask['id'] = int(row['id'])
            mask['label_segmentation'] = int(row['label_id'])
            image['masks'].append(mask)
            totals['restored'] += 1
            changed = True
            print(f"{image_name}: restored mask {row['id']} ({row['label_segmentation']}, "
                  f"area {mask['area']} / csv {row['area']})")
        image['masks'].sort(key=lambda m: int(m['id']))
    return changed


def print_summary(totals, args, pickle_folder, backup_folder):
    restored, relabelled = totals['restored'], totals['relabelled']
    misaligned = totals['misaligned']
    unmatched = totals['unmatched'] + misaligned
    print(f"\nImages with the bladder missing from the pickle: {len(totals['bladder_missing'])}: "
          f"{totals['bladder_missing']}")
    print(f"Restored masks: {restored}")
    print(f"Masks with label_segmentation updated: {relabelled}")
    if totals['missing_pickles']:
        print(f"[WARNING] Images of the csv without a pickle ({len(totals['missing_pickles'])}): "
              f"{totals['missing_pickles']}")
    if misaligned:
        print(f"[WARNING] Masks with the same id but different from the csv, label NOT updated: {len(misaligned)} "
              f"in {len({item[0] for item in misaligned})} images")
    if unmatched:
        print(f"[WARNING] Masks not restored: {len(unmatched)}")
        report = pd.DataFrame(unmatched, columns=['record id', 'id', 'label_segmentation', 'reason'])
        print(report[report['label_segmentation'] != 'other'].to_string(index=False))
        if not args.dry_run:
            report_path = os.path.join(os.path.dirname(pickle_folder.rstrip(os.sep)), 'restore_unmatched_masks.csv')
            report.to_csv(report_path, sep=';', index=False)
            print(f"Complete list in {report_path}")
    if args.dry_run:
        print("\n--dry-run: no pickle modified")
    elif restored or relabelled:
        print(f"Backup of the modified pickles in {backup_folder}")


def main():
    parser = argparse.ArgumentParser(description="Restore the labelled masks missing from the pickles")
    parser.add_argument('config')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--ids', default=None)
    parser.add_argument('--all-images', action='store_true')
    args = parser.parse_args()

    # A relative config is relative to the project folder, as in main.py; the folders it contains (e.g. data/dumps)
    # are relative to the parent of the project, the working directory of main.py
    base_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = args.config if os.path.isabs(args.config) else os.path.join(base_dir, args.config)
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    os.chdir(os.path.dirname(base_dir))

    conf = Configuration(config_path)
    df = load_labels(conf.get('label_csv'))
    manager = State(conf)
    pickle_folder = conf.get('picklefolder')
    backup_folder = f"{pickle_folder.rstrip(os.sep)}_backup_{datetime.now():%Y%m%d_%H%M%S}"
    featuring = MaskFeaturing()

    image_names = df['record id'].unique()
    if args.ids:
        selected = {image_id.strip() for image_id in args.ids.split(',')}
        image_names = [image_name for image_name in image_names if image_name in selected]

    totals = {'restored': 0, 'relabelled': 0, 'unmatched': [], 'misaligned': [], 'missing_pickles': [],
              'bladder_missing': []}
    for image_name in image_names:
        manager.load_pickle([image_name])
        if image_name not in manager.images:
            totals['missing_pickles'].append(image_name)
            continue
        rows = df[df['record id'] == image_name]
        changed = restore_image(image_name, manager.images[image_name], rows, args, conf, featuring, totals)
        if changed and not args.dry_run:
            os.makedirs(backup_folder, exist_ok=True)
            shutil.copy2(os.path.join(pickle_folder, f"{image_name}.pickle"), backup_folder)
            manager.save_pickle(image_name)

    print_summary(totals, args, pickle_folder, backup_folder)


if __name__ == '__main__':
    main()
