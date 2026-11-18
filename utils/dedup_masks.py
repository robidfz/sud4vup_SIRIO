"""Remove duplicated masks (same id) from the pickles, merging the keys found in only one of the copies.

Usage: python utils/dedup_masks.py <pickle_folder>   (e.g. ../data/dumps; make a backup first)
"""
import os
import pickle
import sys

import numpy as np

LABEL_KEYS = ("label_segmentation", "label_ground_truth", "mask_label_predicted")


def merge_duplicates(masks, filename):
    merged = {}
    for mask in masks:
        if mask["id"] not in merged:
            merged[mask["id"]] = mask
            continue
        kept = merged[mask["id"]]
        for key, value in mask.items():
            if key not in kept:
                kept[key] = value
            elif key == "segmentation":
                assert np.array_equal(kept[key], value), (filename, mask["id"], key)
            elif key in LABEL_KEYS:
                assert kept[key] == value, (filename, mask["id"], key, kept[key], value)
    return list(merged.values())


def main(folder):
    total_before = total_after = 0
    for filename in sorted(os.listdir(folder)):
        path = os.path.join(folder, filename)
        with open(path, "rb") as file:
            image = pickle.load(file)
        total_before += len(image["masks"])
        image["masks"] = merge_duplicates(image["masks"], filename)
        total_after += len(image["masks"])
        temporary_path = path + ".tmp"
        with open(temporary_path, "wb") as file:
            pickle.dump(image, file)
        os.replace(temporary_path, path)
    print(f"Masks: {total_before} -> {total_after}")


if __name__ == '__main__':
    main(sys.argv[1])
