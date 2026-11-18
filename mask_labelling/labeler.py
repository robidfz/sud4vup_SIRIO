import matplotlib.pyplot as plt
import pandas as pd

from analysis.loader import load_image_labels
from core.core_model import MASK_LABELS, State

# Format of the labels csv, read by extractFromDB and restore_labelled_masks.py
LABEL_COLUMNS = ['Record ID', 'VUP', 'label_id', 'label_segmentation', 'area', 'predicted_iou', 'point_coords',
                 'stability_score', 'crop_box', 'id']
MASK_COLUMNS = ['area', 'predicted_iou', 'point_coords', 'stability_score', 'crop_box', 'id']


class MaskLabeler:
    """Interactive labelling of the masks, resumable: masks already in the labels csv are skipped."""

    def __init__(self, conf):
        self.configuration = conf
        self.manager = State(conf)
        self.labels_csv = conf.get('lablescsv')
        self.image_labels = {str(image_name).strip(): label
                             for image_name, label in load_image_labels(conf.get('codescsv')).items()}
        try:
            self.labels = pd.read_csv(self.labels_csv, sep=';', usecols=LABEL_COLUMNS)[LABEL_COLUMNS]
            self.labels['Record ID'] = self.labels['Record ID'].astype(str).str.strip()
        except FileNotFoundError:
            self.labels = pd.DataFrame(columns=LABEL_COLUMNS)

    def ask_label(self, mask, image_name):
        """Show a mask until a valid label is given; the figure stays open while waiting for the answer."""
        print("Labels: " + ", ".join(f"{label_id}-{name}" for label_id, name in MASK_LABELS.items()))
        fig = plt.figure()
        plt.imshow(self.manager.make_overall_image(image_name, [mask]))
        plt.title(f"{image_name} - mask ID: {mask['id']}")
        plt.axis('off')
        plt.show(block=False)
        plt.pause(0.07)
        try:
            answer = input("Insert label: ").strip()
            while not answer.isdigit() or int(answer) not in MASK_LABELS:
                print("Value not acceptable, please retry!")
                answer = input("Insert label: ").strip()
        finally:
            plt.close(fig)
        return int(answer)

    def label_mask(self, mask, image_name):
        label_id = self.ask_label(mask, image_name)
        mask['label_segmentation'] = label_id
        self.manager.save_pickle(image_name)
        self.labels.loc[len(self.labels)] = {
            'Record ID': image_name,
            'VUP': self.image_labels[image_name],
            'label_id': label_id,
            'label_segmentation': MASK_LABELS[label_id],
            **{column: mask.get(column) for column in MASK_COLUMNS},
        }
        self.labels.to_csv(self.labels_csv, index=False, sep=';')

    def label_image(self, image_name):
        """Label the missing masks of an image; return False if the user stops the labelling."""
        masks = self.manager.images[image_name]['masks']
        labelled_ids = set(self.labels.loc[self.labels['Record ID'] == image_name, 'id'].astype(int))
        missing = [mask for mask in masks if int(mask['id']) not in labelled_ids]
        if not missing:
            return True

        print(f"\nProcessing image: {image_name} ({len(missing)} of {len(masks)} masks to label)")
        for mask in missing:
            self.label_mask(mask, image_name)
        print(f"Completed image: {image_name}")
        if input("Continue? (Y/N): ").strip().lower() != 'y':
            print("Labeling paused by user.")
            return False
        return True

    def labeling_helper(self):
        self.manager.load_pickle()
        print(f"Total images in CSV: {len(self.image_labels)}")
        print(f"Total pickles loaded: {len(self.manager.images)}")
        for image_name in self.image_labels:
            if image_name not in self.manager.images:
                print(f"Pickle not found for {image_name}, skipping...")
                continue
            if not self.label_image(image_name):
                break
        print("Labelling completed")
