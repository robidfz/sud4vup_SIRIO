import pandas as pd

from core.core_model import MASK_LABELS, State


class LabelImporter:
    """Update the pickles with the labels of the csv (label_csv)."""

    def __init__(self, conf):
        self.configuration = conf
        self.manager = State(conf)

    def update_pickle(self):
        try:
            df = pd.read_csv(self.configuration.get('label_csv'), sep=';')
        except Exception as error:
            print(f"[ERROR] Unable to read the CSV: {error}")
            return

        df.columns = df.columns.str.strip().str.lower()
        df['record id'] = df['record id'].str.strip()
        df['label_segmentation'] = df['label_segmentation'].str.strip()
        self.manager.load_pickle()
        if df.empty:
            print("[WARNING] Empty or invalid CSV")
            return

        label_ids = {name: label_id for label_id, name in MASK_LABELS.items()}
        record_ids = df['record id'].dropna().unique()
        print("Total CSV:", len(record_ids))
        print("Total manager images:", len(self.manager.images))

        image_keys = {key.strip().lower(): key for key in self.manager.images}
        updated = 0
        skipped_images = []
        skipped_masks = []
        for record_id in record_ids:
            image_key = image_keys.get(record_id.strip().lower())
            if image_key is None:
                skipped_images.append(record_id)
                continue

            rows = df[df['record id'] == record_id]
            for mask in self.manager.images[image_key].get('masks', []):
                try:
                    row = rows[rows['id'] == mask.get('id')]
                    if row.empty:
                        skipped_masks.append((image_key, mask.get('id')))
                        continue
                    mask['label_segmentation'] = label_ids[row['label_segmentation'].values[0]]
                    updated += 1
                except Exception as error:
                    print(f"[ERROR] Mask {mask.get('id')} in {image_key}: {error}")
            self.manager.save_pickle(image_key)

        print(f"[INFO] Updated masks: {updated}")
        if skipped_images:
            print(f"[WARNING] Skipped images: {len(skipped_images)}")
        if skipped_masks:
            print(f"[WARNING] Masks without a label: {len(skipped_masks)}")
