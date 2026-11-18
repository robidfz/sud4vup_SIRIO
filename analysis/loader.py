import copy
import random
from abc import ABC, abstractmethod
from collections import Counter

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from core.core_model import State

IMAGE_SIZE = (224, 224)


def image_transform(mean, std):
    """Input pipeline of the models, shared by training and inference."""
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize(IMAGE_SIZE),
        transforms.Normalize(mean=mean, std=std),
    ])


def load_image_labels(csv_path):
    """Map each image to its PUV label (first occurrence in the csv of the codes)."""
    codes = pd.read_csv(csv_path, sep=';').drop_duplicates('Key')
    return dict(zip(codes['Key'], codes['VUP']))


def load_morphometric_features(csv_path):
    """Selected morphometric features and PUV target, indexed by image."""
    return pd.read_csv(csv_path).set_index("Record_ID").drop(columns=["urethral_ratio"])


class SampleDataset(Dataset):
    """Images and/or morphometric features with their labels and image codes.

    Tabular datasets have images=None; mean and std given from outside (e.g. stored in a checkpoint) take precedence.
    """

    def __init__(self, images, labels, codes=None, morphometric_features=None, mean=None, std=None):
        self.codes = codes
        self.images = images
        self.labels = labels
        self.morphometric_features = morphometric_features
        self.mean, self.std = None, None
        self.num_channels = 0

        if images is None:
            return
        to_tensor = transforms.Compose([transforms.ToTensor(), transforms.Resize(IMAGE_SIZE)])
        tensors = [to_tensor(image) for image in images]
        if mean is None or std is None:
            mean, std = self.compute_mean_std(tensors)
        self.mean, self.std = mean, std
        self.num_channels = tensors[0].shape[0]
        normalize = transforms.Normalize(mean=mean, std=std)
        self.images = [normalize(tensor) for tensor in tensors]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        morphometric = None
        if self.morphometric_features is not None:
            morphometric = torch.tensor(self.morphometric_features[idx], dtype=torch.float32)
        if self.images is None:
            return morphometric, label
        if morphometric is None:
            return self.images[idx], label
        return self.images[idx], morphometric, label

    @staticmethod
    def compute_mean_std(tensors):
        """Per-channel mean and standard deviation, averaged over the images."""
        mean = torch.stack([tensor.mean(dim=(1, 2)) for tensor in tensors]).mean(dim=0)
        std = torch.stack([tensor.std(dim=(1, 2)) for tensor in tensors]).mean(dim=0)
        return mean.tolist(), std.tolist()

    def get_num_classes(self):
        return len(set(self.labels))

    def class_indices(self, class_id):
        return [i for i, label in enumerate(self.labels) if label == class_id]

    def add_new_instance(self, image, label, code, morphometric=None):
        if self.images is not None:
            self.images.append(image)
        self.labels.append(label)
        if self.codes is not None:
            self.codes.append(code)
        if self.morphometric_features is not None:
            self.morphometric_features.append(morphometric)

    def remove_instance(self, index):
        if self.images is not None:
            del self.images[index]
        if self.morphometric_features is not None:
            del self.morphometric_features[index]
        del self.labels[index]
        if self.codes is not None and len(self.codes) > index:
            del self.codes[index]

    def subset(self, indices):
        """Independent copy of the dataset restricted to indices."""
        sub_dataset = copy.copy(self)
        for attribute in ('images', 'labels', 'codes', 'morphometric_features'):
            values = getattr(self, attribute)
            if values is not None:
                setattr(sub_dataset, attribute, [values[i] for i in indices])
        return sub_dataset


class AbstractProcessor(ABC):
    def __init__(self, conf, task):
        self.configuration = conf
        self.manager = State(conf)
        self.dataset = None
        self.task = task
        self.train_loader = None
        self.val_loader = None
        self.test_loader = None
        self.balancing_functions = {
            'augmentation': self.augmentation,
            'undersampling': self.undersampling,
            '': lambda: None,
        }
        self.split_functions = {
            'load_split': self.load_split,
            'random_split': self.random_split,
        }

    @abstractmethod
    def load_dataset(self):
        pass

    def _create_loaders(self, train_indices, val_indices, test_indices):
        batch_size = self.configuration.get(self.task + '_batch_size')
        self.train_loader = DataLoader(self.dataset.subset(train_indices), batch_size=batch_size, shuffle=True)
        self.val_loader = DataLoader(self.dataset.subset(val_indices), batch_size=batch_size, shuffle=False)
        self.test_loader = DataLoader(self.dataset.subset(test_indices), batch_size=batch_size, shuffle=False)

    def random_split(self):
        test_fraction = self.configuration.get(self.task + '_test_split')
        total_size = len(self.dataset.labels)
        indices = list(range(total_size))
        random.shuffle(indices)

        test_size = int(total_size * test_fraction)
        remaining_size = total_size - test_size
        val_size = int(remaining_size * test_fraction)
        train_size = remaining_size - val_size
        self._create_loaders(indices[:train_size], indices[train_size:train_size + val_size],
                             indices[train_size + val_size:])

    def load_split(self):
        split_df = pd.read_csv(self.configuration.get('split_file'), sep=None, engine="python", header=None,
                               names=["Record ID", "Group"])

        def group_indices(group):
            group_codes = set(split_df[split_df['Group'] == group]['Record ID'])
            return [i for i, code in enumerate(self.dataset.codes) if code in group_codes]

        self._create_loaders(group_indices('train'), group_indices('val'), group_indices('test'))

    def data_preprocessing(self):
        balancing = self.configuration.get(self.task + '_preprocessing')
        self.split_functions[self.configuration.get(self.task + '_split_option')]()
        self.print_split_sizes('before ' + (balancing or 'preprocessing'))
        self.balancing_functions[balancing]()
        self.print_split_sizes('after ' + (balancing or 'preprocessing'))

    def print_split_sizes(self, stage):
        """Samples of train/val/test, overall and per class (balancing only affects the training set)."""
        loaders = {'train': self.train_loader, 'val': self.val_loader, 'test': self.test_loader}
        classes = sorted(set().union(*(set(loader.dataset.labels) for loader in loaders.values())))
        print(f"\n[{self.task}] Samples {stage}:")
        print(f"  {'split':<6}{'total':>8}" + ''.join(f"{'class ' + str(c):>10}" for c in classes))
        for name, loader in loaders.items():
            labels = loader.dataset.labels
            print(f"  {name:<6}{len(labels):>8}" + ''.join(f"{labels.count(c):>10}" for c in classes))

    def augmentation(self):
        """Balance the classes of the training set only, to avoid leaking data into validation and test."""
        train_ds = self.train_loader.dataset
        target_size = max(Counter(train_ds.labels).values())
        classes = list(set(train_ds.labels))
        aug_num = 0

        if train_ds.images is None:
            # Tabular dataset: rows of the minority classes are duplicated, there are no images to transform
            for class_id in classes:
                indices = train_ds.class_indices(class_id)
                for _ in range(target_size - len(indices)):
                    morphometric = train_ds.morphometric_features[random.choice(indices)]
                    train_ds.add_new_instance(None, int(class_id), f'AUG_{aug_num}', morphometric)
                    aug_num += 1
            return

        transformer = transforms.Compose([
            transforms.RandomHorizontalFlip(p=self.configuration.get('flip_hor_probability')),
            transforms.RandomRotation(degrees=(0, self.configuration.get('rotation_range'))),
            transforms.RandomVerticalFlip(p=self.configuration.get('flip_ver_probability')),
        ])

        def add_copies(index, class_id, copies):
            nonlocal aug_num
            features = train_ds.morphometric_features
            morphometric = features[index] if features is not None else None
            for _ in range(copies):
                image = transformer(train_ds.images[index])
                train_ds.add_new_instance(image, int(class_id), f'AUG_{aug_num}', morphometric)
            aug_num += 1

        for class_id in classes:
            indices = train_ds.class_indices(class_id)
            if len(indices) < target_size:
                quotient, remainder = divmod(target_size, len(indices))
                for index in indices:
                    add_copies(index, class_id, quotient - 1)
                for _ in range(remainder):
                    add_copies(random.choice(indices), class_id, 1)

    def undersampling(self):
        """Balance the classes of the training set only, to preserve validation and test."""
        train_ds = self.train_loader.dataset
        target_size = min(Counter(train_ds.labels).values())
        for class_id in set(train_ds.labels):
            indices = train_ds.class_indices(class_id)
            if len(indices) > target_size:
                # Descending order: a deletion must not shift the indices still to be deleted
                for index in sorted(random.sample(indices, len(indices) - target_size), reverse=True):
                    train_ds.remove_instance(index)
