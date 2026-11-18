import getpass
import os
import shutil
import socket

import cv2
import numpy as np
import requests
from PIL import Image

from utils.configuration import Configuration


def pil_to_cv2(pil_image):
    """Convert a PIL image to a 3-channel OpenCV BGR array; two-channel (LA) images are converted to RGB first."""
    np_image = np.array(pil_image)
    if np_image.ndim == 3 and np_image.shape[2] == 2:
        np_image = np.array(pil_image.convert("RGB"))
    return cv2.cvtColor(np_image, cv2.COLOR_RGB2BGR)


def cv2_to_pil(cv2_image):
    return Image.fromarray(cv2_image)


def send_ntfy_warning(topic, image_name, error):
    if not topic:
        return
    message = f"sud4vup: warning by {getpass.getuser()} on {socket.gethostname()} on image {image_name}: {error}!!"
    response = requests.post(f"https://ntfy.sh/{topic}", data=message.encode('utf-8'))
    if response.status_code == 200:
        print(f"Notification sent to topic '{topic}'.")
    else:
        print(f"Failed to send notification: {response.text}")


class FileCleaner:
    folder_register = {
        'clean_images': ['maskfolder', 'preprocessedfolder'],
        'clean_pickles': ['picklefolder'],
    }

    def __init__(self, conf: Configuration):
        self.conf = conf

    def clean(self):
        for flag_name, folder_names in FileCleaner.folder_register.items():
            if self.conf.get(flag_name):
                for folder_name in folder_names:
                    folder = self.conf.get(folder_name)
                    shutil.rmtree(folder)
                    os.makedirs(folder)
