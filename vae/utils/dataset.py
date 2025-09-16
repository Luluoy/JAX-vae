import cv2
import numpy as np
import os
from jax import numpy as jnp
from jax import jit
from abc import ABC

# from vae.test import dataset
class jnpDataset(ABC):
    """
    Mini implementation of dataset class. Based on numpy and jnumpy. 
    """
    def __len__():
        pass
    def get_index():
        pass

class miniDataset(jnpDataset):
    def __init__(self, dataset_path:str = None,
                img_shape:tuple = None):
        assert dataset_path != None, "You must apply dataset path to use dataset class."
        self.jnp_ram_dataset = self.read_imgs(dataset_path, img_shape)

    def read_imgs(self, dataset_path:str,
            img_shape:tuple):
        img_list = [os.path.join(dataset_path, img_name)for img_name in os.listdir(dataset_path)]
        if img_shape == None:
            img_shape = cv2.imread(img_list[0]).shape
        ram_dataset = np.empty((len(img_list), *(img_shape)))
        for i in range(len(img_list)):
            ram_dataset[i] = cv2.imread(img_list[i])/255
        return jnp.array(ram_dataset, dtype=jnp.float32)

    def __len__(self):
        return len(self.jnp_ram_dataset)
    
    def get_index(self, index):
        return self.jnp_ram_dataset[jnp.array(index)]