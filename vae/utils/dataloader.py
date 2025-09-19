import numpy as np
import jax.numpy as jnp
from .dataset import jnpDataset

def jnumpyLoader(dataset: jnpDataset, batch_size: int, shuffle=True, infinite=False):
    dataset_length = len(dataset)
    idx = np.arange(dataset_length)
    if infinite:
        while True:
            if shuffle: np.random.shuffle(idx)
            for i in range(0, dataset_length - dataset_length % batch_size, batch_size):
                batch = dataset.get_index(idx[i:i+batch_size])
                yield batch
    else:
        if shuffle: np.random.shuffle(idx)
        for i in range(0, dataset_length - dataset_length % batch_size, batch_size):
            batch = dataset.get_index(idx[i:i+batch_size])
            yield batch