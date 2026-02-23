import numpy as np
import torch
from torch.utils.data import Dataset
import h5py

class MultimodalTERSDataset(Dataset):
    """
    Multimodal TERS Dataset that returns:
    - image: spectral channels (C, H, W)
    - frequencies: padded frequency vector (max_freqs,)
    - freq_mask: mask indicating valid frequencies (max_freqs,)
    - target: segmentation target (4, H, W)
    """
    def __init__(self, hdf5_path, num_channels=400, max_freqs=60, t_image=None, train_aug=False):
        super().__init__()
        self.hdf5_path = hdf5_path
        self.num_channels = num_channels
        self.max_freqs = max_freqs
        self.t_image = t_image
        self.train_aug = train_aug
        self.hf = h5py.File(hdf5_path, 'r')
        channels_key = f'channels_{num_channels}'
        self.channels = self.hf[channels_key]
        self.targets = self.hf['targets']
        self.length = self.channels.shape[0]
        self.indices = list(self.hf['frequencies'].keys())
        print(f"Loaded {self.length} samples from {hdf5_path}")
    def __len__(self):
        return self.length
    def __getitem__(self, idx):
        image = self.channels[idx]
        image = np.transpose(image, (2, 0, 1))
        image = torch.from_numpy(image).float()
        target = self.targets[idx]
        target = torch.from_numpy(target).float()
        str_idx = self.indices[idx]
        frequencies = np.array(self.hf['frequencies'][str_idx])


        # Frequency preprocessing
        frequencies_norm = frequencies / 4000.0
        freq_padded = np.zeros(self.max_freqs, dtype=np.float32)
        freq_mask = np.zeros(self.max_freqs, dtype=np.float32)
        n_freqs = min(len(frequencies), self.max_freqs)
        freq_padded[:n_freqs] = frequencies_norm[:n_freqs]
        freq_mask[:n_freqs] = 1.0
        freq_padded = torch.from_numpy(freq_padded)
        freq_mask = torch.from_numpy(freq_mask)


        
        if self.t_image is not None:
            image = self.t_image(image)
        return {
            'image': image,
            'frequencies': freq_padded,
            'freq_mask': freq_mask,
            'target': target,
            'n_freqs': n_freqs
        }
    def close(self):
        self.hf.close()
