
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
# import pandas as pd
import torch
import torchvision.transforms as TT
from accelerate.logging import get_logger
from torch.utils.data import Dataset, Sampler
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import resize
import torchvision.transforms.functional as F
from torchvision.datasets.folder import IMG_EXTENSIONS, pil_loader
import json
from camera import *
import cv2
import os
import pickle
import quaternion
# Must import after torch because this can sometimes lead to a nasty segmentation fault, or stack smashing error
# Very few bug reports but it happens. Look in decord Github issues for more relevant information.

from glob import glob
from tqdm import tqdm
import time

from scipy import sparse
from decord import VideoReader, cpu

logger = get_logger(__name__)

HEIGHT_BUCKETS = [256, 320, 384, 480, 512, 576, 720, 768, 960, 1024, 1280, 1536]
WIDTH_BUCKETS = [256, 320, 384, 480, 512, 576, 720, 768, 960, 1024, 1280, 1536]
FRAME_BUCKETS = [16, 24, 32, 48, 64, 80]
# div_term = torch.exp(torch.arange(0, embed_dim, 2) * (-math.log(10000.0) / embed_dim))
from diffusers.models.embeddings import get_2d_rotary_pos_embed, get_2d_sincos_pos_embed, get_3d_sincos_pos_embed

import open3d as o3d
import zarr
from dataset import VideoDataset

import bisect


class VideoDatasetV1(VideoDataset):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.min_frame_skip = 1

        self.prepare_clip()
    
    def prepare_clip(self):
        num_clips = torch.as_tensor(
            [
                max(sample['length'] - (self.num_frames - 1) * self.min_frame_skip, 1)
                for sample in self.samples
            ]
        )
        self.cumulative_sizes = num_clips.cumsum(0).tolist()
        idx_remap = list(range(self.cumulative_sizes[-1]))
        random.seed(0)
        random.shuffle(idx_remap)
        self.idx_remap = idx_remap

    def __len__(self):
        return self.cumulative_sizes[-1]

    def find_index(self, index):
        idx = self.idx_remap[index]
        video_idx = bisect.bisect_right(self.cumulative_sizes, idx)
        if video_idx == 0:
            clip_idx = idx
        else:
            clip_idx = idx - self.cumulative_sizes[video_idx - 1]
        sample = self.samples[video_idx]
        max_frame_interval = (sample['length'] - clip_idx - 1) // (self.num_frames - 1)
        max_frame_interval = min(self.frame_interval, max_frame_interval)
        if self.min_frame_skip < max_frame_interval:
            if self.flag == 'train':
                frame_interval = random.randint(self.min_frame_skip, max_frame_interval)
            else:
                frame_interval = max_frame_interval
        else:
            frame_interval = self.min_frame_skip
        indices = list(range(clip_idx, min(clip_idx + (self.num_frames - 1) * frame_interval + 1, sample['length']), frame_interval))
        length = sample['length']
        if self.new_map:
            if self.flag == 'train':
                rand_value = (self.generator.rand() + np.random.rand()) / 2
                if rand_value < 0.6:
                    map_indices = list(indices)
                elif rand_value < 0.9:
                    start_idx, end_idx = indices[0] - self.generator.randint(0, 10), indices[-1] + self.generator.randint(0, 10)
                    map_indices = self.generator.randint(max(start_idx, 0), min(end_idx + 1, length), self.num_frames)
                else:
                    start_idx, end_idx = 0, length - 1
                    map_indices = self.generator.randint(max(start_idx, 0), min(end_idx + 1, length), self.num_frames)
            else:
                map_indices = list(indices)
            map_indices = list(map_indices)
        else:
            map_indices = []

        if random.random() < 0.4 and self.flag == 'train':
            indices = indices[::-1]
        return sample, indices, list(map_indices)
