
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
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

from glob import glob
from tqdm import tqdm
import time

from scipy import sparse
from decord import VideoReader, cpu

logger = get_logger(__name__)

HEIGHT_BUCKETS = [256, 320, 384, 480, 512, 576, 720, 768, 960, 1024, 1280, 1536]
WIDTH_BUCKETS = [256, 320, 384, 480, 512, 576, 720, 768, 960, 1024, 1280, 1536]
FRAME_BUCKETS = [9, 17, 25]
from diffusers.models.embeddings import get_2d_rotary_pos_embed, get_2d_sincos_pos_embed, get_3d_sincos_pos_embed

import open3d as o3d
import zarr

class CollateFunction:
    def __init__(self, weight_dtype: torch.dtype, load_tensors: bool, is_depth=False, is_map=False, is_pc=False) -> None:
        self.weight_dtype = weight_dtype
        self.load_tensors = load_tensors
        self.is_depth = is_depth
        self.is_map = is_map
        self.is_pc = is_pc

    def __call__(self, data: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        prompts = [x["prompt"] for x in data]

        if self.load_tensors:
            prompts = torch.stack(prompts).to(dtype=self.weight_dtype, non_blocking=True)

        images = [x["image"] for x in data]
        images = torch.stack(images).to(dtype=self.weight_dtype, non_blocking=True)

        videos = [x["video"] for x in data]
        videos = torch.stack(videos).to(dtype=self.weight_dtype, non_blocking=True)

        camera = [x["camera"] for x in data]
        camera = torch.stack(camera).to(dtype=self.weight_dtype, non_blocking=True)

        if self.is_depth:
            depths = [x["depth"] for x in data]
            depths = torch.stack(depths).to(dtype=self.weight_dtype, non_blocking=True)
        else:
            depths = None
        if self.is_map:
            maps = [x["map"] for x in data]
            max_len = max([len(x) for x in maps])
            # padding
            maps = [torch.cat((x, torch.zeros(max_len - len(x), x.shape[1]))) for x in maps]
            maps = torch.stack(maps).to(dtype=self.weight_dtype, non_blocking=True)
            global_camera = [x["global_camera"] for x in data]
            global_camera = torch.stack(global_camera).to(dtype=self.weight_dtype, non_blocking=True)

            pcs = [x["pc"] for x in data]
            max_len = max([len(x) for x in pcs])
            
            for i in range(len(pcs)):
                if len(pcs[i]) < max_len:
                    pcs[i] = torch.cat((pcs[i], torch.stack([pcs[i][-1]] * (max_len - len(pcs[i])), 0)), 0)
            pcs = torch.stack(pcs).to(dtype=self.weight_dtype, non_blocking=True)
        else:
            maps = None
            global_camera = None
            pcs = None

        if "map_video" in data[0] and data[0]["map_video"] is not None:
            map_videos = [x["map_video"] for x in data]
            max_len = max([len(x) for x in map_videos])
            for i in range(len(map_videos)):
                if len(map_videos[i]) < max_len:
                    map_videos[i] = torch.cat((map_videos[i], torch.stack([map_videos[i][-1]] * (max_len - len(map_videos[i])), 0)), 0)
            map_videos = torch.stack(map_videos).to(dtype=self.weight_dtype, non_blocking=True)
        else:
            map_videos = None
        
        ret = {
            "images": images,
            "videos": videos,
            "prompts": prompts,
            "camera": camera,
            "depths": depths,
            "maps": maps,
            "global_camera": global_camera,
            'pcs': pcs,
            'camera_pose': [x['camera_pose'] for x in data],
            "map_video": map_videos,
        }
        for key in data[0].keys():
            if key not in ret:
                ret[key] = [x[key] for x in data]
        return ret


def construct_dataset_init_kwargs(args, rank=0, nomad_flag=False, nomad_ft=False, online=False):
    return {
        "data_root": args.data_root,
        "dataset_file": args.dataset_file,
        "caption_column": args.caption_column,
        "video_column": args.video_column,
        "max_num_frames": args.max_num_frames,
        "id_token": args.id_token,
        "height_buckets": args.height_buckets,
        "width_buckets": args.width_buckets,
        "frame_buckets": args.frame_buckets,
        "load_tensors": args.load_tensors,
        "random_flip": False,
        "image_to_video": True,
        "num_frames": args.num_frames,
        "frame_interval": args.frame_interval,
        "camera_height": args.camera_height,
        "camera_width": args.camera_width,
        "height": args.height,
        "width": args.width,
        "flag": args.dataset_flag,
        "is_depth": args.is_depth,
        "map_flag": {
            'map_type': args.map_type,
        } if args.is_map else None,
        "rank": rank,
        "is_pc": args.is_pc,
        "test_camera": args.test_camera,
        "new_map": args.new_map,
        "small_test_data": args.small_test_data,
        "image_memory": args.image_memory,
        "online": online,
        "trainer": args.trainer,
        "map_size": args.map_size,
        "use_act_cond": args.use_act_cond,
    }

class VideoDataset(Dataset):
    def __init__(
        self,
        data_root: str,
        dataset_file: Optional[str] = None,
        caption_column: str = "text",
        video_column: str = "video",
        max_num_frames: int = 49,
        id_token: Optional[str] = None,
        height_buckets: List[int] = None,
        width_buckets: List[int] = None,
        frame_buckets: List[int] = None,
        load_tensors: bool = False,
        random_flip: Optional[float] = None,
        image_to_video: bool = False,
        num_frames: int = 16,
        frame_interval: int = 1,
        height=512,
        width=512,
        camera_height: int = 64,
        camera_width: int = 64,
        reload_data=False,
        is_depth=False,
        map_flag=None,
        is_pc=False,
        flag='all',
        rank=0,
        debug=False,
        test_camera=False,
        new_map=False,
        small_test_data=False,
        image_memory=False,
        online=False,
        trainer=None,
        map_size=256,
        use_act_cond=False,
    ) -> None:
        super().__init__()
        self.debug = debug
        self.test_camera = test_camera
        self.data_root = Path(data_root)
        self.dataset_file = dataset_file
        self.caption_column = caption_column
        self.video_column = video_column
        self.max_num_frames = max_num_frames
        self.id_token = f"{id_token.strip()} " if id_token else ""
        self.height_buckets = height_buckets or HEIGHT_BUCKETS
        self.width_buckets = width_buckets or WIDTH_BUCKETS
        self.frame_buckets = frame_buckets or FRAME_BUCKETS
        self.load_tensors = load_tensors
        self.random_flip = random_flip
        self.image_to_video = image_to_video
        self.new_map = new_map
        self.small_test_data = small_test_data
        self.image_memory = image_memory
        self.trainer = trainer
        self.use_act_cond = use_act_cond

        self.num_frames = num_frames
        self.frame_interval = frame_interval

        self.reload_data = reload_data
        self.flag = flag
        self.online = online

        self.resolutions = [
            (f, h, w) for h in self.height_buckets for w in self.width_buckets for f in self.frame_buckets
        ]
        
        self.map_flag = map_flag
        self.map_size = map_size
        if self.map_flag is not None:
            self.min_bound = np.array([-30, -10, -30])
            self.grid_size = np.array([0.25, 0.25, 0.25])
            if 'map_type' not in self.map_flag:
                self.map_flag['map_type'] = 'dino'
            if self.map_flag['map_type'] == 'dino_3d':
                self.grid_size = np.array([0.25 * 256 / self.map_size, 1, 0.25 * 256 / self.map_size])
            if self.map_flag['map_type'] == 'dino':
                self.map_position_feature = get_2d_sincos_pos_embed(64, (self.map_size, self.map_size)).reshape(self.map_size, self.map_size, 64)
            if self.map_flag['map_type'] == 'dino_3d':
                self.map_position_feature = get_3d_sincos_pos_embed(64, (self.map_size, self.map_size), 32).reshape(32, self.map_size, self.map_size, 64)
                self.map_position_feature = torch.tensor(self.map_position_feature, dtype=torch.float32).permute(1, 0, 2, 3)
            else:
                self.map_position_feature = None
            if self.map_position_feature is not None:
                self.map_position_feature = torch.tensor(self.map_position_feature)
            
        self.dataset_type = "habitat"
        self.is_depth = is_depth
        self.is_pc = is_pc

        self.samples = self._load_dataset()


        self.video_transforms = transforms.Compose(
            [
                transforms.Resize((int(height), int(width))),
                transforms.Lambda(self.scale_transform),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True),
            ]
        )
        self.map_transforms = transforms.Compose(
            [
                transforms.Resize((int(height), int(width))),
                transforms.Lambda(self.scale_transform),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True),
            ]
        )
        
        self.generator = np.random.RandomState(rank)

    @staticmethod
    def identity_transform(x):
        return x

    @staticmethod
    def scale_transform(x):
        return x / 255.0

    def get_randn_value(self, shape):
        return self.generator.rand(*shape)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        if isinstance(index, list):
            return index
        if self.debug:
            return self.getitem(index)
        for _ in range(40):
            try:
                return self.getitem(index)
            except Exception as e:
                index = (index+1) % len(self.samples)
        return self.getitem(index)

    def get_camera(self, pose, rotation):
        hfov = 90
        hfov = float(hfov) * np.pi / 180.
        entry = []
        entry.extend([1 / np.tan(hfov / 2.), 1 / np.tan(hfov / 2.), 0.5, 0.5, 0., 0.])
        rotation = quaternion.as_rotation_matrix(rotation)
        T_world_camera0 = np.eye(4)
        T_world_camera0[0:3,0:3] = rotation
        T_world_camera0[0:3,3] = pose
        entry.extend(T_world_camera0[:3].reshape(-1).tolist())
        return entry


    def find_index(self, index):
        return self.samples[index], None, []

    def get_depth(self, depth_paths, H, W):
        dframes = []
        for depth_path in depth_paths:
            if depth_path.endswith('.npy'):
                depth = torch.tensor(np.load(depth_path))
                depth = depth.permute(2, 0, 1)
                if H != depth.shape[1] or W != depth.shape[2]:
                    depth = resize(depth, (H, W), interpolation=InterpolationMode.NEAREST)
                dframes.append(depth)
        return dframes

    def get_pc(self, depths, cam_params, H, W):
        intrinsics = np.asarray([[cam_param.fx,
                        cam_param.fy,
                        cam_param.cx,
                        cam_param.cy]
                        for cam_param in cam_params], dtype=np.float32)
        K = torch.as_tensor(intrinsics)[None]
        c2w_poses = np.array([cam_param.c2w_mat for cam_param in cam_params], dtype=np.float32)
        c2w = torch.as_tensor(c2w_poses)[None]
        B, V = K.shape[:2]
        i, j = np.meshgrid(np.linspace(-1,1,H), np.linspace(1,-1,W))
        i = torch.tensor(i, device=c2w.device, dtype=c2w.dtype)
        j = torch.tensor(j, device=c2w.device, dtype=c2w.dtype)
        i = i.reshape([1, 1, H * W]).expand([B, V, H * W])          # [B, V, HxW]
        j = j.reshape([1, 1, H * W]).expand([B, V, H * W])          # [B, V, HxW]
        fx, fy, cx, cy = K.chunk(4, dim=-1)     # B,V, 1
        zs = depths.reshape(B, V, H * W) * 10
        xs = (i) / fx * zs
        ys = (j) / fy * zs
        zs = zs.expand_as(ys)
        pcs = torch.stack((xs, ys, -zs), dim=-1)              # B, V, HW, 3

        pcs = pcs @ c2w[..., :3, :3].transpose(-1, -2)        # B, V, HW, 3
        pcs = pcs + c2w[..., :3, 3].unsqueeze(-2)                                        # B, V, HW, 3\
        pcs = pcs.reshape(B, V, H, W, 3)
        return pcs / 30

    def getitem(self, index):
        start_time = time.time()
        sample, indices, image2map_indices = self.find_index(index)
        img_path = sample['img_path']
        length = sample['length']

        if len(indices) < self.num_frames:
            indices.extend([indices[-1]] * (self.num_frames - len(indices)))
            
        if isinstance(img_path, list):
            rgb_paths = [img_path[i] for i in indices]
            vframes = []
            for rgb_path in rgb_paths:
                rgb = F.pil_to_tensor(pil_loader(rgb_path))
                vframes.append(rgb)
            rgb_paths = [img_path[i] for i in image2map_indices]
            map_vframes = []
            for rgb_path in rgb_paths:
                rgb = F.pil_to_tensor(pil_loader(rgb_path))
                map_vframes.append(rgb)
        else:
            video_reader = VideoReader(img_path, ctx=cpu(0))
            tmp_vframes = video_reader.get_batch(indices+image2map_indices).asnumpy()
            vframes = [torch.tensor(frame).permute(2, 0, 1).float() for frame in tmp_vframes[:len(indices)]]
            map_vframes = [torch.tensor(frame).permute(2, 0, 1).float() for frame in tmp_vframes[len(indices):]]

        if len(vframes) < self.num_frames:
            vframes.extend([vframes[-1]] * (self.num_frames - len(vframes)))
        orig_H, orig_W = vframes[0].shape[1], vframes[0].shape[2]
        
        vframes = torch.stack([self.video_transforms(frame) for frame in vframes], dim=0)
        if len(map_vframes) > 0:
            map_vframes = torch.stack([self.map_transforms(frame) for frame in map_vframes], dim=0)
        transed_vframes = vframes
        _, H, W = vframes[0].shape   # (C, H, W)
        if self.is_depth:
            if isinstance(sample['depth_path'], list):
                depth_path = sample['depth_path']
                depth_paths = [depth_path[i] for i in indices]
                dframes = self.get_depth(depth_paths, H, W)
                map_depth_paths = [depth_path[i] for i in image2map_indices]
                map_dframes = self.get_depth(map_depth_paths, H, W)
            else:
                dframes = []
                base_path = os.path.dirname(sample['depth_path'])
                if not os.path.exists(os.path.join(base_path, 'depths.zarr')):
                    depths = np.load(sample['depth_path'])['depth']
                else:
                    try:
                        z = zarr.open(os.path.join(base_path, 'depths.zarr'), mode='r')
                        depths = z['depth']
                    except:
                        depths = np.load(sample['depth_path'])['depth']
                for i in indices:
                    depth = torch.tensor(depths[i])
                    depth = depth.permute(2, 0, 1)
                    if H != depth.shape[1] or W != depth.shape[2]:
                        depth = resize(depth, (H, W), interpolation=InterpolationMode.NEAREST)
                    dframes.append(depth)
                map_dframes = []
                for i in image2map_indices:
                    depth = torch.tensor(depths[i])
                    depth = depth.permute(2, 0, 1)
                    depth = resize(depth, (256, 256), interpolation=InterpolationMode.NEAREST)
                    map_dframes.append(depth)

            if len(dframes) < self.num_frames:
                dframes.extend([dframes[-1]] * (self.num_frames - len(dframes)))
            dframes = torch.stack(dframes, dim=0)
            dframes = dframes.repeat(1, 3, 1, 1)
            if len(map_dframes) > 0:
                map_dframes = torch.stack(map_dframes, dim=0)
                map_dframes = map_dframes.repeat(1, 3, 1, 1)
        else:
            dframes = None
            map_dframes = None
        scene_id = sample.get('scene_id', 0)
        camera_pose = [Camera(sample['camera'][i], type=self.dataset_type) for i in indices]
        map_camera_pose = [Camera(sample['camera'][i], type=self.dataset_type) for i in image2map_indices]

        
        if self.is_pc or self.map_flag is not None:
            if not self.new_map:
                pc = self.get_pc(dframes[None, :, 0], camera_pose, H, W)[0]  # T, H, W, 3
            else:
                pc = self.get_pc(map_dframes[None, :, 0], map_camera_pose, 256, 256)[0]  # T, H, W, 3
            pc = pc.permute(0, 3, 1, 2)
        else:
            pc = None

        if self.map_flag is not None:
            map_feature = torch.zeros((5, 3))
        else:
            map_feature = None


        local_plucker_embedding, global_plucker_embedding = get_plucker_embedding(camera_pose, H // 8, W // 8, orig_H // 8, orig_W // 8, type=self.dataset_type)    # T, 6, H, W
        if len(local_plucker_embedding) < self.num_frames:
            local_plucker_embedding = torch.cat([local_plucker_embedding] + [local_plucker_embedding[-1].unsqueeze(0)] * (self.num_frames - len(local_plucker_embedding)), dim=0)
        if len(global_plucker_embedding) < self.num_frames:
            global_plucker_embedding = torch.cat([global_plucker_embedding] + [global_plucker_embedding[-1].unsqueeze(0)] * (self.num_frames - len(global_plucker_embedding)), dim=0)


        instruction = sample.get('text', "Not provided")

        ret = {
            "video": transed_vframes,
            "image": transed_vframes[:1].clone(),
            "prompt": instruction,
            "camera": local_plucker_embedding,
            "global_camera": global_plucker_embedding,
            'depth': dframes,
            'map': map_feature,
            'scene_id': scene_id,
            'pc': pc,
            'camera_pose': camera_pose,
            'map_video': map_vframes if self.new_map else None,
            "indices": indices,
            'map_indices': image2map_indices,
            'path': img_path,
        }
        return ret


    def _load_dataset(self):
        samples = []

        cache_dir = self.data_root
        if self.flag == "train_test":
            flag = "train"
        else:
            flag = self.flag
        cache_path = f"{cache_dir}/{flag}_samples.json"
        cache_path = Path(cache_path)
        if cache_path.exists() and not self.reload_data:
            with open(cache_path, 'r') as f:
                samples = json.load(f)
        else:
            print('prepare dataset')
            data_path = str(self.data_root)
            sub_dirs = [0]
            for sub_dir in sub_dirs:
                total_files = glob(f'{data_path}' + "/*/*", recursive=True)
                for epi in total_files:
                    if not os.path.isdir(epi):
                        continue
                    scene_id = epi.split('/')[-2]
                    
                    if not os.path.exists(os.path.join(epi, 'video.mp4')):
                        image_flag = True
                        trajs = {
                            'img_path': [],
                            'depth_path': [],
                            'camera': [],
                            'length': 0,
                            'map_path': f'{data_path}/map_dino/{scene_id}_dino_{self.map_size}.npy',
                            'scene_id': scene_id,
                        }
                    else:
                        image_flag = False
                        # check
                        if not os.path.exists(os.path.join(epi, 'depths.npz')) and not os.path.exists(os.path.join(epi, 'depths.zarr')):
                            print(f"Depth file not found: {os.path.join(epi, 'depths')}")
                            continue
                        trajs = {
                            'img_path': os.path.join(epi, 'video.mp4'),
                            'depth_path': os.path.join(epi, 'depths.npz'),
                            'camera': [],
                            'length': 0,
                            'map_path': f'{data_path}/../map_dino/{scene_id}_dino_{self.map_size}.npy',
                            'scene_id': scene_id,
                        }
                    with open(os.path.join(epi, "episode.pkl"), 'rb') as f:
                        episode = pickle.load(f)
                    
                    for i in range(len(episode['camera_pose'])):
                        if image_flag:
                            img_path = os.path.join(epi, f'rgb_{i}.png')
                            trajs['img_path'].append(img_path)
                            trajs['depth_path'].append(os.path.join(epi, f'depth_{i}.npy'))
                        trajs['camera'].append(self.get_camera(episode['camera_pose'][i], episode['camera_rotation'][i]))
                        trajs['length'] += 1
                    trajs['text'] = 'A random room tour'
                    samples.append(trajs)
            print('total length:', len(samples))
            from copy import deepcopy
            orig_samples = deepcopy(samples)
            cache_path = f"{cache_dir}/all_samples.json"
            with open(cache_path, 'w') as f:
                json.dump(orig_samples, f)
            import random
            random.Random(9).shuffle(samples)
            train_cache_path = f"{cache_dir}/train_samples.json"
            test_cache_path = f"{cache_dir}/test_samples.json"
            train_samples = deepcopy(samples[:int(len(samples) * 0.9)])
            with open(train_cache_path, 'w') as f:
                json.dump(train_samples, f)
            test_samples = deepcopy(samples[int(len(samples) * 0.9):])
            with open(test_cache_path, 'w') as f:
                json.dump(test_samples, f)
        return samples
    


def quaternion_to_euler(q):
    w, x, y, z = quaternion.as_float_array(q)

    # Roll (x-axis rotation)
    roll = np.arctan2(2 * (y * z + w * x), w**2 + x**2 - y**2 - z**2)

    # Pitch (y-axis rotation)
    pitch = np.arcsin(-2 * (x * z - w * y))

    # Yaw (z-axis rotation)
    yaw = np.arctan2(2 * (x * y + w * z), w**2 - x**2 - y**2 + z**2)

    return roll, pitch, yaw

