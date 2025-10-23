import os
import numpy as np
import torch

import torch.nn.functional as F

import time

from numba import jit
import fpsample

# from pytorch3d 

def construct_map(videos, pcs, dino_transforms, dino, device, map_position_feature, train=False, image_memory=False, debug=False, map_type="dino_3d", map_size=256, map_encoder='dino'):
    start_time = time.time()
    min_bound = np.array([-30, -10, -30])
    grid_size = np.array([0.25 * 256 / map_size, 1, 0.25 * 256 / map_size])
    if map_type == 'dino_3d':
        grid_y = 32
    else:
        grid_y = 1
    map_shape = (map_size, grid_y, map_size)
    if map_encoder == 'dino':
        feature_dim = 384
    B, T, C, H, W = videos.shape
    videos = videos.reshape(B * T, C, H, W)
    videos = (videos + 1) / 2
    videos = videos.to(device, non_blocking=True)
    videos = dino_transforms(videos)
    with torch.no_grad():
        feature = dino.forward_features(videos.to(dtype=torch.float32))["x_norm_patchtokens"]
    B_f = feature.shape[0]
    if map_encoder == 'dino':
        patch_size = 16
        feature = feature.reshape(B_f, patch_size, patch_size, feature_dim)
    feature = feature.permute(0, 3, 1, 2)
    pcs = pcs.permute(0, 1, 3, 4, 2) * 30
    pc_H, pc_W = pcs.shape[2:4]
    
    pcs = pcs.to(dtype=torch.float32).numpy()
    total_map_feature = []
    pcs = pcs.reshape(B, -1, 3)
    feature = feature.reshape(B, T, feature_dim, patch_size, patch_size)
    for i in range(B):
        
        if 'dino' in map_type:
            tmp_feature = feature[i]
            tmp_feature = F.interpolate(tmp_feature, size=(pc_H, pc_W), mode='bilinear', align_corners=False)
            tmp_feature = tmp_feature.reshape(tmp_feature.shape[0], feature_dim, -1).permute(0, 2, 1).reshape(-1, feature_dim)
            indices = (pcs[i] - min_bound) / grid_size
            indices = indices.astype(np.int32)
            indices = np.clip(indices, 0, map_size - 1)
            if map_type == 'dino':
                indices[:, 1] = 0
            sort_index = np.lexsort((indices[:, 2], indices[:, 1], indices[:, 0]))
            indices = indices[sort_index]
            unique_index_bool = np.concatenate(([True], np.any(indices[1:] != indices[:-1], axis=1)))
            unique_index = indices[unique_index_bool]
            unique_index_i = np.concatenate((np.where(unique_index_bool)[0], [len(indices)]))
            sum_index = np.diff(unique_index_i)
            tmp_unique_index = unique_index
            tmp_sum_index = sum_index
            total_index = np.cumsum(sum_index)
            feature_index = np.arange(len(tmp_feature))
            feature_index = feature_index[sort_index]
            feature_index = np.split(feature_index, total_index[:-1])
            tmp_sum_rgb = [torch.max(tmp_feature[k], 0)[0] for k in feature_index]
            tmp_sum_rgb = torch.stack(tmp_sum_rgb, dim=0)
            tmp_sum_rgb = tmp_sum_rgb.to('cpu', non_blocking=True)
            map_feature = tmp_sum_rgb
            if map_type == 'dino_3d':
                line_feature = [torch.cat((
                    map_feature[i],
                    map_position_feature[unique_index[i][0], unique_index[i][1], unique_index[i][2]],
                    torch.tensor([unique_index[i][0] / map_size, unique_index[i][1] / 32, unique_index[i][2] / map_size])
                )) for i in range(len(unique_index))]
            else:
                line_feature = [torch.cat((
                    map_feature[i],
                    map_position_feature[unique_index[i][0], unique_index[i][2]],
                    torch.tensor([unique_index[i][0] / map_size, unique_index[i][2] / map_size])
                )) for i in range(len(unique_index))]
            map_feature = torch.stack(line_feature, dim=0)

        if train:
            randn_value = torch.tensor(np.random.rand(map_feature.shape[0]))
            map_indices = torch.where(randn_value > 0.20)
            map_feature = map_feature[map_indices]
        total_map_feature.append(map_feature)
    max_len = max([len(k) for k in total_map_feature])
    total_map_feature = [torch.cat((x, torch.zeros(max_len - len(x), x.shape[1]).to(device=x.device, non_blocking=True))) for x in total_map_feature]
    total_map_feature = torch.stack(total_map_feature, dim=0)
    del feature, tmp_feature, map_feature
    return total_map_feature