import torch
import numpy as np
from packaging import version as pver


class Camera(object):
    def __init__(self, entry, type='habitat'):
        fx, fy, cx, cy = entry[0:4]
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        w2c_mat = np.array(entry[6:]).reshape(3, 4)
        w2c_mat_4x4 = np.eye(4)
        w2c_mat_4x4[:3, :] = w2c_mat
        if type == 'real':
            self.w2c_mat = w2c_mat_4x4
            self.c2w_mat = np.linalg.inv(w2c_mat_4x4)
        else:
            self.c2w_mat = w2c_mat_4x4
            self.w2c_mat = np.linalg.inv(w2c_mat_4x4)



def custom_meshgrid(*args):
    # ref: XXXX
    if pver.parse(torch.__version__) < pver.parse('1.10'):
        return torch.meshgrid(*args)
    else:
        return torch.meshgrid(*args, indexing='ij')



def ray_condition(K, c2w, H, W, device, flip_flag=None, type='real', depth=None):
    # c2w: B, V, 4, 4
    # K: B, V, 4
    B, V = K.shape[:2]
    i, j = np.meshgrid(np.linspace(-1,1,H), np.linspace(1,-1,W))
    i = torch.tensor(i, device=device, dtype=c2w.dtype)
    j = torch.tensor(j, device=device, dtype=c2w.dtype)
    i = i.reshape([1, 1, H * W]).expand([B, V, H * W])          # [B, V, HxW]
    j = j.reshape([1, 1, H * W]).expand([B, V, H * W])          # [B, V, HxW]

    fx, fy, cx, cy = K.chunk(4, dim=-1)     # B,V, 1
    if depth is None:
        zs = torch.ones_like(i)                 # [B, V, HxW]
    else:
        zs = depth[:, 0][None]  # B, V, H, W
    xs = (i) / fx * zs
    ys = (j) / fy * zs
    zs = zs.expand_as(ys)

    directions = torch.stack((xs, ys, -zs), dim=-1)              # B, V, HW, 3
    if depth is None:
        directions = directions / directions.norm(dim=-1, keepdim=True)             # B, V, HW, 3

    rays_d = directions @ c2w[..., :3, :3].transpose(-1, -2)        # B, V, HW, 3
    rays_o = c2w[..., :3, 3]                                        # B, V, 3
    rays_o = rays_o[:, :, None].expand_as(rays_d)                   # B, V, HW, 3
    # c2w @ dirctions
    rays_dxo = torch.linalg.cross(rays_o, rays_d)                          # B, V, HW, 3
    plucker = torch.cat([rays_dxo, rays_d], dim=-1)
    plucker = plucker.reshape(B, c2w.shape[1], H, W, 6)             # B, V, H, W, 6
    return plucker

def get_relative_pose(cam_params):
    abs_w2cs = [cam_param.w2c_mat for cam_param in cam_params]
    abs_c2ws = [cam_param.c2w_mat for cam_param in cam_params]
    source_cam_c2w = abs_c2ws[0]
    cam_to_origin = 0
    target_cam_c2w = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, -cam_to_origin],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ])
    abs2rel = target_cam_c2w @ abs_w2cs[0]
    ret_poses = [target_cam_c2w, ] + [abs2rel @ abs_c2w for abs_c2w in abs_c2ws[1:]]
    ret_poses = np.array(ret_poses, dtype=np.float32)
    return ret_poses


def get_plucker_embedding(cam_params, h, w, ori_h, ori_w, rescale_fxy=True, type='habitat', depth=None, only_global=False):
    sample_size = [h, w]
    sample_wh_ratio = sample_size[1] / sample_size[0]
    intrinsics = np.asarray([[cam_param.fx,
                                    cam_param.fy,
                                    cam_param.cx,
                                    cam_param.cy]
                                    for cam_param in cam_params], dtype=np.float32)
    intrinsics = torch.as_tensor(intrinsics)[None]

    # c2w_poses = get_relative_pose(cam_params)
    c2w_poses = np.array([cam_param.c2w_mat for cam_param in cam_params], dtype=np.float32)
    c2w = torch.as_tensor(c2w_poses)[None]

    global_plucker_embedding = ray_condition(intrinsics, c2w, sample_size[0], sample_size[1], device='cpu', type=type, depth=depth)[0].permute(0, 3, 1, 2).contiguous()
    # T, 6, H, W
    if not only_global:
        c2w_poses = get_relative_pose(cam_params)
        c2w = torch.as_tensor(c2w_poses)[None]

        local_plucker_embedding = ray_condition(intrinsics, c2w, sample_size[0], sample_size[1], device='cpu', type=type, depth=depth)[0].permute(0, 3, 1, 2).contiguous()
    else:
        local_plucker_embedding = None

    return local_plucker_embedding, global_plucker_embedding




def get_pc(depths, cam_params, H, W):
    # depths: B, V, H, W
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
