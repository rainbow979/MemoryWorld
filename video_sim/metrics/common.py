

import numpy as np
import torch
import lpips
from einops import rearrange
from torchmetrics.image import (
    StructuralSimilarityIndexMeasure,
    PeakSignalNoiseRatio,
)
import skimage
class Metrics:
    def __init__(self):
        self.loss_fn_alex = lpips.LPIPS(net='alex')
        self.psnr = PeakSignalNoiseRatio(data_range=1.0)
        self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0)
        
    def calc_lpips(self, v1, v2):
        v1 = torch.tensor(v1).float()
        v2 = torch.tensor(v2).float()
        v1 = 2 * (v1) - 1
        v2 = 2 * (v2) - 1
        v1 = rearrange(v1, 'b t h w c -> (b t) c h w')
        v2 = rearrange(v2, 'b t h w c -> (b t) c h w')
        distance = self.loss_fn_alex.forward(v1, v2)
        return np.mean(distance.detach().numpy())

    def calc_psnr(self, v1, v2):
        v1 = rearrange(v1, 'b t h w c -> (b t) c h w')
        v2 = rearrange(v2, 'b t h w c -> (b t) c h w')
        def peak_signal_noise_ratio(img1, img2, max_value=1):
            return skimage.metrics.peak_signal_noise_ratio(img1, img2, data_range=img1.max() - img1.min())
        psnr = np.mean([peak_signal_noise_ratio(v1[i], v2[i]) for i in range(len(v1))])
        return psnr

    def calc_ssim(self, v1, v2):
        v1 = rearrange(v1, 'b t h w c -> (b t) h w c')
        v2 = rearrange(v2, 'b t h w c -> (b t) h w c')
        def structural_similarity(img1, img2, max_value=1):
            ssim_value = skimage.metrics.structural_similarity(img1, img2, data_range=img1.max() - img1.min(), multichannel=True, channel_axis=2)
            return ssim_value
        ssim = np.mean([structural_similarity(v1[i], v2[i]) for i in range(len(v1))])
        return ssim

    def calc_all(self, v1, v2):
        return {
            'lpips': self.calc_lpips(v1, v2),
            'psnr': self.calc_psnr(v1, v2),
            'ssim': self.calc_ssim(v1, v2),
        }

