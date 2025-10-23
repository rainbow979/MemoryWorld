
import gc
import logging
import math
import os
import shutil
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict

import diffusers
import torch
import transformers
import wandb
from accelerate import Accelerator, DistributedType, init_empty_weights
from accelerate.logging import get_logger
from accelerate.utils import (
    DistributedDataParallelKwargs,
    InitProcessGroupKwargs,
    ProjectConfiguration,
    set_seed,
)
from diffusers import (
    AutoencoderKLCogVideoX,
    CogVideoXDPMScheduler,
    CogVideoXPipeline,
    # CogVideoXTransformer3DModel,
)
from cogvideox.models import CogVideoModify as CogVideoXTransformer3DModel
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
from diffusers.optimization import get_scheduler
from diffusers.training_utils import cast_training_params
from diffusers.utils import export_to_video
from diffusers.utils.hub_utils import load_or_create_model_card, populate_model_card
from huggingface_hub import create_repo, upload_folder
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer, T5EncoderModel
from diffusers.training_utils import EMAModel

from args import get_args  # isort:skip
from torch.utils.data import Dataset, Sampler
from dataset import VideoDataset, CollateFunction, construct_dataset_init_kwargs  # isort:skip
from text_encoder import compute_prompt_embeddings  # isort:skip
from utils import (
    get_gradient_norm,
    get_optimizer,
    prepare_rotary_positional_embeddings,
    print_memory,
    reset_memory,
    unwrap_model,
    modify_transformer,
    output_gpu_memory,
    Timer,
    randn_tensor,
    retrieve_timesteps,
)  # isort:skip

import imageio
import numpy as np
from einops import rearrange

from contextlib import nullcontext
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import time
import open3d as o3d

from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
from diffusers.training_utils import EMAModel

logger = get_logger(__name__)

from diffusers.utils import convert_unet_state_dict_to_peft


import math
from diffusers.utils import export_to_video



def encode_image(vae, image, VAE_SCALING_FACTOR, weight_dtype):
    images = image.permute(0, 2, 1, 3, 4)  # [batch_size, num_channels, num_frames, height, width]
    with torch.no_grad():
        image_latent_dist = vae.encode(images).latent_dist
    image_latents = image_latent_dist.sample() * VAE_SCALING_FACTOR
    image_latents = image_latents.permute(0, 2, 1, 3, 4)  # [B, F, C, H, W]
    image_latents = image_latents.to(memory_format=torch.contiguous_format, dtype=weight_dtype)
    return image_latents

def decode_latents(vae, latents, VAE_SCALING_FACTOR):
    latents = latents.permute(0, 2, 1, 3, 4)  # [batch_size, num_channels, num_frames, height, width]
    latents = 1 / VAE_SCALING_FACTOR * latents
    with torch.no_grad():
        frames = vae.decode(latents).sample
    return frames

def inference(
    transformer,
    scheduler,
    latents,
    prompt_embeds,
    timesteps,
    num_inference_steps,
    image_rotary_emb,
    accelerator,
    _num_timesteps,
    args,
    pipe,
    generator,
    camera_embeds=None,
    image_latents=None,
    map_feature=None,
    global_camera_embeds=None,
    pc_latents=None,
    mask_image=False,
    mask_pc=False,
    map_tmp_flag=False,
    guidance_scale=None,
):
    
    if guidance_scale is None:
        guidance_scale = args.guidance_scale
    do_classifier_free_guidance = False
    process_bar = tqdm(range(num_inference_steps), desc="Inference", leave=False)
    eta = 0.0
    extra_step_kwargs = pipe.prepare_extra_step_kwargs(generator, eta)
    num_warmup_steps = max(len(timesteps) - num_inference_steps * scheduler.order, 0)
    output_type = "pil"
    prompt_embeds = torch.cat([prompt_embeds] * 2) if do_classifier_free_guidance else prompt_embeds
    tmp_image_latents = torch.cat([image_latents] * 2) if do_classifier_free_guidance else image_latents
    if map_feature is not None:
        tmp_map_feature = torch.cat([map_feature] * 2) if do_classifier_free_guidance else map_feature
    else:
        tmp_map_feature = None
    if global_camera_embeds is not None:
        global_camera_embeds = torch.cat([global_camera_embeds] * 2) if do_classifier_free_guidance else global_camera_embeds
    with process_bar:
        old_pred_original_sample = None
        for i, t in enumerate(timesteps):
            latent_model_input = torch.cat([latents] * 2) if do_classifier_free_guidance else latents
            latent_model_input = scheduler.scale_model_input(latent_model_input, t)

            timestep = t.expand(latent_model_input.shape[0])
            tmp_camera_embeds = torch.cat([torch.zeros_like(camera_embeds).to(camera_embeds.device, camera_embeds.dtype), camera_embeds]) if do_classifier_free_guidance else camera_embeds
            
            if 'I2V' in args.pretrained_model_name_or_path or args.i2v:
                latent_model_input = torch.cat([latent_model_input, tmp_image_latents], dim=2)
                if args.camera_encoder == 'normal':
                    latent_model_input = torch.cat([latent_model_input, tmp_camera_embeds], dim=2)

            # predict noise model_output
            with torch.no_grad():
                noise_pred = transformer(
                    hidden_states=latent_model_input,
                    encoder_hidden_states=prompt_embeds,
                    timestep=timestep,
                    image_rotary_emb=image_rotary_emb,
                    attention_kwargs=None,
                    return_dict=False,
                    local_camera_feature=tmp_camera_embeds if args.camera_flag != 'no' else None,
                    camera_feature=global_camera_embeds,
                    map_feature=tmp_map_feature,
                )[0].detach()

                if map_tmp_flag:
                    un_noise_pred = transformer(
                        hidden_states=latent_model_input,
                        encoder_hidden_states=prompt_embeds,
                        timestep=timestep,
                        image_rotary_emb=image_rotary_emb,
                        attention_kwargs=None,
                        return_dict=False,
                        local_camera_feature=tmp_camera_embeds if args.camera_flag != 'no' else None,
                        camera_feature=global_camera_embeds,
                        map_feature=torch.zeros_like(tmp_map_feature).to(tmp_map_feature.device, tmp_map_feature.dtype),
                    )[0].detach()
                    un_noise_pred = un_noise_pred.float()

            noise_pred = noise_pred.float()

            if args.use_dynamic_cfg:
                tmp_guidance_scale = 1 + guidance_scale * (
                    (1 - math.cos(math.pi * ((num_inference_steps - t.item()) / num_inference_steps) ** 5.0)) / 2
                )
            if do_classifier_free_guidance:
                noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

            if map_tmp_flag:
                noise_pred = un_noise_pred + guidance_scale * (noise_pred - un_noise_pred)

            # compute the previous noisy sample x_t -> x_t-1
            if not isinstance(scheduler, CogVideoXDPMScheduler):
                latents = scheduler.step(noise_pred, t, latents, **extra_step_kwargs, return_dict=False)[0]
            else:
                latents, old_pred_original_sample = scheduler.step(
                    noise_pred,
                    old_pred_original_sample,
                    t,
                    timesteps[i - 1] if i > 0 else None,
                    latents,
                    **extra_step_kwargs,
                    return_dict=False,
                )
            latents = latents.to(prompt_embeds.dtype)
            
            if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % scheduler.order == 0):
                process_bar.update()
    
    return latents

