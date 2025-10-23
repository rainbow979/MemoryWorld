
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from training.utils import (
    get_optimizer,
    unwrap_model,
)
from diffusers.optimization import get_scheduler

import os
from einops import rearrange
from training.dataset import CollateFunction, construct_dataset_init_kwargs
from torch.utils.data import DataLoader
from ..utils.map_utils import construct_map

class BaseTrainer:
    def __init__(self, args, accelerator):
        self.args = args
        self.accelerator = accelerator
        self.device = self.accelerator.device
        self.build_model()
        self.modify_model()
        self.generator = torch.Generator(device=accelerator.device).manual_seed(args.seed) if args.seed else None

    def set_lora(self):
        pass

    def build_model(self):
        raise NotImplementedError("This method should be overridden by subclasses")

    def modify_model(self):
        args = self.args
        add_in_channels = add_out_channels = 0
        map_dim = 0
        add_in_channels = 0
        camera_dim = 0
        if args.is_depth:
            add_in_channels += 16
            add_out_channels += 16
        if args.is_pc:
            add_in_channels += 16
            add_out_channels += 16
        if args.i2v:
            add_in_channels = add_in_channels * 2 + 16
        if args.camera_flag == 'pe':
            camera_dim += 4*6
        if args.camera_encoder == 'normal':
            add_in_channels += camera_dim
            camera_dim = 0
        if args.is_map:
            if args.map_encoder == 'dino':
                feature_dim = 384
            elif args.map_encoder == 'clip':
                feature_dim = 768
            if args.image_memory:
                map_dim = feature_dim
            elif args.map_type == 'dino':
                map_dim = feature_dim+2+64
            elif args.map_type == 'dino_small':
                map_dim = feature_dim+2+64
            elif args.map_type == 'dino_3d':
                map_dim = feature_dim+3+64
            elif args.map_type == 'pc':
                map_dim = feature_dim+3
        self.modify_params = {
            "add_in_channels": add_in_channels,
            "add_out_channels": add_out_channels,
            "map_dim": map_dim,
            'camera_dim': camera_dim,
        }
        self.transformer.modify(**self.modify_params)
        self.accelerator.print("modify transformer")

    def build_map_model(self):
        args = self.args
        if args.map_encoder == 'dino':
            dino = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14_reg')
            dino.eval()
            dino.requires_grad_(False)
            dino.to(self.device)
            self.dino = dino
            
            dino_transforms = transforms.Compose([
                transforms.Resize((224, 224),
                            interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225],),
            ])
            self.dino_transforms = dino_transforms


    def build_optimizer(self, train=True):
        if not train:
            self.optimizer = None
            self.lr_scheduler = None
            return
        args = self.args
        transformer_parameters = list(filter(lambda p: p.requires_grad, self.transformer.parameters()))

        transformer_parameters_with_lr = {
            "params": transformer_parameters,
            "lr": args.learning_rate,
        }

        params_to_optimize = [transformer_parameters_with_lr]
        num_trainable_parameters = sum(param.numel() for model in params_to_optimize for param in model["params"])
        self.num_trainable_parameters = num_trainable_parameters
        use_deepspeed_optimizer = (
            self.accelerator.state.deepspeed_plugin is not None
            and "optimizer" in self.accelerator.state.deepspeed_plugin.deepspeed_config
        )
        use_deepspeed_scheduler = (
            self.accelerator.state.deepspeed_plugin is not None
            and "scheduler" in self.accelerator.state.deepspeed_plugin.deepspeed_config
        )

        self.optimizer = get_optimizer(
            params_to_optimize=params_to_optimize,
            optimizer_name=args.optimizer,
            learning_rate=args.learning_rate,
            beta1=args.beta1,
            beta2=args.beta2,
            beta3=args.beta3,
            epsilon=args.epsilon,
            weight_decay=args.weight_decay,
            prodigy_decouple=args.prodigy_decouple,
            prodigy_use_bias_correction=args.prodigy_use_bias_correction,
            prodigy_safeguard_warmup=args.prodigy_safeguard_warmup,
            use_8bit=args.use_8bit,
            use_4bit=args.use_4bit,
            use_torchao=args.use_torchao,
            use_deepspeed=use_deepspeed_optimizer,
            use_cpu_offload_optimizer=args.use_cpu_offload_optimizer,
            offload_gradients=args.offload_gradients,
        )
        if use_deepspeed_scheduler:
            from accelerate.utils import DummyScheduler

            lr_scheduler = DummyScheduler(
                name=args.lr_scheduler,
                optimizer=self.optimizer,
                total_num_steps=args.max_train_steps * self.accelerator.num_processes,
                num_warmup_steps=args.lr_warmup_steps * self.accelerator.num_processes,
            )
        else:
            lr_scheduler = get_scheduler(
                args.lr_scheduler,
                optimizer=self.optimizer,
                num_warmup_steps=args.lr_warmup_steps * self.accelerator.num_processes,
                num_training_steps=(args.max_train_steps) * self.accelerator.num_processes,
                num_cycles=args.lr_num_cycles,
                power=args.lr_power,
            )
        self.lr_scheduler = lr_scheduler

    def build_dataset(self):
        args = self.args
        if args.dataset_name == 'habitat':
            from training.dataset_v1 import VideoDatasetV1 as VideoDataset
        dataset_init_kwargs = construct_dataset_init_kwargs(args, rank=self.accelerator.process_index)
        train_dataset = VideoDataset(**dataset_init_kwargs)

        if self.accelerator.is_main_process:
            print('dataset:', len(train_dataset))

        collate_fn = CollateFunction(self.weight_dtype, args.load_tensors, is_depth=args.is_depth, is_map=args.is_map, is_pc=args.is_pc)

        train_dataloader = DataLoader(
            train_dataset,
            batch_size=args.train_batch_size,
            collate_fn=collate_fn,
            num_workers=args.dataloader_num_workers,
            pin_memory=args.pin_memory,
            shuffle=True,
        )
        self.train_dataset = train_dataset
        self.train_dataloader = train_dataloader
        if self.accelerator.is_main_process:
            dataset_init_kwargs['flag'] = 'test'
            test_dataset = VideoDataset(**dataset_init_kwargs)
            test_dataloader = DataLoader(
                test_dataset,
                batch_size=8,
                collate_fn=collate_fn,
                num_workers=4,
                pin_memory=args.pin_memory,
                shuffle=False,
            )
            self.test_dataset = test_dataset
            self.test_dataloader = test_dataloader

    def prepare(self):
        print('before:', len(self.train_dataloader))
        self.transformer, self.optimizer, self.train_dataloader, self.lr_scheduler = self.accelerator.prepare(
            self.transformer, self.optimizer, self.train_dataloader, self.lr_scheduler
        )
        print('after:', len(self.train_dataloader))

    def encode_camera(self, camera_embeds):
        # camera: (B, F, 6, H, W)
        camera_embeds = torch.cat([torch.zeros_like(camera_embeds[:, :1])]*3 + [camera_embeds], dim=1)
        camera_embeds = rearrange(camera_embeds, 'b (lf rf) c h w -> b lf (rf c) h w', rf=4)
        camera_embeds = camera_embeds.to(memory_format=torch.contiguous_format, dtype=self.weight_dtype)
        return camera_embeds

    def build_map(self, batch, args):
        accelerator = self.accelerator
        pcs = batch["pcs"]
        pcs = pcs.to('cpu', non_blocking=True)
        map_videos = batch["map_video"].to(accelerator.device, non_blocking=True)
        maps = construct_map(map_videos, pcs, self.dino_transforms, self.dino, accelerator.device, self.train_dataset.map_position_feature, train=args.dataset_flag=='train', image_memory=args.image_memory, map_type=args.map_type, debug=False, map_size=args.map_size, map_encoder=args.map_encoder)
        maps = maps.to(accelerator.device, dtype=self.weight_dtype, non_blocking=True)
        return maps

    def prepare_batch(self, batch, train=False):
        args = self.args
        accelerator = self.accelerator
        videos = batch["videos"].to(accelerator.device, non_blocking=True)
        # videos: B, F, C, H, W
        orig_videos = videos.clone()
        prompts = batch["prompts"]
        camera_embeds = batch["camera"].to(accelerator.device, non_blocking=True)
        randn_value = self.train_dataset.get_randn_value((videos.shape[0],))
        randn_value = torch.tensor(randn_value)
        videos = self.encode_videos(videos)
        if args.is_depth:
            depths = batch["depths"].to(accelerator.device, non_blocking=True)
            depths = self.normalize_depth(depths)
            depth_latents = self.encode_videos(depths)
            videos = torch.cat([videos, depth_latents], dim=2)
        image_latents = videos.clone()
        camera_embeds = self.encode_camera(camera_embeds)
        if args.is_map:
            maps = batch["maps"]
            global_camera_embeds = batch["global_camera"].to(accelerator.device, non_blocking=True)
            global_camera_embeds = self.encode_camera(global_camera_embeds)
            maps = maps.to(accelerator.device, dtype=self.weight_dtype, non_blocking=True)
            if args.new_map:
                maps = self.build_map(batch, args)
        else:
            global_camera_embeds = None
            maps = None
    
        if train:
            image_latents += 0.05 * torch.randn_like(image_latents)
        return videos, image_latents, camera_embeds, prompts, randn_value, global_camera_embeds, maps

    def prepare_input_and_conditions(self, noisy_video_latents, image_latents, camera_embeds, cond_token, randn_value):
        args = self.args
        image_ids = torch.where(randn_value < 0.9)
        not_image_ids = torch.where(randn_value >= 0.9)
        image_ids = np.array(image_ids)
        not_image_ids = np.array(not_image_ids)
        if 'I2V' in args.pretrained_model_name_or_path or args.i2v:
            image_latents[:, cond_token:, :] = 0
            noisy_model_input = torch.cat([noisy_video_latents.clone(), image_latents], dim=2)
            if args.camera_encoder == 'normal':
                noisy_model_input = torch.cat([noisy_model_input, camera_embeds], dim=2)
        else:
            noisy_video_latents[image_ids, :image_latents.shape[1], :image_latents.shape[2]] = image_latents[image_ids, :, :]
            noisy_model_input = torch.cat([noisy_video_latents.clone()], dim=2)
            if args.camera_encoder == 'normal':
                noisy_model_input = torch.cat([noisy_model_input, camera_embeds], dim=2)
        return noisy_model_input

    def normalize_depth(self, depths):
        return depths * 2 - 1

    def unnormalize_depth(self, depths):
        return (depths + 1) / 2

    def register_save_and_load(self):
        pass

    def build_pipe(self):
        pass

