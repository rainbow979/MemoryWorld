
import os
import numpy as np
import torch
import torch.nn as nn
from .base import BaseTrainer
from accelerate import Accelerator, DistributedType, init_empty_weights
from diffusers import (
    AutoencoderKLCogVideoX,
    CogVideoXDPMScheduler,
    CogVideoXPipeline,
)
from transformers import AutoTokenizer, T5EncoderModel
from cogvideox.models import CogVideoModify as CogVideoXTransformer3DModel
from diffusers.training_utils import EMAModel
from diffusers.utils import export_to_video
from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
from training.utils import prepare_rotary_positional_embeddings, retrieve_timesteps, randn_tensor, unwrap_model
from training.text_encoder import compute_prompt_embeddings  # isort:skip
import pickle

from inference import inference, decode_latents

class CogVTrainer(BaseTrainer):
    def __init__(self, args, accelerator):
        super().__init__(args, accelerator)
    
    def encode_videos(self, encode_videos):
        # videos: (B, F, C, H, W)
        if encode_videos.shape[0] > 8:
            split_videos = torch.split(encode_videos, 8, dim=0)
        else:
            split_videos = [encode_videos]
        video_latents = []
        for videos in split_videos:
            videos = videos.permute(0, 2, 1, 3, 4)
            latent_dist = self.vae.encode(videos).latent_dist
            video_latent = latent_dist.sample()
            videos = video_latent * self.vae.config.scaling_factor
            videos = videos.permute(0, 2, 1, 3, 4)  # [B, F, C, H, W]
            videos = videos.to(memory_format=torch.contiguous_format, dtype=self.weight_dtype)
            video_latents.append(videos)
        videos = torch.cat(video_latents, dim=0)
        return videos

    def encode_text(self, prompts):
        prompt_embeds = compute_prompt_embeddings(
            self.tokenizer,
            self.text_encoder,
            prompts,
            self.model_config.max_text_seq_length,
            self.accelerator.device,
            self.weight_dtype,
            requires_grad=False,
        )
        return prompt_embeds

    def forward(self, model_input, image_latents, camera_embeds, randn_value, prompt_embeds, global_camera_embeds=None, maps=None, *argc, **kwargs):
        args = self.args
        if np.random.rand() < 0.7:
            cond_token = 1
        else:
            cond_token = 2
        batch_size, num_frames, num_channels, height, width = model_input.shape
        noise = torch.randn_like(model_input)
        timesteps = torch.randint(
            0,
            self.scheduler.config.num_train_timesteps,
            (batch_size,),
            dtype=torch.int64,
            device=model_input.device,
        )
        noisy_video_latents = self.scheduler.add_noise(model_input, noise, timesteps)
        noisy_model_input = self.prepare_input_and_conditions(
            noisy_video_latents, image_latents, camera_embeds, cond_token, randn_value
        )
        image_rotary_emb = self.prepare_position_embed(height, width, num_frames)
        model_output = self.transformer(
            hidden_states=noisy_model_input,
            encoder_hidden_states=prompt_embeds,
            timestep=timesteps,
            image_rotary_emb=image_rotary_emb,
            return_dict=False,
            local_camera_feature=camera_embeds if args.camera_flag != 'no' else None,
            camera_feature=global_camera_embeds if args.is_map else None,
            map_feature=maps if args.is_map else None,
        )[0]
        loss, rgb_loss, depth_loss = self.calc_loss(model_output, noisy_video_latents, timesteps, model_input)
        return loss, rgb_loss, depth_loss

    def calc_loss(self, model_output, noisy_video_latents, timesteps, target, *argc, **kwargs):
        args = self.args
        model_pred = self.scheduler.get_velocity(model_output, noisy_video_latents, timesteps)
        weights = 1 / (1 - self.alphas_cumprod[timesteps])
        while len(weights.shape) < len(model_pred.shape):
            weights = weights.unsqueeze(-1)
        loss = weights * (model_pred - target) ** 2
        if args.is_depth:
            rgb_loss = loss[:, :, :16].mean().detach().item()
            depth_loss = loss[:, :, 16:].mean().detach().item()
            depth_k = 0.5            
            loss = loss[:, :, :16] + loss[:, :, 16:] * depth_k
        else:
            rgb_loss = loss.mean().detach().item()
            depth_loss = 0
        loss = loss.mean()
        return loss, rgb_loss, depth_loss

    @torch.no_grad()
    def eval(self, save_path, global_step, eval_name='eval_videos', total_num=9):
        self.transformer.eval()
        args = self.args
        accelerator = self.accelerator
        save_path = os.path.join(save_path, eval_name)
        os.makedirs(save_path, exist_ok=True)
        total_videos = []
        total_gt_videos = []
        for step, batch in enumerate(self.test_dataloader):
            orig_videos = batch["videos"].to(accelerator.device, non_blocking=True).clone()
            videos, image_latents, camera_embeds, prompts, randn_value, global_camera_embeds, maps = self.prepare_batch(batch, train=False)
            cond_token = 1
            image_latents[:, cond_token:, :] = 0

            prompt_embeds = self.encode_text(prompts)
            batch_size, num_frames, num_channels, height, width = videos.shape
            shape = (batch_size, num_frames, num_channels, height, width)

            num_inference_steps = args.inference_step
            timesteps, num_inference_steps = retrieve_timesteps(self.scheduler, num_inference_steps, accelerator.device, None)
            _num_timesteps = len(timesteps)
            
            noisy_video_latents = randn_tensor(shape, self.generator, accelerator.device, self.weight_dtype)
            noisy_video_latents = noisy_video_latents * self.scheduler.init_noise_sigma
            image_rotary_emb = self.prepare_position_embed(height, width, num_frames)
            with torch.no_grad():
                output = inference(
                    self.transformer,
                    self.scheduler,
                    noisy_video_latents,
                    prompt_embeds,
                    timesteps,
                    num_inference_steps,
                    image_rotary_emb,
                    accelerator,
                    _num_timesteps,
                    args,
                    self.pipe,
                    self.generator,
                    camera_embeds=camera_embeds if args.camera_flag != 'no' else None,
                    image_latents=image_latents,
                    map_feature=maps if args.is_map else None,
                    global_camera_embeds=global_camera_embeds if args.is_map else None,
                    mask_image=False,
                    map_tmp_flag=True if args.is_map else False,
                ).detach()
            with torch.no_grad():
                slice_outputs = output[:, :, :16].split(4)
                video = [decode_latents(self.vae, slices, self.VAE_SCALING_FACTOR) for slices in slice_outputs]
                video = torch.cat(video)
                video = self.pipe.video_processor.postprocess_video(video=video, output_type="np")
            orig_videos = orig_videos.permute(0, 2, 1, 3, 4)
            orig_videos = self.pipe.video_processor.postprocess_video(video=orig_videos, output_type="np")
            total_videos.append(video)
            total_gt_videos.append(orig_videos)
            video = np.concatenate([video, orig_videos], axis=-2)
            video = np.concatenate([video[i] for i in range(min(video.shape[0], 4))], axis=-3)
            
            export_to_video(video, f'{save_path}/{step}_pred.mp4', fps=1)
            if step >= total_num:
                break
        total_videos = np.concatenate(total_videos, axis=0)
        total_gt_videos = np.concatenate(total_gt_videos, axis=0)
        metrics_log = self.metrics_model.calc_all(total_videos, total_gt_videos)
        self.transformer.train()
        return metrics_log

    def prepare_position_embed(self, height, width, num_frames):
        model_config = self.model_config
        image_rotary_emb = (
            prepare_rotary_positional_embeddings(
                height=height * self.VAE_SCALE_FACTOR_SPATIAL,
                width=width * self.VAE_SCALE_FACTOR_SPATIAL,
                num_frames=num_frames,
                vae_scale_factor_spatial=self.VAE_SCALE_FACTOR_SPATIAL,
                patch_size=model_config.patch_size,
                patch_size_t=model_config.patch_size_t if hasattr(model_config, "patch_size_t") else None,
                attention_head_dim=model_config.attention_head_dim,
                device=self.accelerator.device,
            )
            if model_config.use_rotary_positional_embeddings
            else None
        )
        return image_rotary_emb

    def build_model(self):
        args = self.args
        self.tokenizer = AutoTokenizer.from_pretrained(
            args.pretrained_model_name_or_path,
            subfolder="tokenizer",
            revision=args.revision,
        )
        self.text_encoder = T5EncoderModel.from_pretrained(
            args.pretrained_model_name_or_path,
            subfolder="text_encoder",
            revision=args.revision,
        )
        load_dtype = torch.bfloat16
        transformer = CogVideoXTransformer3DModel.from_pretrained(
            args.pretrained_model_name_or_path,
            subfolder="transformer",
            torch_dtype=load_dtype,
            revision=args.revision,
            variant=args.variant,
        )
        if 'I2V' in args.pretrained_model_name_or_path or args.i2v:
            try:
                del transformer.patch_embed.pos_embedding
                transformer.patch_embed.use_learned_positional_embeddings = False
                transformer.config.use_learned_positional_embeddings = False
            except:
                pass
        self.transformer = transformer
        self.vae = AutoencoderKLCogVideoX.from_pretrained(
            args.pretrained_model_name_or_path,
            subfolder="vae",
            revision=args.revision,
            variant=args.variant,
        )

        self.scheduler = CogVideoXDPMScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")

        if args.enable_slicing:
            self.vae.enable_slicing()
        if args.enable_tiling:
            self.vae.enable_tiling()

        self.text_encoder.requires_grad_(False)
        self.vae.requires_grad_(False)

        self.model_config = self.transformer.module.config if hasattr(self.transformer, "module") else self.transformer.config
        VAE_SCALING_FACTOR = self.vae.config.scaling_factor
        VAE_SCALE_FACTOR_SPATIAL = 2 ** (len(self.vae.config.block_out_channels) - 1)
        self.VAE_SCALING_FACTOR = VAE_SCALING_FACTOR
        self.VAE_SCALE_FACTOR_SPATIAL = VAE_SCALE_FACTOR_SPATIAL

        self.alphas_cumprod = self.scheduler.alphas_cumprod.to(self.accelerator.device, dtype=torch.float32)

    def set_grad(self):
        args = self.args
        if not args.is_map and not args.use_lora:
            self.transformer.requires_grad_(True)
        else:
            self.transformer.requires_grad_(False)
            self.transformer.map_mlp.requires_grad_(True)
            self.transformer.camera_mlp.requires_grad_(True)
            self.transformer.map_blocks.requires_grad_(True)

    def to(self, device, dtype=None):
        self.device = device
        self.weight_dtype = dtype
        if dtype is not None:
            self.text_encoder.to(dtype)
            self.transformer.to(dtype)
            self.vae.to(dtype)
        self.text_encoder.to(device)
        self.transformer.to(device)
        self.vae.to(device)

    def build_ema(self):
        args = self.args
        load_dtype = torch.bfloat16
        ema_transformer3d = CogVideoXTransformer3DModel.from_pretrained(
            args.pretrained_model_name_or_path,
            subfolder="transformer",
            torch_dtype=load_dtype,
            revision=args.revision,
            variant=args.variant,
        )
        ema_transformer3d.requires_grad_(False)
        ema_transformer3d.modify(**self.modify_params)
        ema_transformer3d = EMAModel(ema_transformer3d.parameters(), decay=0.999, power=3/4, model_cls=CogVideoXTransformer3DModel, model_config=ema_transformer3d.config, use_ema_warmup=True)
        ema_transformer3d.to(self.device, dtype=self.weight_dtype)
        self.ema_transformer3d = ema_transformer3d

    def build_pipe(self):
        self.pipe = CogVideoXPipeline.from_pretrained(
            self.args.pretrained_model_name_or_path,
            transformer=self.accelerator.unwrap_model(self.transformer),
            scheduler=self.scheduler,
            vae=self.accelerator.unwrap_model(self.vae),
            text_encoder=self.accelerator.unwrap_model(self.text_encoder),
            revision=self.args.revision,
            variant=self.args.variant,
            torch_dtype=self.weight_dtype,
        )

    def load_from_scratch(self, input_dir):
        self.accelerator.print('loading from sft')
        args = self.args
        init_under_meta = True
        load_model = CogVideoXTransformer3DModel.from_pretrained_modify(os.path.join(input_dir, "transformer"), **self.modify_params)
        if 'I2V' in args.pretrained_model_name_or_path or args.i2v:
            try:
                del load_model.patch_embed.pos_embedding
                load_model.patch_embed.use_learned_positional_embeddings = False
                load_model.config.use_learned_positional_embeddings = False
            except:
                pass
        self.transformer.register_to_config(**load_model.config)
        self.transformer.load_state_dict(load_model.state_dict(), assign=init_under_meta)
        del load_model
        if args.use_ema:
            self.ema_transformer3d.load_state_dict(CogVideoXTransformer3DModel.from_pretrained_modify(os.path.join(input_dir, "transformer"), **self.modify_params).state_dict())
            self.ema_transformer3d.to(self.device, dtype=self.weight_dtype)

    def set_lora(self):
        transformer_lora_config = LoraConfig(
            r=self.args.lora_rank,
            lora_alpha=self.args.lora_alpha,
            init_lora_weights=True,
            target_modules=["to_k", "to_q", "to_v", "to_out.0"],
        )
        self.transformer.add_adapter(transformer_lora_config)
        

    def save_model(self, save_path):
        model = unwrap_model(self.accelerator, self.transformer)
        args = self.args
        if not args.use_lora:
            model.save_pretrained(
                os.path.join(save_path, "transformer"), safe_serialization=True, max_shard_size="5GB"
            )
        else:
            requires_grad_state_dict = {
                k.replace("default.", ""): v for k, v in model.named_parameters() if v.requires_grad
            }
            CogVideoXPipeline.save_lora_weights(
                os.path.join(save_path, "lora"),
                transformer_lora_layers=requires_grad_state_dict,
            )

    def save_ema(self, save_path):
        tmp_model = CogVideoXTransformer3DModel.from_pretrained_modify(os.path.join(save_path, "transformer"), **self.modify_params)
        self.ema_transformer3d.copy_to(tmp_model.parameters())
        tmp_model.save_pretrained(os.path.join(save_path, "transformer_ema"), safe_serialization=True, max_shard_size="10GB")
        del tmp_model

    def register_save_and_load(self):
        args = self.args
        accelerator = self.accelerator
        def save_model_hook(models, weights, output_dir):
            if self.accelerator.is_main_process:
                transformer_requires_grad_state_dict = {}
                for model in models:
                    if isinstance(unwrap_model(self.accelerator, model), type(unwrap_model(self.accelerator, self.transformer))):
                        model = unwrap_model(self.accelerator, model)
                        if not args.use_lora:
                            model.save_pretrained(
                                os.path.join(output_dir, "transformer"), safe_serialization=True, max_shard_size="10GB"
                            )
                        else:
                            requires_grad_state_dict = {
                                k.replace("default.", ""): v for k, v in model.named_parameters() if v.requires_grad
                            }
                            transformer_requires_grad_state_dict.update(requires_grad_state_dict)
                    else:
                        raise ValueError(f"Unexpected save model: {model.__class__}")

                    if weights:
                        weights.pop()
                if args.use_lora:
                    CogVideoXPipeline.save_lora_weights(
                        os.path.join(output_dir, "lora"),
                        transformer_lora_layers=transformer_requires_grad_state_dict,
                    )

        def load_model_hook(models, input_dir):
            transformer_ = None
            init_under_meta = False
            if not accelerator.distributed_type == DistributedType.DEEPSPEED:
                while len(models) > 0:
                    model = models.pop()

                    if isinstance(unwrap_model(accelerator, model), type(unwrap_model(accelerator, self.transformer))):
                        transformer_ = unwrap_model(accelerator, model)
                    else:
                        raise ValueError(f"Unexpected save model: {unwrap_model(accelerator, model).__class__}")
            else:
                with init_empty_weights():
                    transformer_ = CogVideoXTransformer3DModel.from_config(
                        args.pretrained_model_name_or_path, subfolder="transformer"
                    )
                    init_under_meta = True

            load_model = CogVideoXTransformer3DModel.from_pretrained_modify(os.path.join(input_dir, "transformer"), **self.modify_params)
            if 'I2V' in args.pretrained_model_name_or_path or args.i2v:
                try:
                    del load_model.patch_embed.pos_embedding
                    load_model.patch_embed.use_learned_positional_embeddings = False
                    load_model.config.use_learned_positional_embeddings = False
                except:
                    pass
            transformer_.register_to_config(**load_model.config)
            transformer_.load_state_dict(load_model.state_dict(), assign=init_under_meta)
            del load_model

            if args.use_ema:
                self.ema_transformer3d.load_state_dict(CogVideoXTransformer3DModel.from_pretrained_modify(os.path.join(input_dir, "transformer_ema"), **self.modify_params).state_dict())
                self.ema_transformer3d.to(accelerator.device, dtype=self.weight_dtype)

        accelerator.register_save_state_pre_hook(save_model_hook)
        accelerator.register_load_state_pre_hook(load_model_hook)