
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
)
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
from torch.utils.data import Dataset, Sampler  # isort:skip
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
    get_weight_dtype,
)  # isort:skip

from utils_new.accelerate_utils import (
    build_accelerator,
)
from utils_new.ckpt_utils import remove_ckpt

import imageio
import numpy as np
from einops import rearrange

from cogvideox.models import CogVideoModify as CogVideoXTransformer3DModel
from contextlib import nullcontext

from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
from diffusers.utils import convert_unet_state_dict_to_peft
import time

from video_sim.metrics.common import Metrics
logger = get_logger(__name__)

DEBUG=True

def main(args):
    accelerator = build_accelerator(args)

    args.num_processes = accelerator.num_processes

    if args.trainer == 'cogv':
        from video_sim.trainer.cogv import CogVTrainer as Trainer
    trainer = Trainer(args, accelerator)
    weight_dtype = get_weight_dtype(accelerator)
    trainer.to(accelerator.device, dtype=weight_dtype)
    if args.use_ema:
        trainer.build_ema()
    trainer.build_pipe()
    if args.gradient_checkpointing:
        trainer.transformer.enable_gradient_checkpointing()
        
    from utils import get_ckpt_path 
    global_step, initial_global_step, path = get_ckpt_path(args, accelerator)
    trainer.set_grad()
    if not DEBUG:
        if global_step > 0 and path is not None:
            if not args.use_lora:
                trainer.load_from_scratch(os.path.join(args.output_dir, path))
            else:
                pass
        else:
            if args.prev_ckpt is not None:
                trainer.load_from_scratch(args.prev_ckpt)
        if args.use_lora:
            trainer.set_lora()
            if global_step > 0:
                trainer.load_from_lora(os.path.join(args.output_dir, path))
    if args.mixed_precision == "fp16":
        cast_training_params([trainer.transformer], dtype=torch.float32)
    trainer.register_save_and_load()
    if args.new_map:
        trainer.build_map_model()
    
    trainer.build_optimizer()
    trainer.build_dataset()
    trainer.prepare()
    # We need to recalculate our total training steps as the size of the training dataloader may have changed.
    num_update_steps_per_epoch = math.ceil(len(trainer.train_dataloader) / args.gradient_accumulation_steps)
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    # We need to initialize the trackers we use, and also store our configuration.
    # The trackers initializes automatically on the main process.
    max_memory = 0.
    if accelerator.is_main_process:
        tracker_name = args.tracker_name or "cogvideox-sft"
        accelerator.init_trackers(tracker_name, config=vars(args))
        accelerator.print("===== Memory before training =====")
        max_memory = print_memory(accelerator.device)
    # Train!
    total_batch_size = args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps
    accelerator.print("***** Running training *****")
    accelerator.print(f"  Num trainable parameters = {trainer.num_trainable_parameters}")
    accelerator.print(f"  Num examples = {len(trainer.train_dataset)}")
    accelerator.print(f"  Num batches each epoch = {len(trainer.train_dataloader)}")
    accelerator.print(f"  Num epochs = {args.num_train_epochs}")
    accelerator.print(f"  Instantaneous batch size per device = {args.train_batch_size}")
    accelerator.print(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    accelerator.print(f"  Gradient accumulation steps = {args.gradient_accumulation_steps}")
    accelerator.print(f"  Total optimization steps = {args.max_train_steps}")

    progress_bar = tqdm(
        range(0, args.max_train_steps),
        initial=initial_global_step,
        desc="Steps",
        # Only show the progress bar once on each machine.
        disable=not accelerator.is_local_main_process,
    )


    if args.load_tensors:
        del vae, text_encoder
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(accelerator.device)

    
    # if accelerator.is_main_process:
    print('begin training')
    timers = {}
    timer_keys = [
        "encode",
        "text",
        "diffusion",
        "backward",
        "map",
    ]
    for key in timer_keys:
        if args.record_time and accelerator.is_main_process:
            timers[key] = Timer(key, log=False)
        else:
            timers[key] = nullcontext()
    start_time = time.time()
    data_start_time = time.time()
    data_total_time = 0
    first_epoch = global_step // num_update_steps_per_epoch
    
    trainer.metrics_model = Metrics()
    
    # torch.autograd.set_detect_anomaly(True)
    for epoch in range(first_epoch, args.num_train_epochs):
        trainer.transformer.train()

        for step, batch in enumerate(trainer.train_dataloader):
            models_to_accumulate = [trainer.transformer]
            
            with accelerator.accumulate(models_to_accumulate):
                
                with timers["encode"] as encode_time_t:
                    videos, image_latents, camera_embeds, prompts, randn_value, global_camera_embeds, maps = trainer.prepare_batch(batch, train=True)
                model_input = videos

                # Encode prompts
                with timers["text"] as text_time_t:
                    prompt_embeds = trainer.encode_text(prompts)
                
                # trick for the large encode time if gradient_steps>1
                gradient_steps = 1
                for _ in range(gradient_steps):

                    # Predict the noise residual
                    with timers["diffusion"] as diffusion_time_t:
                        loss, rgb_loss, depth_loss = trainer.forward(
                            model_input=model_input,
                            image_latents=image_latents,
                            camera_embeds=camera_embeds,
                            randn_value=randn_value,
                            prompt_embeds=prompt_embeds,
                            global_camera_embeds=global_camera_embeds if args.is_map else None,
                            maps=maps if args.is_map else None,
                        )
                    with timers["backward"] as backward_loss_time_t:
                        accelerator.backward(loss)
                    if global_step % 20 == 0 and args.record_time and accelerator.is_main_process:
                        max_memory = print_memory(accelerator.device, print_flag=False)

                    if accelerator.sync_gradients:
                        gradient_norm_before_clip = get_gradient_norm(trainer.transformer.parameters())
                        accelerator.clip_grad_norm_(trainer.transformer.parameters(), args.max_grad_norm)
                        gradient_norm_after_clip = get_gradient_norm(trainer.transformer.parameters())

                    if accelerator.state.deepspeed_plugin is None:
                        trainer.optimizer.step()
                        trainer.optimizer.zero_grad()

                    if not args.use_cpu_offload_optimizer:
                        trainer.lr_scheduler.step()
            # Checks if the accelerator has performed an optimization step behind the scenes
            eval_logs = {}
            if accelerator.sync_gradients:
                if args.use_ema:
                    trainer.ema_transformer3d.step(trainer.transformer.parameters())
                progress_bar.update(1)
                global_step += 1

                
                if (global_step > 0 and global_step % args.checkpointing_steps == 0) or DEBUG:
                    if accelerator.is_main_process or accelerator.distributed_type == DistributedType.DEEPSPEED:
                        # _before_ saving state, check if this save would set us over the `checkpoints_total_limit`
                        remove_ckpt(args)

                        save_step = global_step // 2000 * 2000
                        save_path = os.path.join(args.output_dir, f"checkpoint-{save_step}")
                        if not DEBUG:
                            trainer.save_model(save_path)
                        print('save successful')
                        if accelerator.is_main_process:
                            if args.use_ema and (global_step % args.checkpointing_steps == 0):
                                trainer.save_ema(save_path)
                            if global_step % 2000 == 0 or DEBUG:
                                eval_logs = trainer.eval(save_path, global_step)
                    accelerator.wait_for_everyone()
            
            last_lr = trainer.lr_scheduler.get_last_lr()[0] if trainer.lr_scheduler is not None else args.learning_rate
            logs = {"loss": loss.detach().item(), "lr": last_lr, "memory": max_memory}
            logs.update(eval_logs)
            if args.is_depth:
                logs["rgb_loss"] = rgb_loss
                logs["depth_loss"] = depth_loss
            if args.record_time and accelerator.is_main_process:
                for key in timer_keys:
                    logs[f"{key}_t"] = round(timers[key].total_time, 1)
                logs[f"sum_t"] = round(time.time() - start_time, 1)
            if accelerator.is_main_process:
                wandb.log(logs, step=global_step)
            progress_bar.set_postfix(**logs)
            accelerator.log(logs, step=global_step)
            data_start_time = time.time()
            if global_step >= args.max_train_steps:
                break
    accelerator.end_training()


if __name__ == "__main__":
    args = get_args()
    main(args)
