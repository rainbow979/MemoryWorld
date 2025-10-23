export PYTHONPATH=$PYTHONPATH:./
export TOKENIZERS_PARALLELISM=true
GPU_IDS="0"

# Training Configurations
# Experiment with as many hyperparameters as you want!
LEARNING_RATES=("5e-5")
LR_SCHEDULES=("cosine_with_restarts")
OPTIMIZERS=("adamw")
MAX_TRAIN_STEPS=("30000")

# Single GPU uncompiled training
ACCELERATE_CONFIG_FILE="accelerate_configs/deepspeed.yaml"
DATA_ROOT=/data_path
CAPTION_COLUMN="captions.txt"
VIDEO_COLUMN="videos.txt"

MODELS="THUDM/CogVideoX-2b"

NNODES=x
NUM_PROCESSES=x
NODE_RANK=x


PREV_CKPT=/model_ckpt


for learning_rate in "${LEARNING_RATES[@]}"; do
  for lr_schedule in "${LR_SCHEDULES[@]}"; do
    for optimizer in "${OPTIMIZERS[@]}"; do
      for steps in "${MAX_TRAIN_STEPS[@]}"; do
        output_dir=/save_path

        cmd="accelerate launch --config_file $ACCELERATE_CONFIG_FILE \
          --num_machines $NNODES \
          --num_processes $NUM_PROCESSES \
          --machine_rank $NODE_RANK \
          --main_process_ip $MASTER_ADDR \
          --main_process_port $MASTER_PORT \
          training/train_sft.py \
          --record_time 1 \
          --pretrained_model_name_or_path $MODELS \
          --data_root $DATA_ROOT \
          --num_frames 25 \
          --frame_interval 3 \
          --height 384 \
          --width 384 \
          --caption_column $CAPTION_COLUMN \
          --video_column $VIDEO_COLUMN \
          --height_buckets 256 \
          --width_buckets 256 \
          --height_buckets 512 \
          --width_buckets 512 \
          --frame_buckets 9 \
          --frame_buckets 17 \
          --dataloader_num_workers 2 \
          --pin_memory \
          --validation_prompt_separator ::: \
          --num_validation_videos 1 \
          --validation_epochs 1 \
          --seed 42 \
          --mixed_precision bf16 \
          --output_dir $output_dir \
          --max_num_frames 49 \
          --train_batch_size 4 \
          --max_train_steps $steps \
          --checkpointing_steps 500 \
          --gradient_accumulation_steps 1 \
          --gradient_checkpointing \
          --learning_rate $learning_rate \
          --lr_scheduler $lr_schedule \
          --lr_warmup_steps 500 \
          --lr_num_cycles 1 \
          --optimizer $optimizer \
          --beta1 0.9 \
          --beta2 0.95 \
          --weight_decay 0.001 \
          --max_grad_norm 1.0 \
          --allow_tf32 \
          --report_to wandb \
          --nccl_timeout 3600 \
          --resume_from_checkpoint latest \
          --i2v \
          --dataset_flag train \
          --trainer cogv \
          --camera_flag pe \
          --is_depth \
          --is_map \
          --new_map \
          --map_type dino_3d \
          "
        
        echo "Running command: $cmd"
        eval $cmd
        echo -ne "-------------------- Finished executing script --------------------\n\n"
      done
    done
  done
done
