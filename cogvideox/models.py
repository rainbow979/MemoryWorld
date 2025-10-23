from typing import Any, Dict, Optional, Tuple, Union
import os
import json
import torch
from torch import nn
import torch.nn.functional as F


try:
    import xformers
    import xformers.ops
except ImportError:
    xformers = None
    
from diffusers.models.attention import Attention, AdaLayerNorm, FeedForward
from diffusers import CogVideoXTransformer3DModel
from diffusers.utils.constants import USE_PEFT_BACKEND
from diffusers.utils.peft_utils import scale_lora_layers, unscale_lora_layers
from einops import rearrange, repeat

def zero_module(module):
    for p in module.parameters():
        nn.init.zeros_(p)
    return module


class MapLayerNormZero(nn.Module):
    def __init__(
        self,
        conditioning_dim: int,
        embedding_dim: int,
        elementwise_affine: bool = True,
        eps: float = 1e-5,
        bias: bool = True,
    ) -> None:
        super().__init__()

        self.silu = nn.SiLU()
        self.linear = nn.Linear(conditioning_dim, 6 * embedding_dim, bias=bias)
        self.norm = nn.LayerNorm(embedding_dim, eps=eps, elementwise_affine=elementwise_affine)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(
        self, hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor, temb: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        shift, scale, gate, enc_shift, enc_scale, enc_gate = self.linear(self.silu(temb)).chunk(6, dim=1)
        hidden_states = self.norm(hidden_states) * (1 + scale)[:, None, :] + shift[:, None, :]
        encoder_hidden_states = self.norm(encoder_hidden_states) * (1 + enc_scale)[:, None, :] + enc_shift[:, None, :]
        return hidden_states, encoder_hidden_states, gate[:, None, :], enc_gate[:, None, :]

class MapBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        time_embed_dim: int,
        dropout: float = 0.0,
        activation_fn: str = "gelu-approximate",
        attention_bias: bool = False,
        qk_norm: bool = True,
        norm_elementwise_affine: bool = True,
        norm_eps: float = 1e-5,
        final_dropout: bool = True,
        ff_inner_dim: Optional[int] = None,
        ff_bias: bool = True,
        attention_out_bias: bool = True,
    ):
        super().__init__()
        inner_dim = dim
        self.map_camera_mlp = nn.Linear(
            inner_dim+128, inner_dim
        )
        self.map_norm = MapLayerNormZero(time_embed_dim, inner_dim, norm_elementwise_affine, norm_eps, bias=True)
        self.map_cross = Attention(
            query_dim=inner_dim,
            cross_attention_dim=inner_dim,
            dim_head=attention_head_dim,
            heads=num_attention_heads,
            qk_norm="layer_norm",
            eps=1e-6,
            bias=True,
            out_bias=True,
            out_dim=inner_dim,
        )
        self.output_norm = AdaLayerNorm(
            embedding_dim=time_embed_dim,
            output_dim=2 * inner_dim,
            norm_elementwise_affine=norm_elementwise_affine,
            norm_eps=norm_eps,
            chunk_dim=1,
        )
        self.ff = FeedForward(
            dim,
            dropout=dropout,
            activation_fn=activation_fn,
            final_dropout=final_dropout,
            inner_dim=ff_inner_dim,
            bias=ff_bias,
        )
    
    def forward(self, map_feature, hidden_states, camera_feature, temb):
        hidden_states_with_camera = torch.cat([hidden_states, camera_feature], dim=-1)
        hidden_states_with_camera = self.map_camera_mlp(hidden_states_with_camera)
        norm_hidden_states, norm_encoder_hidden_states, gate_msa, ff_gate_msa = self.map_norm(
           hidden_states_with_camera, map_feature, temb
        )
        hidden_states = gate_msa * self.map_cross(norm_hidden_states, norm_encoder_hidden_states) + hidden_states
        norm_hidden_states = self.output_norm(hidden_states, temb=temb)
        hidden_states = ff_gate_msa * self.ff(norm_hidden_states) + hidden_states
        return hidden_states
        

class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=True)
        self.bn1 = nn.GroupNorm(num_groups=32, num_channels=out_channels, eps=1e-6, affine=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True)
        self.bn2 = nn.GroupNorm(num_groups=32, num_channels=out_channels, eps=1e-6, affine=True)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            # Adjust input dimensions to match output dimensions
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=True),
                nn.GroupNorm(num_groups=32, num_channels=out_channels, eps=1e-6, affine=True)
            )

    def forward(self, x):
        out = F.silu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.silu(out)
        return out


class Identity(nn.Module):
    def forward(self, map_feature, hidden_states, camera_feature, temb):
        return hidden_states

def create_custom_forward(module):
    def custom_forward(*inputs):
        return module(*inputs)
    return custom_forward


def func_scale_shift(x, scale_shift):

    shift, scale = scale_shift.chunk(2, dim=-1)
    return x * (1 + scale) + shift

class CogVideoModify(CogVideoXTransformer3DModel):
    def modify(self, map_dim=1024+2+64, add_in_channels=24, add_out_channels=0, i2v=False, camera_dim=0):
        inner_dim = self.config.num_attention_heads * self.config.attention_head_dim
        self.camera_dim = camera_dim
        if camera_dim > 0:
            patch_size = self.config.patch_size
            self.camera_net = nn.Sequential(
                nn.Conv2d(camera_dim, 512, kernel_size=(patch_size, patch_size), stride=patch_size, bias=True),
                ResBlock(512, 1024),
                ResBlock(1024, inner_dim),
            )
            self.num_camera_layers = self.config.num_layers // 3
            camera_params = self.num_camera_layers * 2 * inner_dim
            self.scale_mlp = nn.Linear(inner_dim, camera_params)
            nn.init.zeros_(self.scale_mlp.weight)
            nn.init.zeros_(self.scale_mlp.bias)
        else:
            self.num_camera_layers = 0
        
        if map_dim > 0:
            inner_dim = self.config.num_attention_heads * self.config.attention_head_dim
            self.map_mlp = nn.Linear(map_dim, inner_dim)
            patch_size = self.config.patch_size
            self.camera_mlp = nn.Conv2d(
                24, 128, kernel_size=(patch_size, patch_size), stride=patch_size, bias=True
            )
            self.num_map_layers = self.config.num_layers
            self.map_blocks = nn.ModuleList([MapBlock(inner_dim, self.config.num_attention_heads, self.config.attention_head_dim, self.config.time_embed_dim) if t > self.num_camera_layers else Identity() for t in range(self.num_map_layers)])
        else:
            self.num_map_layers = 0
        
        
        device = self.device
        dtype = self.dtype
        if add_in_channels > 0:
            old_proj = self.patch_embed.proj
            old_in_channels = old_proj.in_channels
            old_out_channels = old_proj.out_channels

            if type(old_proj) == nn.Conv2d:
                new_proj = nn.Conv2d(old_in_channels+add_in_channels, old_out_channels, kernel_size=old_proj.kernel_size, stride=old_proj.stride, padding=old_proj.padding, bias=old_proj.bias is not None).to(device, dtype)
            elif type(old_proj) == nn.Linear:
                new_proj = nn.Linear(old_in_channels+add_in_channels, old_out_channels).to(device, dtype)
            nn.init.zeros_(new_proj.weight)
            with torch.no_grad():
                new_proj.weight[:, :old_proj.weight.shape[1]].copy_(old_proj.weight)
                if old_proj.bias is not None:
                    new_proj.bias.copy_(old_proj.bias)
            self.patch_embed.proj = new_proj

        if add_out_channels > 0:
            old_proj = self.proj_out
            patch_size = self.config.patch_size
            out_channels = self.config.out_channels
            new_proj = nn.Linear(old_proj.in_features, old_proj.out_features+add_out_channels*patch_size*patch_size).to(device, dtype)
            with torch.no_grad():
                new_proj.weight[:old_proj.weight.shape[0]].copy_(old_proj.weight)
                if old_proj.bias is not None:
                    new_proj.bias[:old_proj.bias.shape[0]].copy_(old_proj.bias)
            self.proj_out = new_proj
        
    @classmethod
    def from_pretrained_modify(self, pretrained_model_path, subfolder=None, transformer_additional_kwargs={},
        low_cpu_mem_usage=False, torch_dtype=torch.bfloat16, **kwargs):
        if subfolder is not None:
            pretrained_model_path = os.path.join(pretrained_model_path, subfolder)
        print(f"loaded 3D transformer's pretrained weights from {pretrained_model_path} ...")

        config_file = os.path.join(pretrained_model_path, 'config.json')
        if not os.path.isfile(config_file):
            raise RuntimeError(f"{config_file} does not exist")
        with open(config_file, "r") as f:
            config = json.load(f)
        
        from diffusers.utils import WEIGHTS_NAME
        model_file = os.path.join(pretrained_model_path, WEIGHTS_NAME)
        model_file_safetensors = model_file.replace(".bin", ".safetensors")
        model = self.from_config(config, **transformer_additional_kwargs)
        model.modify(**kwargs)
        if os.path.exists(model_file):
            state_dict = torch.load(model_file, map_location="cpu")
        elif os.path.exists(model_file_safetensors):
            from safetensors.torch import load_file, safe_open
            state_dict = load_file(model_file_safetensors)
        else:
            from safetensors.torch import load_file, safe_open
            import glob
            model_files_safetensors = glob.glob(os.path.join(pretrained_model_path, "*.safetensors"))
            state_dict = {}
            for _model_file_safetensors in model_files_safetensors:
                _state_dict = load_file(_model_file_safetensors)
                for key in _state_dict:
                    state_dict[key] = _state_dict[key]
                    
                    
        m, u = model.load_state_dict(state_dict, strict=False)
        print(f"### missing keys: {len(m)}; \n### unexpected keys: {len(u)};")
        print(m, u)
        model = model.to(torch_dtype)
        return model
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: Union[int, float, torch.LongTensor],
        timestep_cond: Optional[torch.Tensor] = None,
        image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        return_dict: bool = True,
        local_camera_feature: Optional[torch.Tensor] = None,
        camera_feature: Optional[torch.Tensor] = None,
        map_feature: Optional[torch.Tensor] = None,
    ):
        if attention_kwargs is not None:
            attention_kwargs = attention_kwargs.copy()
            lora_scale = attention_kwargs.pop("scale", 1.0)
        else:
            lora_scale = 1.0

        if USE_PEFT_BACKEND:
            # weight the lora layers by setting `lora_scale` for each PEFT layer
            scale_lora_layers(self, lora_scale)
        else:
            if attention_kwargs is not None and attention_kwargs.get("scale", None) is not None:
                logger.warning(
                    "Passing `scale` via `attention_kwargs` when not using the PEFT backend is ineffective."
                )
        batch_size, num_frames, channels, height, width = hidden_states.shape

        # 1. Time embedding
        timesteps = timestep
        t_emb = self.time_proj(timesteps)

        # timesteps does not contain any weights and will always return f32 tensors
        # but time_embedding might actually be running in fp16. so we need to cast here.
        # there might be better ways to encapsulate this.
        t_emb = t_emb.to(dtype=hidden_states.dtype)
        emb = self.time_embedding(t_emb, timestep_cond)


        # 2. Patch embedding
        hidden_states = self.patch_embed(encoder_hidden_states, hidden_states)
        hidden_states = self.embedding_dropout(hidden_states)

        text_seq_length = encoder_hidden_states.shape[1]
        encoder_hidden_states = hidden_states[:, :text_seq_length]
        hidden_states = hidden_states[:, text_seq_length:]

        # ----------------- Camera --------------
        if local_camera_feature is not None and self.camera_dim > 0:
            # local_camera_feature: B, F, C, H, W
            B, F, C, H, W = local_camera_feature.shape
            local_camera_feature = local_camera_feature.reshape(-1, C, H, W)
            local_camera_feature = self.camera_net(local_camera_feature)
            local_camera_feature = local_camera_feature.reshape(B, F, *local_camera_feature.shape[1:])
            local_camera_feature = local_camera_feature.flatten(3).transpose(2, 3)  # B, F, H*W, C
            local_camera_feature = local_camera_feature.flatten(1, 2)   # B, F, C
            if self.training and self.gradient_checkpointing:
                total_scale_shift = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(self.scale_mlp),
                    local_camera_feature,
                )
            else:
                total_scale_shift = self.scale_mlp(local_camera_feature)  # B, F, C*2
            total_scale_shift = list(total_scale_shift.chunk(self.num_camera_layers, dim=-1))
        else:
            total_scale_shift = None
        # ---------------------------------------

        # ----------------- Map -----------------
        if map_feature is not None:
            map_feature = self.map_mlp(map_feature)
            B, F, C, H, W = camera_feature.shape
            camera_feature = camera_feature.reshape(-1, C, H, W)
            camera_feature = self.camera_mlp(camera_feature)
            camera_feature = camera_feature.view(B, F, *camera_feature.shape[1:])
            camera_feature = camera_feature.flatten(3).transpose(2, 3)
            camera_feature = camera_feature.flatten(1, 2)
        # ----------------- Map -----------------

        # 3. Transformer blocks
        for i, block in enumerate(self.transformer_blocks):
            if self.training and self.gradient_checkpointing:
                ckpt_kwargs: Dict[str, Any] = {"use_reentrant": False}
                hidden_states, encoder_hidden_states = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(block),
                    hidden_states,
                    encoder_hidden_states,
                    emb,
                    image_rotary_emb,
                    **ckpt_kwargs,
                )
                if local_camera_feature is not None and total_scale_shift is not None and i < self.num_camera_layers:
                    hidden_states = func_scale_shift(hidden_states, total_scale_shift[i])
                if map_feature is not None and i < self.num_map_layers:
                    hidden_states = torch.utils.checkpoint.checkpoint(
                        create_custom_forward(self.map_blocks[i]),
                        map_feature,
                        hidden_states,
                        camera_feature,
                        emb,
                        **ckpt_kwargs,
                    )
            else:
                hidden_states, encoder_hidden_states = block(
                    hidden_states=hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    temb=emb,
                    image_rotary_emb=image_rotary_emb,
                )
                if local_camera_feature is not None and total_scale_shift is not None and i < self.num_camera_layers:
                    hidden_states = func_scale_shift(hidden_states, total_scale_shift[i])
                if map_feature is not None and i < self.num_map_layers:
                    hidden_states = self.map_blocks[i](map_feature, hidden_states, camera_feature, emb)

        if not self.config.use_rotary_positional_embeddings:
            # CogVideoX-2B
            hidden_states = self.norm_final(hidden_states)
        else:
            # CogVideoX-5B
            hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)
            hidden_states = self.norm_final(hidden_states)
            hidden_states = hidden_states[:, text_seq_length:]

        # 4. Final block
        hidden_states = self.norm_out(hidden_states, temb=emb)
        hidden_states = self.proj_out(hidden_states)

        # 5. Unpatchify
        # Note: we use `-1` instead of `channels`:
        #   - It is okay to `channels` use for CogVideoX-2b and CogVideoX-5b (number of input channels is equal to output channels)
        #   - However, for CogVideoX-5b-I2V also takes concatenated input image latents (number of input channels is twice the output channels)
        p = self.config.patch_size
        output = hidden_states.reshape(batch_size, num_frames, height // p, width // p, -1, p, p)
        output = output.permute(0, 1, 4, 2, 5, 3, 6).flatten(5, 6).flatten(3, 4)



        if USE_PEFT_BACKEND:
            # remove `lora_scale` from each PEFT layer
            unscale_lora_layers(self, lora_scale)

        if not return_dict:
            return (output,)
        return Transformer2DModelOutput(sample=output)