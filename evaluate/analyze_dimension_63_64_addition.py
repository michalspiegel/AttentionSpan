import torch
import torch.nn as nn
import transformer_lens
import transformer_lens.utils as utils
from transformer_lens.hook_points import HookPoint
from transformer_lens import HookedTransformer
import einops
from fancy_einsum import einsum
import tqdm.auto as tqdm
import plotly.express as px
import numpy as np
from jaxtyping import Float
from functools import partial
import sys
import itertools
import random
from collections import defaultdict
import pandas as pd
import argparse
import matplotlib.pyplot as plt
import seaborn as sns
import wandb
import os

# Add paths to import generators
sys.path.insert(0, "..")
sys.path.insert(0, "../generators")

from generators.long_addition import LongAdditionGenerator

# --- Model and Data ---

def load_model(model_weights_path):
    """Loads the HookedTransformer model."""
    config = transformer_lens.loading.get_pretrained_model_config("meta-llama/Llama-3.2-1B-Instruct")
    model = transformer_lens.HookedTransformer(config)
    model.load_and_process_state_dict(torch.load(model_weights_path, weights_only=True))
    return model

def get_data_generator(tokenizer, use_few_shot, use_instruction, apply_chat_template, num_of_nums, length, seed=0):
    """Returns a data generator for the long addition task."""
    return LongAdditionGenerator(
        tokenizer=tokenizer,
        seed=seed,
        use_few_shot=use_few_shot,
        use_instruction=use_instruction,
        apply_chat_template=apply_chat_template,
        num_of_nums=num_of_nums,
        length=length
    )

# --- Utility Functions ---

def compute_scores(logits, input, target, tokenizer=None, output=True):
    """Computes cross-entropy loss, accuracy, and optionally decodes high-accuracy predictions."""
    ignore_index = -100
    target = target.long()
    loss = torch.nn.functional.cross_entropy(
        logits.view(-1, logits.size(-1)),
        target.view(-1),
        ignore_index=ignore_index
    )
    predictions = torch.argmax(logits, dim=-1)
    correct = (predictions == target) & (target != ignore_index)
    accuracy = correct.sum().item() / (target != ignore_index).sum().item()
    if output:
        print(f"Loss: {loss.item():.4f}, Accuracy: {accuracy:.2%}")
        # If a tokenizer is provided, decode and print the first sample
        if tokenizer:
            # Get the first sample from the batch
            target_sample = target[0]
            pred_sample = predictions[0]
            
            # Find the tokens that are part of the answer
            answer_mask = target_sample != ignore_index
            # Ensure there's something to decode
            if answer_mask.any():
                answer_tokens_target = target_sample[answer_mask]
                answer_tokens_pred = pred_sample[answer_mask]

                # Find where the answer starts to define the context
                answer_start_index = torch.where(answer_mask)[0][0]
                answer_len = len(answer_tokens_target)  
                # Define context as 2x the answer length before the answer starts
                context_len = 2 * answer_len + 4
                context_start_index = max(0, answer_start_index - context_len)
                print(target_sample.shape, answer_start_index, answer_len, context_start_index)
                # Get the tokens for the problem part of the prompt
                problem_tokens = input[0][context_start_index:answer_start_index]

                # Decode all parts
                decoded_problem = tokenizer.decode(problem_tokens)
                decoded_target_answer = tokenizer.decode(answer_tokens_target)
                decoded_pred_answer = tokenizer.decode(answer_tokens_pred)

                print("--- Sample Decoded ---")
                print(f"{decoded_problem[:answer_len]}")
                print(f"{decoded_problem[answer_len:-15]}")
                print(f"Target:\n{decoded_target_answer}'")
                print(f"Prediction:\n{decoded_pred_answer}'")
                print("----------------------")
    return loss, accuracy

def pad_batch(samples, pad_value_input, pad_value_target, device):
    """Pads a batch of samples to the same length."""
    input_ids_list = [s[1] for s in samples]
    target_ids_list = [s[2] for s in samples]

    # Use pad_sequence for efficient padding
    # batch_first=True makes the output [batch_size, seq_len]
    padded_input_ids = torch.nn.utils.rnn.pad_sequence(
        input_ids_list, batch_first=True, padding_value=pad_value_input
    ).to(device)
    
    padded_target_ids = torch.nn.utils.rnn.pad_sequence(
        target_ids_list, batch_first=True, padding_value=pad_value_target
    ).to(device)

    return padded_input_ids, padded_target_ids

def parse_dim_mask(dim_mask_str: str):
    """Parses a string like '0-10,20-35' into a list of tuples [(0, 10), (20, 35)]."""
    if not dim_mask_str:
        return None
    ranges = []
    for part in dim_mask_str.split(','):
        start, end = part.split('-')
        ranges.append((int(start), int(end)))
    return ranges

# --- RoPE helpers ---
def rotate_every_two(x: torch.Tensor) -> torch.Tensor:
    """
    Rotate pairs: (x0, x1, x2, x3, ...) -> (-x1, x0, -x3, x2, ...)
    x shape: (..., d_head)
    """
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    # stack as pairs ( -x2, x1 ) then flatten pair dimension back
    out = torch.stack((-x2, x1), dim=-1)
    return out.reshape(x.shape)

def apply_rotary_pos_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """
    Apply rotary embedding to x.
    x shape: [batch, seq_len, d_head]
    cos/sin shapes: [seq_len, d_head] or [1, seq_len, d_head]
    """
    # Ensure cos/sin can broadcast to x
    return x * cos.unsqueeze(0) + rotate_every_two(x) * sin.unsqueeze(0)

def build_rope_cos_sin(seq_len: int, d_head: int, device: torch.device, dtype=torch.float32):
    """
    Builds sin/cos tensors for RoPE:
    returns cos, sin with shape [seq_len, d_head]
    """
    if d_head % 2 != 0:
        raise ValueError("d_head must be even for RoPE.")
    inv_freq = 1.0 / (10000 ** (torch.arange(0, d_head, 2, device=device, dtype=dtype) / d_head))
    positions = torch.arange(seq_len, device=device, dtype=dtype)
    # outer product -> [seq_len, d_head/2]
    sinusoid_inp = torch.einsum("p , i -> p i", positions, inv_freq)
    sin_embed = torch.sin(sinusoid_inp)
    cos_embed = torch.cos(sinusoid_inp)
    # Duplicate every dim to match d_head (pairwise)
    sin = torch.repeat_interleave(sin_embed, repeats=2, dim=-1)  # [seq_len, d_head]
    cos = torch.repeat_interleave(cos_embed, repeats=2, dim=-1)
    return cos, sin

# --- Intervention Network ---

class AuxiliaryAttentionIntervention(nn.Module):
    """
    A trainable auxiliary attention mechanism that computes its own QK scores
    to be used as a bias for the original attention matrix, with RoPE integrated.
    It is initialized with the weights of an original head from the model.
    """
    def __init__(self, W_Q: torch.Tensor, W_K: torch.Tensor, b_Q: torch.Tensor, b_K: torch.Tensor, d_head: int, dims_to_train_mask_Q=None, dims_to_train_mask_K=None):
        super().__init__()
        if d_head % 2 != 0:
            raise ValueError("d_head must be even for RoPE to work properly.")
        self.d_head = d_head

        # Initialize with weights and biases from the original head
        self.W_Q_aux = nn.Parameter(W_Q.clone())
        self.W_K_aux = nn.Parameter(W_K.clone())
        self.b_Q_aux = nn.Parameter(b_Q.clone())
        self.b_K_aux = nn.Parameter(b_K.clone())

        self.dims_to_train_mask_Q = dims_to_train_mask_Q
        if dims_to_train_mask_Q is not None:
            d_model = W_Q.shape[0]
            mask_Q = torch.zeros((d_model, d_head))
            for start, end in dims_to_train_mask_Q:
                mask_Q[:, start:end] = 1.0
            self.register_buffer('grad_mask_W_Q', mask_Q)

        self.dims_to_train_mask_K = dims_to_train_mask_K
        if dims_to_train_mask_K is not None:
            d_model = W_K.shape[0]
            mask_K = torch.zeros((d_model, d_head))
            for start, end in dims_to_train_mask_K:
                mask_K[:, start:end] = 1.0
            self.register_buffer('grad_mask_W_K', mask_K)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: residual stream, shape [batch, seq_len, d_model]
        returns: attn_scores_bias shape [batch, seq_len, seq_len]
        """
        batch, seq_len, d_model = x.shape
        device = x.device
        dtype = x.dtype

        # Project to aux Q/K and add biases: [batch, seq_len, d_head]
        q_aux = einsum("b p d, d h -> b p h", x, self.W_Q_aux) + self.b_Q_aux
        k_aux = einsum("b p d, d h -> b p h", x, self.W_K_aux) + self.b_K_aux

        # Build RoPE cos/sin on the same device & dtype
        cos, sin = build_rope_cos_sin(seq_len=seq_len, d_head=self.d_head, device=device, dtype=dtype)

        # Apply RoPE to q_aux and k_aux
        q_aux = apply_rotary_pos_emb(q_aux, cos, sin)  # [b, seq_len, d_head]
        k_aux = apply_rotary_pos_emb(k_aux, cos, sin)  # [b, seq_len, d_head]

        # Compute attention scores bias: [batch, seq_len, seq_len]
        # einsum over head dimension
        attn_scores_bias = einsum("b i h, b j h -> b i j", q_aux, k_aux)

        # scale by sqrt(d_head) (standard transformer scaling)
        attn_scores_bias = attn_scores_bias / (self.d_head ** 0.5)

        return attn_scores_bias

class MultiHeadAuxiliaryIntervention(nn.Module):
    """
    Container for multiple AuxiliaryAttentionIntervention networks.
    Uses a two-stage hook process:
    1. Cache the 'resid_pre' activation for a layer.
    2. Use the cached activation in the 'attn_scores' hook to compute and add the bias.
    """
    def __init__(self, model: HookedTransformer, heads_to_intervene, dims_to_train_mask_Q=None, dims_to_train_mask_K=None):
        """
        Initializes multi-head intervention.
        Args:
            model: The HookedTransformer model.
            heads_to_intervene: A list of (layer_idx, head_idx) tuples to intervene on.
            dims_to_train_mask_Q: A list of tuples specifying ranges of head dimensions to train for W_Q.
            dims_to_train_mask_K: A list of tuples specifying ranges of head dimensions to train for W_K.
        """
        super().__init__()
        self.model = model
        self.heads_to_intervene = heads_to_intervene
        
        interventions = []
        self.original_weights = [] # Store original weights for analysis
        for layer_idx, head_idx in heads_to_intervene:
            attn_head = model.blocks[layer_idx].attn
            
            W_Q = attn_head.W_Q[head_idx]
            W_K = attn_head.W_K[head_idx]
            b_Q = attn_head.b_Q[head_idx]
            b_K = attn_head.b_K[head_idx]
            d_head = W_Q.shape[1]

            # Store original weights before they are passed to the intervention module
            self.original_weights.append({
                'W_Q': W_Q.clone().detach(),
                'W_K': W_K.clone().detach(),
            })
            
            interventions.append(
                AuxiliaryAttentionIntervention(W_Q, W_K, b_Q, b_K, d_head, dims_to_train_mask_Q, dims_to_train_mask_K)
            )
        
        self.interventions = nn.ModuleList(interventions)

    def _cache_resid_pre_hook(
        self,
        resid_pre: Float[torch.Tensor, "batch seq_len d_model"],
        hook: HookPoint,
        layer_idx: int
    ):
        """Hook to cache the residual stream for a specific layer."""
        hook.ctx[f"resid_pre_{layer_idx}"] = resid_pre

    def _intervention_hook(
        self,
        attn_scores: Float[torch.Tensor, "batch head_idx query_pos key_pos"],
        hook: HookPoint,
        intervention_idx: int
    ):
        """Hook to add the auxiliary bias, using the cached residual stream."""
        layer_idx, head_idx = self.heads_to_intervene[intervention_idx]
        
        # Retrieve the cached residual stream from hook.ctx
        resid_pre = self.model.hook_dict[utils.get_act_name("resid_pre", layer_idx)].ctx[f"resid_pre_{layer_idx}"]
        if resid_pre is None:
            raise ValueError(f"resid_pre for layer {layer_idx} not found in hook context.")

        intervention_module = self.interventions[intervention_idx]
        attn_bias = intervention_module(resid_pre)  # [batch, seq_len, seq_len]
        
        # Add the bias to the correct head's attention scores
        attn_scores[:, head_idx, :, :] = attn_scores[:, head_idx, :, :] + attn_bias
        
        return attn_scores

    def get_fwd_hooks(self):
        """Returns hooks to cache resid_pre and apply the intervention."""
        fwd_hooks = []
        
        # Use a set to only add one cache hook per layer
        layers_to_cache = set(l for l, h in self.heads_to_intervene)
        for layer_idx in layers_to_cache:
            # Hook to cache resid_pre
            fwd_hooks.append(
                (
                    utils.get_act_name("resid_pre", layer_idx),
                    partial(self._cache_resid_pre_hook, layer_idx=layer_idx)
                )
            )

        # Add hooks for each head intervention
        for i, (layer_idx, head_idx) in enumerate(self.heads_to_intervene):
            # Hook to apply the intervention using the cached resid_pre
            fwd_hooks.append(
                (
                    utils.get_act_name("attn_scores", layer_idx),
                    partial(self._intervention_hook, intervention_idx=i)
                )
            )
            
        return fwd_hooks

# --- Analysis Functions ---

def analyze_single_dimension_impact(intervention_model, sample_input, model, save_dir="dimension_analysis"):
    """
    Analyzes the impact of changes in dimension 63-64 on attention scores.
    
    Args:
        intervention_model: The trained intervention model
        sample_input: A sample input to analyze (tensor)
        model: The base model
        save_dir: Directory to save analysis results
    """
    print("\n--- Analyzing Impact of Dimension 63-64 on Attention Scores ---")
    
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    # Ensure model is in eval mode and on CPU for analysis
    if isinstance(intervention_model, nn.DataParallel):
        intervention_model = intervention_model.module
    intervention_model.cpu()
    model.cpu()
    
    # We need to get the resid_pre hook to compute attention with the specific dimension
    layer_to_resid_pre = {}
    def _cache_resid_pre_hook(resid_pre, hook, layer_idx):
        layer_to_resid_pre[layer_idx] = resid_pre

    hooks = []
    layers_to_cache = set(l for l, h in intervention_model.heads_to_intervene)
    for layer_idx in layers_to_cache:
        hooks.append((utils.get_act_name("resid_pre", layer_idx), partial(_cache_resid_pre_hook, layer_idx=layer_idx)))

    # Run a forward pass to cache the residual streams
    with torch.no_grad():
        if sample_input.dim() == 1:
            sample_input = sample_input.unsqueeze(0)
        model.run_with_hooks(sample_input, fwd_hooks=hooks)
    
    # Analyze each head
    for i, (layer_idx, head_idx) in enumerate(intervention_model.heads_to_intervene):
        head_name = f"L{layer_idx}H{head_idx}"
        intervention_module = intervention_model.interventions[i]
        original_weights = intervention_model.original_weights[i]
        
        # Get the weights for dimension 63-64
        trained_W_Q = intervention_module.W_Q_aux.detach()
        trained_W_K = intervention_module.W_K_aux.detach()
        original_W_Q = original_weights['W_Q'].cpu()
        original_W_K = original_weights['W_K'].cpu()
        
        # Calculate the change specifically in dimensions 63-64
        dim_start, dim_end = 63, 64
        W_Q_dim_change = trained_W_Q[:, dim_start:dim_end] - original_W_Q[:, dim_start:dim_end]
        W_K_dim_change = trained_W_K[:, dim_start:dim_end] - original_W_K[:, dim_start:dim_end]
        
        # Calculate the magnitude of change in this dimension
        change_magnitude_Q = torch.norm(W_Q_dim_change).item()
        change_magnitude_K = torch.norm(W_K_dim_change).item()
        total_change_magnitude = change_magnitude_Q + change_magnitude_K
        
        # If the change is significant, analyze its impact
        if total_change_magnitude > 0.1:  # Threshold for significance
            print(f"\n{head_name}: Significant changes in dimension 63-64")
            print(f"  Q Weight Change: {change_magnitude_Q:.4f}")
            print(f"  K Weight Change: {change_magnitude_K:.4f}")
            
            # Get residual pre for this layer
            resid_pre = layer_to_resid_pre.get(layer_idx)
            if resid_pre is None:
                continue
                
            # 1. Compute attention with original weights for dimension 63-64
            original_module = AuxiliaryAttentionIntervention(
                original_W_Q, original_W_K, 
                intervention_module.b_Q_aux.detach(), 
                intervention_module.b_K_aux.detach(),
                trained_W_Q.shape[1]
            )
            
            # 2. Compute attention with just dimension 63-64 modified
            modified_W_Q = original_W_Q.clone()
            modified_W_K = original_W_K.clone()
            modified_W_Q[:, dim_start:dim_end] = trained_W_Q[:, dim_start:dim_end]
            modified_W_K[:, dim_start:dim_end] = trained_W_K[:, dim_start:dim_end]
            
            modified_module = AuxiliaryAttentionIntervention(
                modified_W_Q, modified_W_K,
                intervention_module.b_Q_aux.detach(),
                intervention_module.b_K_aux.detach(),
                trained_W_Q.shape[1]
            )
            
            # 3. Compute attention with all dimensions modified (trained weights)
            
            # Compute attention patterns
            with torch.no_grad():
                original_attention = original_module(resid_pre[0].unsqueeze(0)).squeeze(0)
                modified_dim_attention = modified_module(resid_pre[0].unsqueeze(0)).squeeze(0)
                full_modified_attention = intervention_module(resid_pre[0].unsqueeze(0)).squeeze(0)
            
            # Compute the contribution of dimension 63-64 to the change
            attention_change_full = full_modified_attention - original_attention
            attention_change_dim = modified_dim_attention - original_attention
            
            # Calculate what percentage of the total change is due to dimension 63-64
            contribution = (torch.norm(attention_change_dim) / torch.norm(attention_change_full)) * 100
            print(f"  Dimension 63-64 contributes {contribution:.2f}% of total attention pattern change")
            
            # Visualize the attention patterns
            fig, axes = plt.subplots(2, 2, figsize=(20, 16), dpi=100)
            
            # Original attention
            sns.heatmap(original_attention.numpy(), ax=axes[0, 0], cmap="viridis")
            axes[0, 0].set_title(f"{head_name}: Original Attention Pattern")
            axes[0, 0].set_xlabel("Key Position")
            axes[0, 0].set_ylabel("Query Position")
            
            # Attention with dimension 63-64 modified
            sns.heatmap(modified_dim_attention.numpy(), ax=axes[0, 1], cmap="viridis")
            axes[0, 1].set_title(f"{head_name}: Attention with Only Dimension 63-64 Modified")
            axes[0, 1].set_xlabel("Key Position")
            axes[0, 1].set_ylabel("Query Position")
            
            # Difference due to dimension 63-64 change
            im = sns.heatmap(attention_change_dim.numpy(), ax=axes[1, 0], cmap="coolwarm", center=0)
            axes[1, 0].set_title(f"{head_name}: Change Due to Dimension 63-64 ({contribution:.2f}% of total change)")
            axes[1, 0].set_xlabel("Key Position")
            axes[1, 0].set_ylabel("Query Position")
            
            # Full modified attention
            sns.heatmap(full_modified_attention.numpy(), ax=axes[1, 1], cmap="viridis")
            axes[1, 1].set_title(f"{head_name}: Attention with All Dimensions Modified")
            axes[1, 1].set_xlabel("Key Position")
            axes[1, 1].set_ylabel("Query Position")
            
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, f"{head_name}_dim63-64_analysis.png"))
            plt.close()
            
            # Analyze the dot product components
            # Extract just dimension 63-64 from the query and key vectors
            with torch.no_grad():
                # Project to get query and key vectors
                q_original = einsum("b p d, d h -> b p h", resid_pre, original_W_Q) + intervention_module.b_Q_aux
                k_original = einsum("b p d, d h -> b p h", resid_pre, original_W_K) + intervention_module.b_K_aux
                
                q_modified = einsum("b p d, d h -> b p h", resid_pre, modified_W_Q) + intervention_module.b_Q_aux
                k_modified = einsum("b p d, d h -> b p h", resid_pre, modified_W_K) + intervention_module.b_K_aux
                
                # Get just dimension 63-64
                q_original_dim = q_original[:, :, dim_start:dim_end]
                k_original_dim = k_original[:, :, dim_start:dim_end]
                q_modified_dim = q_modified[:, :, dim_start:dim_end]
                k_modified_dim = k_modified[:, :, dim_start:dim_end]
                
                # Compute dot products for just dimension 63-64
                seq_len = q_original_dim.shape[1]
                dot_product_original_dim = torch.zeros((seq_len, seq_len))
                dot_product_modified_dim = torch.zeros((seq_len, seq_len))
                
                for i in range(seq_len):
                    for j in range(seq_len):
                        dot_product_original_dim[i, j] = torch.dot(
                            q_original_dim[0, i, :].flatten(), 
                            k_original_dim[0, j, :].flatten()
                        )
                        dot_product_modified_dim[i, j] = torch.dot(
                            q_modified_dim[0, i, :].flatten(), 
                            k_modified_dim[0, j, :].flatten()
                        )
                
                # Scale by sqrt(d_head) as in the attention mechanism
                d_head = 2  # Just the dimensions 63-64
                dot_product_original_dim = dot_product_original_dim / (d_head ** 0.5)
                dot_product_modified_dim = dot_product_modified_dim / (d_head ** 0.5)
                
                # Compute the difference in dot products
                dot_product_change = dot_product_modified_dim - dot_product_original_dim
            
            # Visualize the dot product changes
            fig, axes = plt.subplots(1, 3, figsize=(24, 8), dpi=100)
            
            sns.heatmap(dot_product_original_dim.numpy(), ax=axes[0], cmap="viridis")
            axes[0].set_title(f"{head_name}: Original Dot Product (Dim 63-64 Only)")
            axes[0].set_xlabel("Key Position")
            axes[0].set_ylabel("Query Position")
            
            sns.heatmap(dot_product_modified_dim.numpy(), ax=axes[1], cmap="viridis")
            axes[1].set_title(f"{head_name}: Modified Dot Product (Dim 63-64 Only)")
            axes[1].set_xlabel("Key Position")
            axes[1].set_ylabel("Query Position")
            
            im = sns.heatmap(dot_product_change.numpy(), ax=axes[2], cmap="coolwarm", center=0)
            axes[2].set_title(f"{head_name}: Change in Dot Product (Dim 63-64 Only)")
            axes[2].set_xlabel("Key Position")
            axes[2].set_ylabel("Query Position")
            
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, f"{head_name}_dim63-64_dot_product.png"))
            plt.close()

def main():
    parser = argparse.ArgumentParser(description="Train and analyze dimension 63-64 in attention mechanism for addition task.")
    parser.add_argument("--model_weights", type=str, default="checkpoints/llama_instruct_addition_finetuned_hooked.weights", help="Path to the finetuned model weights.")
    parser.add_argument("--ood_length", type=int, default=350, help="Fixed sequence length for OOD training.")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size for intervention training.")
    parser.add_argument("--training_steps", type=int, default=20, help="Total number of training steps.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate for the optimizer.")
    parser.add_argument("--wandb_project", type=str, default=None, help="Wandb project name.")
    parser.add_argument("--wandb_entity", type=str, default=None, help="Wandb entity name.")
    parser.add_argument("--wandb_name", type=str, default=None, help="Wandb run name.")
    
    args = parser.parse_args()
    
    # --- wandb setup ---
    if args.wandb_project:
        wandb.login()
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.wandb_name or "dimension_63-64_analysis",
            config=args
        )

    # Setup device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Load model
    model = load_model(args.model_weights)
    model.to(device)
    
    # Initialize all heads for intervention
    important_heads = [(l, h) for l in range(model.cfg.n_layers) for h in range(model.cfg.n_heads)]
    print(f"Intervening on all {len(important_heads)} heads.")
    
    # Create data generator
    ood_data_generator = get_data_generator(
        model.tokenizer, True, True, True, (2, 2), (250, args.ood_length), seed=42
    )
    
    # Get sample data
    ood_samples = list(itertools.islice(ood_data_generator.generate_samples(), args.batch_size))
    ood_input_ids = torch.stack([s[1] for s in ood_samples]).to(device)
    ood_target_ids = torch.stack([s[2] for s in ood_samples]).to(device)
    
    # Set up dimension mask for training only dimensions 63-64
    dims_to_train_mask_Q = [(63, 64)]
    dims_to_train_mask_K = [(63, 64)]
    
    # Initialize intervention model
    intervention_model = MultiHeadAuxiliaryIntervention(
        model=model,
        heads_to_intervene=important_heads,
        dims_to_train_mask_Q=dims_to_train_mask_Q,
        dims_to_train_mask_K=dims_to_train_mask_K
    )
    intervention_model.to(device)
    
    # Freeze the base model parameters
    for param in model.parameters():
        param.requires_grad = False
    
    # Setup optimizer
    optimizer = torch.optim.Adam(intervention_model.parameters(), lr=args.lr)
    
    # Performance before intervention
    print("\nPerformance on OOD data BEFORE intervention:")
    with torch.no_grad():
        original_logits = model(ood_input_ids)
        _, acc_before = compute_scores(original_logits, ood_input_ids, ood_target_ids, tokenizer=model.tokenizer)
        if wandb.run:
            wandb.log({"ood_accuracy_before": acc_before})
    
    # Get forward hooks
    fwd_hooks = intervention_model.get_fwd_hooks()
    
    # Training loop
    print("\n--- Starting Intervention Training ---")
    training_data_generator = ood_data_generator.generate_samples()
    
    for i in tqdm.tqdm(range(args.training_steps), desc="Training Steps"):
        optimizer.zero_grad()
        try:
            batch_samples = [next(training_data_generator) for _ in range(args.batch_size)]
        except StopIteration:
            print("Data generator exhausted.")
            break
        
        input_batch, target_batch = pad_batch(batch_samples, pad_value_input=0, pad_value_target=-100, device=device)
        intervened_logits = model.run_with_hooks(input_batch, fwd_hooks=fwd_hooks)
        
        if i % 5 == 0:
            loss, acc = compute_scores(intervened_logits, input_batch, target_batch, tokenizer=model.tokenizer)
            print(f"Step {i+1}/{args.training_steps}: Loss = {loss.item():.4f}, Accuracy = {acc:.2%}", flush=True)
            if wandb.run:
                wandb.log({"train/loss": loss.item(), "train/acc": acc, "step": i})
        else:
            loss, acc = compute_scores(intervened_logits, input_batch, target_batch, tokenizer=model.tokenizer, output=False)
        
        if acc > 0.99:
            print(f"Early stopping at step {i+1} with accuracy {acc:.2%}")
            break
        
        loss.backward()
        
        # Apply gradient masking to ensure only dimensions 63-64 are trained
        for intervention in intervention_model.interventions:
            if intervention.W_Q_aux.grad is not None:
                intervention.W_Q_aux.grad *= intervention.grad_mask_W_Q
            if intervention.W_K_aux.grad is not None:
                intervention.W_K_aux.grad *= intervention.grad_mask_W_K
        
        optimizer.step()
    
    # Performance after intervention
    print("\nPerformance on OOD data AFTER intervention:")
    with torch.no_grad():
        intervened_logits = model.run_with_hooks(ood_input_ids, fwd_hooks=fwd_hooks)
        _, acc_after = compute_scores(intervened_logits, ood_input_ids, ood_target_ids, tokenizer=model.tokenizer)
        if wandb.run:
            wandb.log({"ood_accuracy_after": acc_after})
    
    # Analyze the impact of dimension 63-64
    analyze_single_dimension_impact(
        intervention_model=intervention_model,
        sample_input=ood_input_ids[0],
        model=model,
        save_dir="dimension_63-64_analysis"
    )
    
    if wandb.run:
        wandb.finish()

if __name__ == "__main__":
    main()