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
import torch.nn.functional as F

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

# --- Core Logic ---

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

# --- Intervention Network ---

import torch
import torch.nn as nn
from functools import partial
from typing import List, Tuple
# If you use einsum alias somewhere, keep consistent:
einsum = torch.einsum

# ---- RoPE helpers ----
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

def parse_dim_mask(dim_mask_str: str) -> List[Tuple[int, int]]:
    """Parses a string like '0-10,20-35' into a list of tuples [(0, 10), (20, 35)]."""
    if not dim_mask_str:
        return None
    ranges = []
    for part in dim_mask_str.split(','):
        start, end = part.split('-')
        ranges.append((int(start), int(end)))
    return ranges

# ---- AuxiliaryAttentionIntervention with RoPE ----
class AuxiliaryAttentionIntervention(nn.Module):
    """
    A trainable auxiliary attention mechanism that computes its own QK scores
    to be used as a bias for the original attention matrix, with RoPE integrated.
    It is initialized with the weights of an original head from the model.
    """
    def __init__(self, W_Q: torch.Tensor, W_K: torch.Tensor, b_Q: torch.Tensor, b_K: torch.Tensor, d_head: int, dims_to_train_mask_Q: List[Tuple[int, int]] = None, dims_to_train_mask_K: List[Tuple[int, int]] = None):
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
    def __init__(self, model: HookedTransformer, heads_to_intervene: List[Tuple[int, int]], dims_to_train_mask_Q: List[Tuple[int, int]] = None, dims_to_train_mask_K: List[Tuple[int, int]] = None):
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

    def get_fwd_hooks(self) -> List[Tuple[str, partial]]:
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

def analyze_and_visualize_weight_changes(intervention_model: MultiHeadAuxiliaryIntervention, save_dir: str = "weights_visualization"):
    """
    Analyzes weight changes for all intervened heads, calculates an importance score
    based on the sum of absolute weight changes, and visualizes the top 30.
    """
    print(f"\n--- Analyzing Weight Changes for All Intervened Heads ---")
    
    # Ensure the model is on CPU for analysis
    if isinstance(intervention_model, nn.DataParallel):
        intervention_model = intervention_model.module
    intervention_model.cpu()

    # Ensure save directory exists
    import os
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    head_scores = {}

    for i, (layer_idx, head_idx) in enumerate(intervention_model.heads_to_intervene):
        intervention_module = intervention_model.interventions[i]
        original_weights = intervention_model.original_weights[i]

        trained_W_Q = intervention_module.W_Q_aux.detach()
        trained_W_K = intervention_module.W_K_aux.detach()
        original_W_Q = original_weights['W_Q'].cpu()
        original_W_K = original_weights['W_K'].cpu()

        # Calculate the importance score as the sum of absolute differences
        score = torch.abs(trained_W_Q - original_W_Q).sum() + torch.abs(trained_W_K - original_W_K).sum()
        head_scores[f"L{layer_idx}H{head_idx}"] = score.item()

    # Sort heads by importance score in descending order
    sorted_heads = sorted(head_scores.items(), key=lambda item: item[1], reverse=True)

    # --- Print Statistics about the Score Distribution ---
    scores = np.array([score for head, score in sorted_heads])
    print("\n--- Statistics on Weight Change Scores ---")
    print(f"  Mean:   {np.mean(scores):.4f}")
    print(f"  Median: {np.median(scores):.4f}")
    print(f"  Std Dev:{np.std(scores):.4f}")
    print(f"  Min:    {np.min(scores):.4f} (Head: {sorted_heads[-1][0]})")
    print(f"  Max:    {np.max(scores):.4f} (Head: {sorted_heads[0][0]})")
    print(f"  25th Percentile: {np.percentile(scores, 25):.4f}")
    print(f"  75th Percentile: {np.percentile(scores, 75):.4f}")
    print("-----------------------------------------")

    print("\nTop Heads by Weight Change (Importance Score):")
    for head_name, score in sorted_heads[:100]:
        print(f"  {head_name}: {score:.4f}")

    print(f"\nVisualizing the top 30 heads with the most weight changes...")
    for i, (head_name, score) in enumerate(sorted_heads[:30]):
        layer, head = [s for s in head_name.split('H')]
        layer = int(layer[1:])
        head = int(head)
        # Find the index corresponding to the head_name
        try:
            head_index_in_list = intervention_model.heads_to_intervene.index((layer, head))
        except ValueError:
            print(f"Warning: Could not find head {head_name} in intervention list. Skipping.")
            continue

        intervention_module = intervention_model.interventions[head_index_in_list]
        original_weights = intervention_model.original_weights[head_index_in_list]

        trained_W_Q = intervention_module.W_Q_aux.detach()
        trained_W_K = intervention_module.W_K_aux.detach()
        original_W_Q = original_weights['W_Q'].cpu()
        original_W_K = original_weights['W_K'].cpu()

        delta_W_Q = torch.abs(trained_W_Q - original_W_Q)
        delta_W_K = torch.abs(trained_W_K - original_W_K)

        fig, axes = plt.subplots(1, 2, figsize=(18, 8), dpi=150)
        
        sns.heatmap(delta_W_Q.numpy(), ax=axes[0], cmap="viridis")
        axes[0].set_title(f"W_Q Change for {head_name} (Score: {score:.2f})")
        axes[0].set_xlabel("Head Dimension")
        axes[0].set_ylabel("Model Dimension")

        sns.heatmap(delta_W_K.numpy(), ax=axes[1], cmap="viridis")
        axes[1].set_title(f"W_K Change for {head_name}")
        axes[1].set_xlabel("Head Dimension")
        axes[1].set_ylabel("Model Dimension")
        
        plt.tight_layout()
        save_path = os.path.join(save_dir, f"top_{i+1:02d}_{head_name}_weight_delta.png")
        plt.savefig(save_path)
        plt.close()
    
    print(f"Saved visualizations for top 30 heads to '{save_dir}/'")


def evaluate_interpolation_and_extrapolation(model, intervention_model, args, device):
    """
    Evaluates the model's performance on a range of sequence lengths to test
    interpolation and extrapolation.
    """
    print("\n--- Starting Interpolation and Extrapolation Evaluation ---")

    # Ensure the intervention model is on the correct device and in eval mode
    intervention_model.to(device)
    intervention_model.eval()

    # Get forward hooks, handling DataParallel wrapper
    if isinstance(intervention_model, nn.DataParallel):
        fwd_hooks = intervention_model.module.get_fwd_hooks()
    else:
        fwd_hooks = intervention_model.get_fwd_hooks()

    # Define lengths to test
    interpolation_lengths = np.unique(np.linspace(10, args.ood_length, num=20, dtype=int))
    
    extrapolation_base = round(args.ood_length / 10) * 10
    extrapolation_lengths = np.array([
        extrapolation_base - 40, extrapolation_base - 30, extrapolation_base - 20, extrapolation_base - 10,
        extrapolation_base + 10, extrapolation_base + 20, extrapolation_base + 30, extrapolation_base + 50
    ])
    extrapolation_lengths = extrapolation_lengths[extrapolation_lengths > 0] # Ensure positive lengths

    all_lengths_to_test = np.unique(np.concatenate([interpolation_lengths, extrapolation_lengths]))
    
    print(f"Testing {len(all_lengths_to_test)} different lengths...")
    
    results = []

    with torch.no_grad():
        for length in tqdm.tqdm(all_lengths_to_test, desc="Evaluating Lengths"):
            # Create a new data generator for the specific length
            eval_generator = get_data_generator(
                model.tokenizer, True, True, True, (2, 2), (length, length), seed=np.random.randint(10000)
            )
            
            # Generate a batch of data
            try:
                eval_samples = list(itertools.islice(eval_generator.generate_samples(), args.batch_size))
                if not eval_samples:
                    print(f"Warning: Could not generate samples for length {length}. Skipping.")
                    continue
                input_ids, target_ids = pad_batch(eval_samples, pad_value_input=0, pad_value_target=-100, device=device)
            except Exception as e:
                print(f"Error generating data for length {length}: {e}")
                continue

            # Run model with intervention
            intervened_logits = model.run_with_hooks(input_ids, fwd_hooks=fwd_hooks)
            
            # Compute scores
            _, accuracy = compute_scores(intervened_logits, input_ids, target_ids, tokenizer=model.tokenizer, output=False)
            
            print(f"Length: {length}, Accuracy: {accuracy:.2%}")
            results.append({"length": length, "accuracy": accuracy})

    # --- Save and Plot Results ---
    if not results:
        print("No evaluation results to save.")
        return

    results_df = pd.DataFrame(results)
    
    # Save to CSV
    csv_path = "addition_interpolation_extrapolation_results.csv"
    results_df.to_csv(csv_path, index=False)
    print(f"\nSaved evaluation results to '{csv_path}'")

    # Plot results
    plt.figure(figsize=(12, 7))
    sns.lineplot(data=results_df, x="length", y="accuracy", marker="o")
    plt.title("Model Performance by Sequence Length (With Intervention)")
    plt.xlabel("Sequence Length")
    plt.ylabel("Accuracy")
    plt.grid(True, which="both", ls="--")
    plt.axvline(x=args.ood_length, color='r', linestyle='--', label=f'OOD Training Length ({args.ood_length})')
    plt.legend()
    
    plot_path = "addition_interpolation_extrapolation_plot.png"
    plt.savefig(plot_path)
    print(f"Saved performance plot to '{plot_path}'")
    plt.close()

    # Log results to wandb
    if wandb.run:
        wandb.log({"interpolation_extrapolation_results": wandb.Table(dataframe=results_df)})
        wandb.log({"interpolation_extrapolation_plot": wandb.Image(plot_path)})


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


def analyze_head_patterns(
    model: HookedTransformer,
    intervention_model: MultiHeadAuxiliaryIntervention, 
    ood_input_ids: torch.Tensor,
    ood_ref_patterns: torch.Tensor,
    save_dir: str = "addition_pattern_analysis",
    similarity_threshold: float = None
):
    """
    Analyzes learned attention patterns for the addition task. It identifies important heads
    based on two metrics: weight change magnitude and similarity to a reference pattern.
    It then visualizes the learned patterns for the most interesting heads, zooming in on the
    relevant sequence area.
    """
    print("\n--- Analyzing Learned Attention Patterns for Addition Task ---")

    # Ensure the model is on CPU for analysis
    current_intervention_model = intervention_model.module if isinstance(intervention_model, nn.DataParallel) else intervention_model
    current_intervention_model.cpu()
    model.cpu()
    
    sample_input = ood_input_ids[0].cpu()
    reference_pattern = ood_ref_patterns[0].cpu()

    # --- Find the relevant part of the sequence to visualize ---
    # Find the first row that is not all -100s to crop the prompt
    valid_rows = (reference_pattern.sum(dim=1) != -100 * reference_pattern.shape[1])
    if torch.any(valid_rows):
        start_index = torch.where(valid_rows)[0][0].item()
    else:
        start_index = 0
    
    print(f"Cropping visualizations to start from index {start_index} to hide the prompt.")
    
    # Crop the reference pattern
    cropped_ref_pattern = reference_pattern[start_index:, start_index:]
    # Replace -100 with 0 for similarity calculation and visualization
    cropped_ref_pattern[cropped_ref_pattern == -100] = 0

    # Ensure save directory exists
    import os
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # --- Score all heads by weight change and similarity ---
    weight_change_scores = {}
    similarity_scores = {}

    # We need to get the resid_pre hook to compute the data-dependent bias
    layer_to_resid_pre = {}
    def _cache_resid_pre_hook(resid_pre, hook, layer_idx):
        layer_to_resid_pre[layer_idx] = resid_pre

    hooks = []
    layers_to_cache = set(l for l, h in current_intervention_model.heads_to_intervene)
    for layer_idx in layers_to_cache:
        hooks.append((utils.get_act_name("resid_pre", layer_idx), partial(_cache_resid_pre_hook, layer_idx=layer_idx)))

    # Run a forward pass to cache the necessary activations
    with torch.no_grad():
        if sample_input.dim() == 1:
            sample_input = sample_input.unsqueeze(0)
        model.run_with_hooks(sample_input, fwd_hooks=hooks)

    for i, (layer_idx, head_idx) in enumerate(current_intervention_model.heads_to_intervene):
        head_name = f"L{layer_idx}H{head_idx}"
        intervention_module = current_intervention_model.interventions[i]
        
        # 1. Calculate weight change score
        original_weights = current_intervention_model.original_weights[i]
        trained_W_Q = intervention_module.W_Q_aux.detach()
        trained_W_K = intervention_module.W_K_aux.detach()
        original_W_Q = original_weights['W_Q'].cpu()
        original_W_K = original_weights['W_K'].cpu()
        score = torch.abs(trained_W_Q - original_W_Q).sum() + torch.abs(trained_W_K - original_W_K).sum()
        weight_change_scores[head_name] = score.item()

        # 2. Calculate similarity score
        resid_pre = layer_to_resid_pre.get(layer_idx)
        if resid_pre is not None:
            with torch.no_grad():
                # The resid_pre is for the whole batch, but we analyze with the first sample
                learned_bias = intervention_module(resid_pre[0].unsqueeze(0)).squeeze(0)
            
            # Crop the learned bias to match the reference
            cropped_learned_bias = learned_bias[start_index:, start_index:]

            similarity = torch.nn.functional.cosine_similarity(
                cropped_learned_bias.flatten().unsqueeze(0), 
                cropped_ref_pattern.flatten().unsqueeze(0)
            ).item()
            similarity_scores[head_name] = similarity
        else:
            similarity_scores[head_name] = 0.0

    # --- Identify Heads to Visualize ---
    sorted_by_weight = sorted(weight_change_scores.items(), key=lambda item: item[1], reverse=True)
    sorted_by_similarity = sorted(similarity_scores.items(), key=lambda item: item[1], reverse=True)

    if similarity_threshold is None:
        similarity_threshold = sorted_by_similarity[30][1]

    heads_to_visualize = set()
    # Add top 30 heads by weight change
    for head_name, score in sorted_by_weight[:30]:
        heads_to_visualize.add(head_name)
    # Add heads with high similarity
    for head_name, score in sorted_by_similarity:
        if score > similarity_threshold:
            heads_to_visualize.add(head_name)

    print(f"\nFound {len(heads_to_visualize)} heads to visualize (Top 30 by weight change or similarity > {similarity_threshold}).")

    # --- Generate and Save Visualizations ---
    for head_name in tqdm.tqdm(list(heads_to_visualize), desc="Generating Visualizations"):
        layer_str, head_str = head_name.replace('L', '').split('H')
        layer, head = int(layer_str), int(head_str)
        
        try:
            head_index_in_list = current_intervention_model.heads_to_intervene.index((layer, head))
        except ValueError:
            continue

        intervention_module = current_intervention_model.interventions[head_index_in_list]
        resid_pre = layer_to_resid_pre.get(layer)
        if resid_pre is None:
            continue

        with torch.no_grad():
            learned_bias = intervention_module(resid_pre[0].unsqueeze(0)).squeeze(0)
        
        cropped_learned_bias = learned_bias[start_index:, start_index:]

        fig, axes = plt.subplots(1, 2, figsize=(22, 10), dpi=150)
        
        sim_score = similarity_scores.get(head_name, 0.0)
        wc_score = weight_change_scores.get(head_name, 0.0)

        sns.heatmap(cropped_learned_bias.numpy(), ax=axes[0], cmap="viridis", cbar=True)
        axes[0].set_title(f"Learned Pattern for {head_name}\nSimilarity: {sim_score:.4f} | Weight Δ: {wc_score:.2f}")
        axes[0].set_xlabel("Key Position (Cropped)")
        axes[0].set_ylabel("Query Position (Cropped)")
        
        sns.heatmap(cropped_ref_pattern.numpy(), ax=axes[1], cmap="viridis", cbar=True)
        axes[1].set_title("Reference Pattern (Cropped)")
        axes[1].set_xlabel("Key Position (Cropped)")
        axes[1].set_ylabel("Query Position (Cropped)")
        
        plt.tight_layout()
        save_path = os.path.join(save_dir, f"pattern_{head_name}.png")
        plt.savefig(save_path)
        plt.close()

    print(f"Saved visualizations to '{save_dir}/'")


def main(args):
    # --- wandb setup ---
    if args.wandb_project:
        wandb.login()
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.wandb_name,
            config=args
        )

    if not torch.cuda.is_available() or torch.cuda.device_count() <= 1:
        print("Multi-GPU training requires at least 2 GPUs. Falling back to single device.")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        device_ids = None
        use_data_parallel = False
    else:
        device_ids = list(range(torch.cuda.device_count()))
        device = f"cuda:{device_ids[0]}"
        use_data_parallel = True
        print(f"Using {len(device_ids)} GPUs for DataParallel: {device_ids}")

    model = load_model(args.model_weights)
    model.to(device)
    
    important_heads = [(l, h) for l in range(model.cfg.n_layers) for h in range(model.cfg.n_heads)]
    print(f"Intervening on all {len(important_heads)} heads.")

    ood_data_generator = get_data_generator(
        model.tokenizer, True, True, True, (2, 2), (args.ood_length_start, args.ood_length), seed=42
    )
    sample_text, sample_input_ids, _, _ = next(ood_data_generator.generate_samples())
    seq_len = sample_input_ids.shape[0]
    print(f"Tokenized sequence length for OOD data: {seq_len}")

    dims_to_train_mask_Q = parse_dim_mask(args.dims_to_train_mask_Q)
    dims_to_train_mask_K = parse_dim_mask(args.dims_to_train_mask_K)

    intervention_model = MultiHeadAuxiliaryIntervention(
        model=model,
        heads_to_intervene=important_heads,
        dims_to_train_mask_Q=dims_to_train_mask_Q,
        dims_to_train_mask_K=dims_to_train_mask_K
        )
    
    if use_data_parallel:
        print(f"Wrapping intervention model in nn.DataParallel for GPUs: {device_ids}")
        intervention_model = nn.DataParallel(intervention_model, device_ids=device_ids)
    
    intervention_model.to(device)
    
    for param in model.parameters():
        param.requires_grad = False

    optimizer = torch.optim.Adam(intervention_model.parameters(), lr=args.lr)
    
    print("\n--- Starting Intervention Training on OOD Data ---")
    
    ood_samples = list(itertools.islice(ood_data_generator.generate_samples(), args.batch_size))
    ood_input_ids = torch.stack([s[1] for s in ood_samples]).to(device)
    ood_target_ids = torch.stack([s[2] for s in ood_samples]).to(device)
    ood_ref_patterns = torch.stack([s[3] for s in ood_samples]).to(device)
    
    print("\nPerformance on OOD data BEFORE intervention:")
    with torch.no_grad():
        original_logits = model(ood_input_ids)
        _, acc_before = compute_scores(original_logits, ood_input_ids, ood_target_ids, tokenizer=model.tokenizer)
        if wandb.run:
            wandb.log({"ood_accuracy_before": acc_before})

    if use_data_parallel:
        fwd_hooks = intervention_model.module.get_fwd_hooks()
    else:
        fwd_hooks = intervention_model.get_fwd_hooks()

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
        print(i, flush=True)
        if i % 10 == 0:
            loss, acc = compute_scores(intervened_logits, input_batch, target_batch, tokenizer=model.tokenizer)
            print(f"Step {i+1}/{args.training_steps}: Loss = {loss.item():.4f}, Accuracy = {acc:.2%}", flush=True)
            if wandb.run:
                wandb.log({"train/loss": loss.item(), "train/acc": acc})
        else:
            loss, acc = compute_scores(intervened_logits, input_batch, target_batch, tokenizer=model.tokenizer, output=False)
        
        if acc > 0.99:
            break
        
        # Add L1 regularization if lambda is set
        if args.l1_lambda > 0:
            l1_penalty = 0.0
            model_for_loss = intervention_model.module if use_data_parallel else intervention_model
            for i, intervention in enumerate(model_for_loss.interventions):
                original_W_Q = model_for_loss.original_weights[i]['W_Q'].to(device)
                original_W_K = model_for_loss.original_weights[i]['W_K'].to(device)
                
                l1_penalty += torch.abs(intervention.W_Q_aux - original_W_Q).sum()
                l1_penalty += torch.abs(intervention.W_K_aux - original_W_K).sum()
            
            loss += args.l1_lambda * l1_penalty

        loss.backward()
        if i % 20 == 0 and wandb.run:
            grad_norm = np.sqrt(sum([torch.norm(p.grad.detach().cpu())**2 for p in intervention_model.parameters() if p.grad is not None]))
            wandb.log({"train/grad_norm": grad_norm})

        # Apply gradient masking if specified
        model_to_mask = intervention_model.module if use_data_parallel else intervention_model
        for intervention in model_to_mask.interventions:
            if dims_to_train_mask_Q is not None and intervention.W_Q_aux.grad is not None:
                intervention.W_Q_aux.grad *= intervention.grad_mask_W_Q
            if dims_to_train_mask_K is not None and intervention.W_K_aux.grad is not None:
                intervention.W_K_aux.grad *= intervention.grad_mask_W_K

        optimizer.step()


    print("\n--- Training Finished ---")
    print("Performance on OOD data AFTER intervention:")
    with torch.no_grad():
        intervened_logits = model.run_with_hooks(ood_input_ids, fwd_hooks=fwd_hooks)
        _, acc_after = compute_scores(intervened_logits, ood_input_ids, ood_target_ids, tokenizer=model.tokenizer)
        if wandb.run:
            wandb.log({"ood_accuracy_after": acc_after})

    # --- Save the trained intervention model ---
    final_intervention_model = intervention_model.module if use_data_parallel else intervention_model
    if args.wandb_name:
        # Create a directory for checkpoints if it doesn't exist
        import os
        checkpoints_dir = "intervention_checkpoints"
        if not os.path.exists(checkpoints_dir):
            os.makedirs(checkpoints_dir)
        
        save_path = os.path.join(checkpoints_dir, f"intervention_weights_{args.wandb_name}.pt")
        torch.save(final_intervention_model.state_dict(), save_path)
        print(f"Saved trained intervention model weights to {save_path}")

    # --- Analysis of Learned Weights ---
    evaluate_interpolation_and_extrapolation(model, final_intervention_model, args, device)
    analyze_and_visualize_weight_changes(final_intervention_model)

    # --- Detailed Pattern Analysis ---
    analyze_head_patterns(
        model=model,
        intervention_model=final_intervention_model,
        ood_input_ids=ood_input_ids,
        ood_ref_patterns=ood_ref_patterns,
        similarity_threshold=args.similarity_threshold
    )

    if wandb.run:
        wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train an auxiliary attention intervention network for the Long Addition task.")
    parser.add_argument("--model_weights", type=str, default="checkpoints/llama_instruct_addition_finetuned_hooked.weights", help="Path to the finetuned model weights.")
    parser.add_argument("--ood_length", type=int, default=200, help="Fixed sequence length for OOD training.")
    parser.add_argument("--ood_length_start", type=int, default=150, help="Fixed sequence length for OOD training.")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size for intervention training.")
    parser.add_argument("--training_steps", type=int, default=4000, help="Total number of training steps.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate for the optimizer.")
    parser.add_argument("--dims_to_train_mask_Q", type=str, default="63-64", help="Comma-separated list of dimension ranges to train for W_Q (e.g., '0-10,20-30').")
    parser.add_argument("--dims_to_train_mask_K", type=str, default="63-64", help="Comma-separated list of dimension ranges to train for W_K (e.g., '0-10,20-30').")
    parser.add_argument("--l1_lambda", type=float, default=0.1, help="Strength of L1 regularization on weight changes.")
    parser.add_argument("--similarity_threshold", type=float, default=None, help="Cosine similarity threshold for visualizing attention patterns.")
    parser.add_argument("--wandb_project", type=str, default="algorithmic_reasoning", help="Wandb project name.")
    parser.add_argument("--wandb_entity", type=str, default="transformersclub", help="Wandb entity name.")
    parser.add_argument("--wandb_name", type=str, default="train_aux_attn_add_150_200_63-64_WEIGHTS", help="Wandb run name.")
    
    args = parser.parse_args()
    main(args)