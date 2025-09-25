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
from typing import List, Tuple

# Add paths to import generators
sys.path.insert(0, "..")
sys.path.insert(0, "../generators")

from generators.value_assignment import ValueAssignmentGenerator

# --- Model and Data ---

def load_model(model_weights_path):
    """Loads the HookedTransformer model."""
    config = transformer_lens.loading.get_pretrained_model_config("meta-llama/Llama-3.2-1B-Instruct")
    model = transformer_lens.HookedTransformer(config)
    model.load_and_process_state_dict(torch.load(model_weights_path, weights_only=True))
    return model

def get_data_generator(tokenizer, use_few_shot, use_instruction, apply_chat_template, length, seed=0):
    """Returns a data generator for the value assignment task."""
    return ValueAssignmentGenerator(
        tokenizer=tokenizer,
        seed=seed,
        use_few_shot=use_few_shot,
        use_instruction=use_instruction,
        apply_chat_template=apply_chat_template,
        length=length,
        encoding_length=(100, 100)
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
        print(f"Loss: {loss.item():.4f}, Accuracy: {accuracy:.2%}", flush=True)
        if tokenizer:
            target_sample = target[0]
            pred_sample = predictions[0]
            
            answer_mask = target_sample != ignore_index
            if answer_mask.any():
                answer_tokens_target = target_sample[answer_mask]
                answer_tokens_pred = pred_sample[answer_mask]

                answer_start_index = torch.where(answer_mask)[0][0]
                problem_tokens = input[0][-(len(target_sample) - answer_start_index + 100):answer_start_index]

                decoded_problem = tokenizer.decode(problem_tokens)
                decoded_target_answer = tokenizer.decode(answer_tokens_target)
                decoded_pred_answer = tokenizer.decode(answer_tokens_pred)

                #print("--- Sample Decoded ---")
                #print(f"Problem: {decoded_problem}")
                #print(f"Target: \n{decoded_target_answer}")
                #print(f"Prediction: \n'{decoded_pred_answer}")
                #print("----------------------")
    return loss, accuracy

# --- Intervention Network ---
def parse_dim_mask(dim_mask_str: str) -> List[Tuple[int, int]]:
    """Parses a string like '0-10,20-35' into a list of tuples [(0, 10), (20, 35)]."""
    if not dim_mask_str:
        return None
    ranges = []
    for part in dim_mask_str.split(','):
        start, end = part.split('-')
        ranges.append((int(start), int(end)))
    return ranges

def rotate_every_two(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    out = torch.stack((-x2, x1), dim=-1)
    return out.reshape(x.shape)

def apply_rotary_pos_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return x * cos.unsqueeze(0) + rotate_every_two(x) * sin.unsqueeze(0)

def build_rope_cos_sin(seq_len: int, d_head: int, device: torch.device, dtype=torch.float32):
    if d_head % 2 != 0:
        raise ValueError("d_head must be even for RoPE.")
    inv_freq = 1.0 / (10000 ** (torch.arange(0, d_head, 2, device=device, dtype=dtype) / d_head))
    positions = torch.arange(seq_len, device=device, dtype=dtype)
    sinusoid_inp = torch.einsum("p , i -> p i", positions, inv_freq)
    sin_embed = torch.sin(sinusoid_inp)
    cos_embed = torch.cos(sinusoid_inp)
    sin = torch.repeat_interleave(sin_embed, repeats=2, dim=-1)
    cos = torch.repeat_interleave(cos_embed, repeats=2, dim=-1)
    return cos, sin

class AuxiliaryAttentionIntervention(nn.Module):
    def __init__(self, W_Q: torch.Tensor, W_K: torch.Tensor, b_Q: torch.Tensor, b_K: torch.Tensor, d_head: int, dims_to_train_mask: List[Tuple[int, int]] = None):
        super().__init__()
        if d_head % 2 != 0:
            raise ValueError("d_head must be even for RoPE to work properly.")
        self.d_head = d_head
        self.W_Q_aux = nn.Parameter(W_Q.clone())
        self.W_K_aux = nn.Parameter(W_K.clone())
        self.b_Q_aux = nn.Parameter(b_Q.clone())
        self.b_K_aux = nn.Parameter(b_K.clone())
        self.dims_to_train_mask = dims_to_train_mask
        if dims_to_train_mask is not None:
            d_model = W_Q.shape[0]
            mask_Q = torch.zeros((d_model, d_head))
            for start, end in dims_to_train_mask:
                mask_Q[:, start:end] = 1.0
            self.register_buffer('grad_mask_W_Q', mask_Q)
            mask_K = torch.zeros((d_model, d_head))
            for start, end in dims_to_train_mask:
                mask_K[:, start:end] = 1.0
            self.register_buffer('grad_mask_W_K', mask_K)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, d_model = x.shape
        device = x.device
        dtype = x.dtype
        q_aux = einsum("b p d, d h -> b p h", x, self.W_Q_aux) + self.b_Q_aux
        k_aux = einsum("b p d, d h -> b p h", x, self.W_K_aux) + self.b_K_aux
        cos, sin = build_rope_cos_sin(seq_len=seq_len, d_head=self.d_head, device=device, dtype=dtype)
        q_aux = apply_rotary_pos_emb(q_aux, cos, sin)
        k_aux = apply_rotary_pos_emb(k_aux, cos, sin)
        attn_scores_bias = einsum("b i h, b j h -> b i j", q_aux, k_aux)
        attn_scores_bias = attn_scores_bias / (self.d_head ** 0.5)
        return attn_scores_bias

class FullAuxiliaryMHAIntervention(nn.Module):
    def __init__(self, W_Q: torch.Tensor, W_K: torch.Tensor, W_V: torch.Tensor, W_O: torch.Tensor, b_Q: torch.Tensor, b_K: torch.Tensor, b_V: torch.Tensor, b_O: torch.Tensor, d_head: int, dims_to_train_mask: List[Tuple[int, int]] = None):
        super().__init__()
        self.d_head = d_head
        self.W_Q_aux = nn.Parameter(W_Q.clone())
        self.W_K_aux = nn.Parameter(W_K.clone())
        self.W_V_aux = nn.Parameter(W_V.clone())
        self.W_O_aux = nn.Parameter(W_O.clone())
        self.b_Q_aux = nn.Parameter(b_Q.clone())
        self.b_K_aux = nn.Parameter(b_K.clone())
        self.b_V_aux = nn.Parameter(b_V.clone())
        self.b_O_aux = nn.Parameter(b_O.clone())

        if dims_to_train_mask:
            d_model = W_Q.shape[0]
            mask_Q = torch.zeros((d_model, d_head))
            mask_K = torch.zeros((d_model, d_head))
            mask_V = torch.zeros((d_model, d_head))
            for start, end in dims_to_train_mask:
                mask_Q[:, start:end] = 1.0
                mask_K[:, start:end] = 1.0
                mask_V[:, start:end] = 1.0
            self.register_buffer('grad_mask_W_Q', mask_Q)
            self.register_buffer('grad_mask_W_K', mask_K)
            self.register_buffer('grad_mask_W_V', mask_V)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, d_model = x.shape
        device = x.device
        dtype = x.dtype
        q_aux = einsum("b p d, d h -> b p h", x, self.W_Q_aux) + self.b_Q_aux
        k_aux = einsum("b p d, d h -> b p h", x, self.W_K_aux) + self.b_K_aux
        v_aux = einsum("b p d, d h -> b p h", x, self.W_V_aux) + self.b_V_aux
        
        cos, sin = build_rope_cos_sin(seq_len, self.d_head, device, dtype)
        q_aux = apply_rotary_pos_emb(q_aux, cos, sin)
        k_aux = apply_rotary_pos_emb(k_aux, cos, sin)
        
        attn_scores = einsum("b i h, b j h -> b i j", q_aux, k_aux) / (self.d_head ** 0.5)
        attn_pattern = torch.softmax(attn_scores, dim=-1)
        
        z = einsum("b i j, b j h -> b i h", attn_pattern, v_aux)
        
        output = einsum("b i h, h d -> b i d", z, self.W_O_aux) + self.b_O_aux
        return output

class MultiHeadIntervention(nn.Module):
    def __init__(self, model: HookedTransformer, heads_to_intervene: List[Tuple[int, int]], intervention_type: str, dims_to_train_mask: List[Tuple[int, int]] = None):
        super().__init__()
        self.model = model
        self.heads_to_intervene = heads_to_intervene
        self.intervention_type = intervention_type
        
        interventions = []
        self.original_weights = []
        for layer_idx, head_idx in heads_to_intervene:
            attn_head = model.blocks[layer_idx].attn
            d_head = attn_head.W_Q.shape[-1]
            
            self.original_weights.append({
                'W_Q': attn_head.W_Q[head_idx].clone().detach(),
                'W_K': attn_head.W_K[head_idx].clone().detach(),
                'W_V': attn_head.W_V[head_idx].clone().detach(),
                'W_O': attn_head.W_O[head_idx].clone().detach(),
            })

            if intervention_type == 'bias':
                interventions.append(
                    AuxiliaryAttentionIntervention(attn_head.W_Q[head_idx], attn_head.W_K[head_idx], attn_head.b_Q[head_idx], attn_head.b_K[head_idx], d_head, dims_to_train_mask)
                )
            elif intervention_type == 'full_aux_mha':
                interventions.append(
                    FullAuxiliaryMHAIntervention(attn_head.W_Q[head_idx], attn_head.W_K[head_idx], attn_head.W_V[head_idx], attn_head.W_O[head_idx], attn_head.b_Q[head_idx], attn_head.b_K[head_idx], attn_head.b_V[head_idx], attn_head.b_O[head_idx], d_head, dims_to_train_mask)
                )
        self.interventions = nn.ModuleList(interventions)

    def _cache_resid_pre_hook(self, resid_pre, hook, layer_idx):
        hook.ctx[f"resid_pre_{layer_idx}"] = resid_pre

    def _intervention_hook(self, scores_or_z, hook, intervention_idx):
        layer_idx, head_idx = self.heads_to_intervene[intervention_idx]
        resid_pre = self.model.hook_dict[utils.get_act_name("resid_pre", layer_idx)].ctx[f"resid_pre_{layer_idx}"]
        
        intervention_module = self.interventions[intervention_idx]
        
        if self.intervention_type == 'bias':
            attn_bias = intervention_module(resid_pre)
            scores_or_z[:, head_idx, :, :] += attn_bias
        elif self.intervention_type == 'full_aux_mha':
            # This hook is on 'z', we add the output of the auxiliary head
            aux_output = intervention_module(resid_pre) # [batch, seq, d_model]
            # We need to add this to the residual stream *after* the attention layer.
            # A bit tricky. Let's add to z and see.
            # The shape of z is [batch, seq, n_heads, d_head]. We want to add to the whole layer output.
            # This requires hooking result, not z.
            # Let's change hook point for full_aux_mha
            pass

        return scores_or_z
    
    def _full_mha_intervention_hook(self, resid_post, hook, intervention_idx):
        layer_idx, head_idx = self.heads_to_intervene[intervention_idx]
        resid_pre = self.model.hook_dict[utils.get_act_name("resid_pre", layer_idx)].ctx[f"resid_pre_{layer_idx}"]
        intervention_module = self.interventions[intervention_idx]
        aux_output = intervention_module(resid_pre)
        resid_post += aux_output
        return resid_post


    def get_fwd_hooks(self) -> List[Tuple[str, partial]]:
        fwd_hooks = []
        layers_to_cache = set(l for l, h in self.heads_to_intervene)
        for layer_idx in layers_to_cache:
            fwd_hooks.append((utils.get_act_name("resid_pre", layer_idx), partial(self._cache_resid_pre_hook, layer_idx=layer_idx)))

        for i, (layer_idx, head_idx) in enumerate(self.heads_to_intervene):
            if self.intervention_type == 'bias':
                fwd_hooks.append((utils.get_act_name("attn_scores", layer_idx), partial(self._intervention_hook, intervention_idx=i)))
            elif self.intervention_type == 'full_aux_mha':
                 # Hooking result of the attention layer
                fwd_hooks.append((utils.get_act_name("attn_out", layer_idx), partial(self._full_mha_intervention_hook, intervention_idx=i)))

        return fwd_hooks

def analyze_and_visualize_weight_changes(intervention_model: MultiHeadIntervention, head_to_analyze_idx: int = 0):
    print(f"\n--- Analyzing Weight Changes for Intervention {head_to_analyze_idx} ---")
    intervention_module = intervention_model.interventions[head_to_analyze_idx].cpu()
    original_weights = intervention_model.original_weights[head_to_analyze_idx]
    
    trained_W_Q = intervention_module.W_Q_aux.detach().cpu()
    original_W_Q = original_weights['W_Q'].cpu()
    delta_W_Q = torch.abs(trained_W_Q - original_W_Q)

    fig, axes = plt.subplots(1, 1, figsize=(10, 8), dpi=150)
    sns.heatmap(delta_W_Q.numpy(), ax=axes, cmap="viridis")
    axes.set_title(f"Absolute Change in W_Q for Head {intervention_model.heads_to_intervene[head_to_analyze_idx]}")
    plt.savefig("weight_delta_heatmap.png")
    plt.close()

def analyze_bias_vs_reference(intervention_model: MultiHeadIntervention, reference_pattern: torch.Tensor, head_to_analyze_idx: int = 0):
    print(f"\n--- Comparing Learned Bias with Reference Pattern for Head {head_to_analyze_idx} ---")
    intervention_module = intervention_model.interventions[head_to_analyze_idx].cpu()
    
    # We need to compute the bias from the trained weights. This requires a forward pass on some input.
    # Let's grab one sample from the data generator.
    # This is a bit circular. Maybe it's better to get the bias during training.
    # For now, let's assume we can get it.
    # The bias is attn_scores_bias, which is data-dependent.
    # The user probably wants to see if the *mechanism* learned is similar.
    
    # Let's just visualize the reference pattern for now.
    fig, ax = plt.subplots(figsize=(10, 10))
    sns.heatmap(reference_pattern.cpu().numpy(), ax=ax, cmap="viridis")
    ax.set_title("Reference Attention Pattern")
    plt.savefig("reference_attention_pattern.png")
    print("Saved reference attention pattern to 'reference_attention_pattern.png'")
    plt.close()

def analyze_and_visualize_biases(
    intervention_model: MultiHeadIntervention, 
    reference_pattern: torch.Tensor, 
    heads_to_analyze: list[tuple[int, int]], 
    sample_input: torch.Tensor,
    similarity_threshold: float = 0.5,
    save_dir: str = "bias_analysis_value_assignment"
):
    """
    Analyzes learned attention biases against a reference pattern for multiple heads,
    calculates a similarity score, and visualizes only the heads above a certain threshold.
    The bias is data-dependent, so a sample_input is required.
    """
    print("\n--- Analyzing All Learned Biases vs. Reference Pattern ---")

    # Ensure the model is on CPU for analysis
    current_intervention_model = intervention_model.module if isinstance(intervention_model, nn.DataParallel) else intervention_model
    current_intervention_model.cpu()
    current_intervention_model.model.cpu() # Ensure the base model is also on CPU
    
    sample_input = sample_input.cpu()
    reference_pattern = reference_pattern.cpu()
    reference_pattern[reference_pattern == -100] = 0
    # Ensure save directory exists
    import os
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    head_scores = {}



    # We need to get the resid_pre hook to compute the data-dependent bias
    layer_to_resid_pre = {}
    def _cache_resid_pre_hook(resid_pre, hook, layer_idx):
        layer_to_resid_pre[layer_idx] = resid_pre

    hooks = []
    layers_to_cache = set(l for l, h in heads_to_analyze)
    for layer_idx in layers_to_cache:
        hooks.append((utils.get_act_name("resid_pre", layer_idx), partial(_cache_resid_pre_hook, layer_idx=layer_idx)))

    # Run a forward pass to cache the necessary activations
    with torch.no_grad():
        # The hook expects a batch, so we unsqueeze if it's a single sample
        if sample_input.dim() == 1:
            sample_input = sample_input.unsqueeze(0)
        current_intervention_model.model.run_with_hooks(sample_input, fwd_hooks=hooks)

    for i, (layer_idx, head_idx) in enumerate(heads_to_analyze):
        intervention_module = current_intervention_model.interventions[i]
        
        resid_pre = layer_to_resid_pre.get(layer_idx)
        if resid_pre is None:
            print(f"Warning: Could not find cached resid_pre for layer {layer_idx}. Skipping head L{layer_idx}H{head_idx}.")
            continue

        with torch.no_grad():
            learned_bias = intervention_module(resid_pre).squeeze(0)

        learned_bias_flat = learned_bias.flatten()
        reference_pattern_flat = reference_pattern.flatten()
        
        similarity_score = torch.nn.functional.cosine_similarity(
            learned_bias_flat.unsqueeze(0), 
            reference_pattern_flat.unsqueeze(0)
        ).item()
        
        head_scores[f"L{layer_idx}H{head_idx}"] = similarity_score

    sorted_heads = sorted(head_scores.items(), key=lambda item: item[1], reverse=True)

    print("\nSimilarity Scores (Learned Bias vs. Reference Pattern):")
    for head_name, score in sorted_heads:
        print(f"  {head_name}: {score:.4f}")

    print(f"\nVisualizing heads with similarity score > {similarity_threshold}...")
    visualized_count = 0

    if similarity_threshold is None:
        similarity_threshold = sorted_heads[30][1
                                                ]
    for head_name, score in sorted_heads:
        if score > similarity_threshold:
            visualized_count += 1
            layer, head = [s for s in head_name.split('H')]
            layer = int(layer[1:])
            head = int(head)
            intervention_module = current_intervention_model.interventions[heads_to_analyze.index((layer, head))]
            resid_pre = layer_to_resid_pre[layer]
            with torch.no_grad():
                learned_bias = intervention_module(resid_pre).squeeze(0)

            fig, axes = plt.subplots(1, 2, figsize=(20, 9), dpi=150)
            
            sns.heatmap(learned_bias.numpy(), ax=axes[0], cmap="viridis", cbar=True)
            axes[0].set_title(f"Learned Bias for {head_name} (Score: {score:.4f})")
            axes[0].set_xlabel("Key Position")
            axes[0].set_ylabel("Query Position")
            
            sns.heatmap(reference_pattern.numpy(), ax=axes[1], cmap="viridis", cbar=True)
            axes[1].set_title("Reference Attention Pattern")
            axes[1].set_xlabel("Key Position")
            axes[1].set_ylabel("Query Position")
            
            plt.tight_layout()
            save_path = os.path.join(save_dir, f"bias_analysis_{head_name}.png")
            plt.savefig(save_path)
            print(f"  Saved visualization for {head_name} to '{save_path}'")
            plt.close()
            
    if visualized_count == 0:
        print("No heads passed the similarity threshold for visualization.")

def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.model_weights)
    model.to(device)
    
    important_heads = [(l, h) for l in range(model.cfg.n_layers) for h in range(model.cfg.n_heads)]
    
    data_generator = get_data_generator(model.tokenizer, True, True, True, (args.ood_length, args.ood_length), seed=42)
    
    dims_to_train_mask = parse_dim_mask(args.dims_to_train_mask)

    intervention_model = MultiHeadIntervention(
        model=model,
        heads_to_intervene=important_heads,
        intervention_type=args.intervention_type,
        dims_to_train_mask=dims_to_train_mask
    )
    intervention_model.to(device)
    
    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs for intervention model.")
        intervention_model = nn.DataParallel(intervention_model)

    for param in model.parameters():
        param.requires_grad = False

    optimizer = torch.optim.Adam(intervention_model.parameters(), lr=args.lr)
    
    ood_samples = list(itertools.islice(data_generator.generate_samples(), args.batch_size))
    ood_input_ids = torch.stack([s[1] for s in ood_samples]).to(device)
    ood_target_ids = torch.stack([s[2] for s in ood_samples]).to(device)
    ood_ref_patterns = torch.stack([s[3] for s in ood_samples]).to(device) if args.intervention_type == 'bias' else None

    print("\nPerformance on OOD data BEFORE intervention:")
    with torch.no_grad():
        base_logits = model(ood_input_ids)
        compute_scores(base_logits, ood_input_ids, ood_target_ids, tokenizer=model.tokenizer)

    fwd_hooks = intervention_model.module.get_fwd_hooks() if isinstance(intervention_model, nn.DataParallel) else intervention_model.get_fwd_hooks()

    print("\n--- Starting Intervention Training ---")
    training_data_generator = data_generator.generate_samples()
    for i in tqdm.tqdm(range(args.training_steps), desc="Training Steps"):
        optimizer.zero_grad()
        batch_samples = [next(training_data_generator) for _ in range(args.batch_size)]
        input_batch = torch.stack([s[1] for s in batch_samples]).to(device)
        target_batch = torch.stack([s[2] for s in batch_samples]).to(device)
        
        intervened_logits = model.run_with_hooks(input_batch, fwd_hooks=fwd_hooks)
        
        loss, acc = compute_scores(intervened_logits, input_batch, target_batch, tokenizer=model.tokenizer, output=(i % 10 == 0))
        
        if args.l1_lambda > 0:
            l1_penalty = 0.0
            for p in intervention_model.parameters():
                l1_penalty += torch.abs(p).sum()
            loss += args.l1_lambda * l1_penalty

        loss.backward()

        current_intervention_model = intervention_model.module if isinstance(intervention_model, nn.DataParallel) else intervention_model
        if dims_to_train_mask:
            for intervention in current_intervention_model.interventions:
                if hasattr(intervention, 'grad_mask_W_Q') and intervention.W_Q_aux.grad is not None:
                    intervention.W_Q_aux.grad *= intervention.grad_mask_W_Q
                if hasattr(intervention, 'grad_mask_W_K') and intervention.W_K_aux.grad is not None:
                    intervention.W_K_aux.grad *= intervention.grad_mask_W_K
                if args.intervention_type == "full_aux_mha" and hasattr(intervention, 'grad_mask_W_V') and intervention.W_V_aux.grad is not None:
                    intervention.W_V_aux.grad *= intervention.grad_mask_W_V
        
        optimizer.step()

    print("\n--- Training Finished ---")
    print("Performance on OOD data AFTER intervention:")
    with torch.no_grad():
        final_logits = model.run_with_hooks(ood_input_ids, fwd_hooks=fwd_hooks)
        compute_scores(final_logits, ood_input_ids, ood_target_ids, tokenizer=model.tokenizer)
    
    if args.intervention_type == 'bias' and ood_ref_patterns is not None:
        analyze_and_visualize_biases(
            intervention_model=intervention_model,
            reference_pattern=ood_ref_patterns[0],
            heads_to_analyze=important_heads,
            sample_input=ood_input_ids[0],
            similarity_threshold=args.similarity_threshold
        )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train an attention intervention for value assignment.")
    parser.add_argument("--model_weights", type=str, default="checkpoints/llama_instruct_value_assign_finetuned_hooked.weights", help="Path to the finetuned model weights.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
    parser.add_argument("--l1_lambda", type=float, default=0.0, help="L1 regularization lambda.")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size.")
    parser.add_argument("--training_steps", type=int, default=1000, help="Number of training steps.")
    parser.add_argument("--ood_length", type=int, default=100, help="Length of OOD sequences.")
    parser.add_argument("--intervention_type", type=str, choices=['bias', 'full_aux_mha'], default='bias', help="Type of intervention to apply.")
    parser.add_argument("--dims_to_train_mask", type=str, default=None, help="Comma-separated list of dimension ranges to train (e.g., '0-10,50-60').")
    parser.add_argument("--similarity_threshold", type=float, default=None, help="Threshold for visualizing bias-reference similarity.")
    
    args = parser.parse_args()
    main(args)
