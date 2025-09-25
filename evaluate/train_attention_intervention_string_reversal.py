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

# Add paths to import generators
sys.path.insert(0, "..")
sys.path.insert(0, "../generators")

from generators.string_reversal import StringReversalGenerator

# --- Model and Data ---

def load_model(model_weights_path):
    """Loads the HookedTransformer model."""
    config = transformer_lens.loading.get_pretrained_model_config("meta-llama/Llama-3.2-1B-Instruct")
    model = transformer_lens.HookedTransformer(config)
    model.load_and_process_state_dict(torch.load(model_weights_path, weights_only=True))
    return model

def get_data_generator(tokenizer, use_few_shot, use_instruction, apply_chat_template, length, seed=0):
    """Returns a data generator for the string reversal task."""
    return StringReversalGenerator(
        tokenizer=tokenizer,
        seed=seed,
        use_few_shot=use_few_shot,
        use_instruction=use_instruction,
        apply_chat_template=apply_chat_template,
        length=length
    )

# --- Core Logic ---

def compute_scores(logits, input, target, tokenizer=None, output=True):
    """Computes cross-entropy loss, accuracy, and optionally decodes high-accuracy predictions."""
    ignore_index = -100
    # Ensure target is long type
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
                
                # Decode all parts
                decoded_target_answer = tokenizer.decode(answer_tokens_target)
                decoded_pred_answer = tokenizer.decode(answer_tokens_pred)

                print("--- Sample Decoded ---")
                print(f"  Target:     '{decoded_target_answer}'")
                print(f"  Prediction: '{decoded_pred_answer}'")
                print("----------------------")

    return loss, accuracy

def zero_ablate_multiple_heads_hook(
    z: Float[torch.Tensor, "batch pos head_index d_head"],
    hook: HookPoint,
    heads_to_ablate: dict[int, list[int]]
) -> Float[torch.Tensor, "batch pos head_index d_head"]:
    """Zeros out the output of specified attention heads."""
    layer = int(hook.name.split(".")[1])
    if layer in heads_to_ablate:
        heads_in_this_layer = heads_to_ablate[layer]
        z[:, :, heads_in_this_layer, :] = 0.0
    return z

# --- Intervention Network ---

class AttentionIntervention(nn.Module):
    """
    A trainable component that learns a simple additive bias for the attention matrix.
    This is the simplest form of intervention: a single learnable matrix per head.
    """
    def __init__(self, seq_len):
        super().__init__()
        
        # Create a learnable bias matrix of size (seq_len, seq_len)
        self.attention_bias = nn.Parameter(torch.empty(seq_len, seq_len))
        
        # Initialize the bias to very small random values.
        with torch.no_grad():
            small_init_std = 1e-5 
            self.attention_bias.normal_(mean=0.0, std=small_init_std)

    def forward(self, attention_scores):
        # attention_scores: [batch, seq_len, seq_len]
        # Add the learnable bias. It will be broadcast across the batch dimension.
        return attention_scores + self.attention_bias

class MultiHeadIntervention(nn.Module):
    """Container for multiple AttentionIntervention networks."""
    def __init__(self, heads_to_intervene: list[tuple[int, int]], seq_len: int):
        super().__init__()
        self.heads_to_intervene = heads_to_intervene
        self.interventions = nn.ModuleDict()
        for layer, head in heads_to_intervene:
            self.interventions[f"L{layer}H{head}"] = AttentionIntervention(seq_len)

    def get_intervention_hook(self):
        def intervention_hook(
            attn_scores: Float[torch.Tensor, "batch n_heads seq_len seq_len"],
            hook: HookPoint
        ) -> Float[torch.Tensor, "batch n_heads seq_len seq_len"]:
            layer = int(hook.name.split(".")[1])
            # Clone the tensor to avoid in-place modification errors
            modified_attn_scores = attn_scores.clone()
            
            for head_idx in range(attn_scores.shape[1]):
                if (layer, head_idx) in self.heads_to_intervene:
                    intervention_net = self.interventions[f"L{layer}H{head_idx}"]
                    # Apply intervention on the cloned tensor
                    modified_attn_scores[:, head_idx, :, :] = intervention_net(attn_scores[:, head_idx, :, :])
            return modified_attn_scores
        
        return intervention_hook

    def get_fwd_hooks(self):
        # The intervention should happen on the scores *before* the softmax.
        is_attn_scores_hook = lambda name: name.endswith("hook_attn_scores")
        return [(is_attn_scores_hook, self.get_intervention_hook())]

# --- Analysis ---

def analyze_and_visualize_biases(
    intervention_model: MultiHeadIntervention, 
    reference_pattern: torch.Tensor, 
    heads_to_analyze: list[tuple[int, int]], 
    similarity_threshold: float = 0.5,
    save_dir: str = "bias_analysis"
):
    """
    Analyzes learned attention biases against a reference pattern for multiple heads,
    calculates a similarity score, and visualizes only the heads above a certain threshold.
    """
    print("\n--- Analyzing All Learned Biases vs. Reference Pattern ---")
    
    # Replace -100 with 0 in the reference pattern
    reference_pattern[reference_pattern == -100] = 0
    
    # Ensure the model is on CPU for analysis
    if isinstance(intervention_model, nn.DataParallel):
        intervention_model = intervention_model.module
    intervention_model.cpu()
    
    # Ensure save directory exists
    import os
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    head_scores = {}

    for layer, head in heads_to_analyze:
        intervention_module = intervention_model.interventions[f"L{layer}H{head}"]
        learned_bias = intervention_module.attention_bias.detach()

        # Flatten both tensors to compute cosine similarity
        learned_bias_flat = learned_bias.flatten()
        reference_pattern_flat = reference_pattern.cpu().flatten()
        
        # Compute cosine similarity
        similarity_score = torch.nn.functional.cosine_similarity(
            learned_bias_flat.unsqueeze(0), 
            reference_pattern_flat.unsqueeze(0)
        ).item()
        
        head_scores[f"L{layer}H{head}"] = similarity_score

    # Sort heads by similarity score in descending order
    sorted_heads = sorted(head_scores.items(), key=lambda item: item[1], reverse=True)

    print("\nSimilarity Scores (Learned Bias vs. Reference Pattern):")
    for head_name, score in sorted_heads:
        print(f"  {head_name}: {score:.4f}")

    print(f"\nVisualizing heads with similarity score > {similarity_threshold}...")
    visualized_count = 0
    if similarity_threshold is None:
        similarity_threshold = sorted_heads[30][1]

    for head_name, score in sorted_heads:
        if score > similarity_threshold:
            visualized_count += 1
            layer, head = [s for s in head_name.split('H')]
            layer = int(layer[1:])
            head = int(head)

            intervention_module = intervention_model.interventions[head_name]
            learned_bias = intervention_module.attention_bias.detach()
            
            fig, axes = plt.subplots(1, 2, figsize=(20, 9), dpi=150)
            
            sns.heatmap(learned_bias.numpy(), ax=axes[0], cmap="viridis", cbar=True)
            axes[0].set_title(f"Learned Bias for {head_name} (Score: {score:.4f})")
            axes[0].set_xlabel("Key Position")
            axes[0].set_ylabel("Query Position")
            
            sns.heatmap(reference_pattern.cpu().numpy(), ax=axes[1], cmap="viridis", cbar=True)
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

# --- Main Execution ---

def main(args):
    # Check for available GPUs for DataParallel
    if not torch.cuda.is_available() or torch.cuda.device_count() <= 1:
        print("Multi-GPU training requires at least 2 GPUs. Falling back to single device.")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        device_ids = None
        use_data_parallel = False
    else:
        # Use all available GPUs
        device_ids = list(range(torch.cuda.device_count()))
        device = f"cuda:{device_ids[0]}" # Primary device
        use_data_parallel = True
        print(f"Using {len(device_ids)} GPUs for DataParallel: {device_ids}")

    # 1. Load Model
    model = load_model(args.model_weights)
    model.to(device)
    
    # For string reversal, we intervene on all heads by default.
    important_heads = [(l, h) for l in range(model.cfg.n_layers) for h in range(model.cfg.n_heads)]
    print(f"Intervening on all {len(important_heads)} heads.")

    # 3. Setup for OOD Training
    ood_data_generator = get_data_generator(
        model.tokenizer, True, True, True, (args.ood_length, args.ood_length), seed=42
    )
    sample_text, sample_input_ids, _, _ = next(ood_data_generator.generate_samples())
    seq_len = sample_input_ids.shape[0]
    print(f"Tokenized sequence length for OOD data: {seq_len}")

    # 4. Instantiate and Train Intervention Model
    intervention_model = MultiHeadIntervention(heads_to_intervene=important_heads, seq_len=seq_len)
    
    if use_data_parallel:
        print(f"Wrapping intervention model in nn.DataParallel for GPUs: {device_ids}")
        intervention_model = nn.DataParallel(intervention_model, device_ids=device_ids)
    
    intervention_model.to(device)
    
    for param in model.parameters():
        param.requires_grad = False

    optimizer = torch.optim.Adam(intervention_model.parameters(), lr=args.lr)
    
    print("\n--- Starting Intervention Training on OOD Data ---")
    
    # Evaluate performance before intervention
    ood_samples = list(itertools.islice(ood_data_generator.generate_samples(), args.batch_size))
    ood_input_ids = torch.stack([s[1] for s in ood_samples]).to(device)
    ood_target_ids = torch.stack([s[2] for s in ood_samples]).to(device)
    ood_ref_patterns = torch.stack([s[3] for s in ood_samples]).to(device)
    
    print("\nPerformance on OOD data BEFORE intervention:")
    with torch.no_grad():
        base_logits = model(ood_input_ids)
        compute_scores(base_logits, ood_input_ids, ood_target_ids, tokenizer=model.tokenizer)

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
            print("Data generator exhausted. This shouldn't happen with an infinite generator.")
            break
            
        input_batch = torch.stack([s[1] for s in batch_samples]).to(device)
        target_batch = torch.stack([s[2] for s in batch_samples]).to(device)

        intervened_logits = model.run_with_hooks(input_batch, fwd_hooks=fwd_hooks)
        
        loss, acc = compute_scores(intervened_logits, input_batch, target_batch, tokenizer=model.tokenizer, output=False)
        
        if (i + 1) % 10 == 0:
            print(f"Step {i+1}/{args.training_steps}: Loss = {loss.item():.4f}, Accuracy = {acc:.2%}", flush=True)
            compute_scores(intervened_logits, input_batch, target_batch, tokenizer=model.tokenizer)

        loss.backward()
        optimizer.step()

    print("\n--- Training Finished ---")
    print("Performance on OOD data AFTER intervention:")
    with torch.no_grad():
        final_logits = model.run_with_hooks(ood_input_ids, fwd_hooks=fwd_hooks)
        compute_scores(final_logits, ood_input_ids, ood_target_ids, tokenizer=model.tokenizer)

    # --- Analysis of Learned Biases ---
    if important_heads:
        analyze_and_visualize_biases(
            intervention_model=intervention_model,
            reference_pattern=ood_ref_patterns[0], # Use the first reference pattern from the OOD batch
            heads_to_analyze=important_heads,
            similarity_threshold=args.similarity_threshold
        )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train an attention intervention network for the String Reversal task.")
    parser.add_argument("--model_weights", type=str, default="checkpoints/llama_instruct_string_reversal_finetuned_hooked.weights", help="Path to the finetuned model weights.")
    parser.add_argument("--ood_length", type=int, default=200, help="Fixed sequence length for OOD training.")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size for intervention training.")
    parser.add_argument("--training_steps", type=int, default=600, help="Total number of training steps.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate for the optimizer.")
    parser.add_argument("--similarity_threshold", type=float, default=None, help="Threshold for visualizing head biases.")
    
    args = parser.parse_args()
    main(args)
