import torch
import torch.nn as nn
import transformer_lens
from transformer_lens import HookedTransformer
import tqdm.auto as tqdm
import numpy as np
import argparse
import wandb
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
import os
import re
from typing import List, Tuple
import random

# --- Data Loading and Splitting ---

def get_squad_length_split(tokenizer, short_length_max: int, long_length_range: str, num_long_samples: int = None):
    """
    Loads the SQuAD dataset and splits it into two subsets based on context length.
    - short_samples: all samples with context length <= short_length_max.
    - long_samples: `num_long_samples` randomly sampled from contexts within `long_length_range`.
    """
    print("Loading SQuAD dataset to perform length-based split...")
    squad_dataset = load_dataset("squad", split="train")

    # Parse long_length_range
    try:
        long_min, long_max = map(int, long_length_range.split('-'))
    except ValueError:
        raise ValueError("long_length_range must be in the format 'min-max', e.g., '101-500'.")

    short_samples = []
    long_samples_pool = []

    print(f"Splitting dataset with short_length_max={short_length_max} and long_range={long_length_range}...")
    for example in tqdm.tqdm(squad_dataset, desc="Splitting SQuAD by length"):
        context = example['context']
        tokenized_length = len(tokenizer.encode(context))
        
        if tokenized_length <= short_length_max:
            short_samples.append(example)
        elif long_min <= tokenized_length <= long_max:
            long_samples_pool.append(example)
            
    print(f"Found {len(short_samples)} samples <= {short_length_max} tokens (squad_short)")
    print(f"Found {len(long_samples_pool)} samples in range {long_length_range} for the long pool.")

    # Randomly sample from the long_samples_pool if num_long_samples is specified
    if num_long_samples is not None and len(long_samples_pool) > 0:
        if len(long_samples_pool) < num_long_samples:
            print(f"Warning: Requested {num_long_samples} long samples, but only {len(long_samples_pool)} are available in the specified range. Using all available.")
            long_samples = long_samples_pool
        else:
            print(f"Randomly sampling {num_long_samples} samples from the long pool.")
            long_samples = random.sample(long_samples_pool, num_long_samples)
    else:
        long_samples = long_samples_pool

    print(f"Final size of 'long_samples': {len(long_samples)}")
    
    return short_samples, long_samples

class SquadSubset(Dataset):
    """A custom Dataset for a subset of SQuAD samples."""
    def __init__(self, samples, tokenizer, max_length=512):
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        example = self.samples[idx]
        context = example['context']
        question = example['question']
        answer = example['answers']['text'][0]

        chat = [
            {"role": "user", "content": f"Context: {context}\n\nQuestion: {question}"},
            {"role": "assistant", "content": answer}
        ]
        
        try:
            full_prompt = self.tokenizer.apply_chat_template(chat, tokenize=False)
            full_tokens = self.tokenizer.encode(full_prompt)

            inference_chat = [chat[0]]
            inference_prompt = self.tokenizer.apply_chat_template(inference_chat, tokenize=False, add_generation_prompt=True)
            inference_tokens = self.tokenizer.encode(inference_prompt)
            
            input_ids = torch.tensor(full_tokens, dtype=torch.long)
            target_ids = input_ids.clone()
            target_ids[:len(inference_tokens)] = -100

            if len(input_ids) > self.max_length:
                input_ids = input_ids[:self.max_length]
                target_ids = target_ids[:self.max_length]

            return "squad_sample", input_ids, target_ids
        except Exception:
            # Return None if there's an error, will be filtered by collate_fn
            return None

def collate_fn(batch):
    """Custom collate_fn that filters out None values."""
    batch = [b for b in batch if b is not None]
    if not batch:
        return None, None, None
    
    names = [b[0] for b in batch]
    input_ids = [b[1] for b in batch]
    target_ids = [b[2] for b in batch]
    return names, input_ids, target_ids

def pad_batch(input_ids_list, target_ids_list, pad_value_input, pad_value_target, device):
    """Pads a batch of samples to the same length."""
    padded_input_ids = torch.nn.utils.rnn.pad_sequence(
        input_ids_list, batch_first=True, padding_value=pad_value_input
    ).to(device)
    
    padded_target_ids = torch.nn.utils.rnn.pad_sequence(
        target_ids_list, batch_first=True, padding_value=pad_value_target
    ).to(device)

    return padded_input_ids, padded_target_ids

def parse_dim_mask(dim_mask_str: str) -> List[Tuple[int, int]]:
    """Parses a string like '0-10,20-35' into a list of tuples [(0, 10), (20, 35)]."""
    if not dim_mask_str:
        return None
    ranges = []
    for part in dim_mask_str.split(','):
        start, end = part.split('-')
        ranges.append((int(start), int(end)))
    return ranges

# --- Model Loading and Training ---

def load_model(model_name, device, model_weights_path=None):
    """Loads the HookedTransformer model from HF or a local checkpoint."""
    if model_weights_path and os.path.exists(model_weights_path):
        print(f"Loading model from checkpoint: {model_weights_path}")
        config = transformer_lens.loading.get_pretrained_model_config(model_name, device=device)
        model = transformer_lens.HookedTransformer(config)
        model.load_and_process_state_dict(torch.load(model_weights_path, map_location=device))
    else:
        print(f"Loading base model from Hugging Face: {model_name}")
        model = transformer_lens.HookedTransformer.from_pretrained(model_name, device=device)
    
    if model.tokenizer.pad_token is None:
        model.tokenizer.pad_token = model.tokenizer.eos_token
        
    return model

def compute_scores(logits, target, tokenizer=None, output=False, decoded_input=None):
    """Computes loss and accuracy."""
    ignore_index = -100
    target = target.long()
    loss = torch.nn.functional.cross_entropy(
        logits.view(-1, logits.size(-1)),
        target.view(-1),
        ignore_index=ignore_index
    )
    predictions = torch.argmax(logits, dim=-1)
    correct = (predictions == target) & (target != ignore_index)
    
    valid_targets = (target != ignore_index).sum().item()
    accuracy = correct.sum().item() / valid_targets if valid_targets > 0 else 0.0

    if output:
        print(f"Loss: {loss.item():.4f}, Accuracy: {accuracy:.2%}", flush=True)
        if tokenizer:
            target_sample = target[0]
            pred_sample = predictions[0]
            answer_mask = target_sample != ignore_index
            if answer_mask.any():
                answer_tokens_target = target_sample[answer_mask]
                answer_tokens_pred = pred_sample[answer_mask]
                decoded_target = tokenizer.decode(answer_tokens_target)
                decoded_pred = tokenizer.decode(answer_tokens_pred)
                print("--- Sample Decoded ---")
                print(f"Target:     '{decoded_target}'")
                print(f"Prediction: '{decoded_pred}'")
                print("----------------------")
    return loss, accuracy

def train_loop(model, data_loader, steps, optimizer, device, tokenizer, mask_Q=None, mask_K=None, verify_mask_once=False):
    """A generic training loop with optional gradient mask verification."""
    model.train()
    data_iterator = iter(data_loader)
    for i in tqdm.tqdm(range(steps), desc="Training"):
        optimizer.zero_grad()
        try:
            _, input_ids, target_ids = next(data_iterator)
        except StopIteration:
            data_iterator = iter(data_loader)
            _, input_ids, target_ids = next(data_iterator)
        
        if input_ids is None: continue

        input_batch, target_batch = pad_batch(input_ids, target_ids, tokenizer.pad_token_id, -100, device)
        
        logits = model(input_batch)
        loss, acc = compute_scores(logits, target_batch)
        
        if torch.isnan(loss):
            print("Warning: Loss is NaN. Skipping step.")
            continue

        loss.backward()

        # Apply gradient masking manually
        if mask_Q is not None or mask_K is not None:
            for layer in model.blocks:
                if mask_Q is not None and layer.attn.W_Q.grad is not None:
                    layer.attn.W_Q.grad *= mask_Q
                if mask_K is not None:
                    if hasattr(layer.attn, 'W_K') and layer.attn._W_K.grad is not None:
                         layer.attn._W_K.grad *= mask_K
        
        # Verification step for the mask
        if i == 0 and verify_mask_once and (mask_Q is not None or mask_K is not None):
            print("\n--- Verifying Gradient Masks (First Step Only) ---")
            for l_idx, layer in enumerate(model.blocks):
                if mask_Q is not None and layer.attn.W_Q.grad is not None:
                    grad_Q = layer.attn.W_Q.grad
                    masked_out_Q_grads = grad_Q[mask_Q == 0]
                    masked_in_Q_grads = grad_Q[mask_Q == 1]
                    assert torch.all(masked_out_Q_grads == 0), f"Layer {l_idx}: Gradients outside Q mask are not zero!"
                    assert torch.any(masked_in_Q_grads != 0), f"Layer {l_idx}: All gradients inside Q mask are zero!"
                    print(f"Layer {l_idx} W_Q mask: OK")

                if mask_K is not None and hasattr(layer.attn, '_W_K') and layer.attn._W_K.grad is not None:
                    grad_K = layer.attn._W_K.grad
                    masked_out_K_grads = grad_K[mask_K == 0]
                    masked_in_K_grads = grad_K[mask_K == 1]
                    assert torch.all(masked_out_K_grads == 0), f"Layer {l_idx}: Gradients outside K mask are not zero!"
                    assert torch.any(masked_in_K_grads != 0), f"Layer {l_idx}: All gradients inside K mask are zero!"
                    print(f"Layer {l_idx} _W_K mask: OK")
            print("--- Gradient Mask Verification Passed ---\n")


        optimizer.step()

        if i % 100 == 0:
            print(f"Step {i}: Loss={loss.item():.4f}, Acc={acc:.2%}", flush=True)
            if wandb.run:
                wandb.log({"train/loss": loss.item(), "train/acc": acc})

def evaluate_model(model, data_loader, device, tokenizer, eval_name="Evaluation"):
    """A generic evaluation loop."""
    model.eval()
    total_loss, total_acc, num_batches = 0, 0, 0
    
    print(f"\n--- Starting {eval_name} ---")
    with torch.no_grad():
        for i, (_, input_ids, target_ids) in enumerate(tqdm.tqdm(data_loader, desc=eval_name)):
            if input_ids is None: continue
            
            input_batch, target_batch = pad_batch(input_ids, target_ids, tokenizer.pad_token_id, -100, device)
            logits = model(input_batch)
            
            print_output = (i == 0) # Print first batch
            loss, accuracy = compute_scores(logits, target_batch, tokenizer, output=print_output)
            
            if not torch.isnan(loss):
                total_loss += loss.item()
                total_acc += accuracy
                num_batches += 1

    if num_batches > 0:
        avg_loss = total_loss / num_batches
        avg_acc = total_acc / num_batches
        print(f"--- {eval_name} Results ---")
        print(f"Average Loss: {avg_loss:.4f}")
        print(f"Average Accuracy: {avg_acc:.2%}")
        print("--------------------------")
        if wandb.run:
            wandb.log({f"eval/{eval_name}_loss": avg_loss, f"eval/{eval_name}_acc": avg_acc})
    else:
        print(f"No valid batches found for {eval_name}.")

# --- Main Experiment Logic ---

def main(args):
    if args.wandb_project:
        wandb.init(project=args.wandb_project, name=args.wandb_name, config=args)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # --- STEP 0: Load base model and split data ---
    base_model = load_model(args.model_name, device)
    short_samples, long_samples = get_squad_length_split(
        base_model.tokenizer, 
        args.short_length_max, 
        args.long_length_range, 
        args.num_long_samples
    )

    short_dataset = SquadSubset(short_samples, base_model.tokenizer, args.max_length)
    long_dataset = SquadSubset(long_samples, base_model.tokenizer, args.max_length)

    short_loader = DataLoader(short_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    long_loader = DataLoader(long_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    # --- STEP 1: Finetune on squad_short ---
    model_short_tuned = load_model(args.model_name, device, args.initial_checkpoint)
    
    if not args.initial_checkpoint:
        print("\n--- STEP 1: Finetuning on Short Sequences ---")
        optimizer = torch.optim.Adam(model_short_tuned.parameters(), lr=args.lr)
        train_loop(model_short_tuned, short_loader, args.training_steps_short, optimizer, device, model_short_tuned.tokenizer)
        
        # Save the finetuned model
        save_path = "finetuned_on_short.pt"
        torch.save(model_short_tuned.state_dict(), save_path)
        print(f"Saved model finetuned on short sequences to '{save_path}'")
        if wandb.run: wandb.save(save_path)
    else:
        print("\n--- STEP 1: Skipped (using provided checkpoint) ---")

    # --- STEP 2: Evaluate on squad_long (baseline) ---
    evaluate_model(model_short_tuned, long_loader, device, model_short_tuned.tokenizer, "Baseline Eval on Long Seqs")

    # --- STEP 3: Finetune QK matrices on squad_long ---
    print("\n--- STEP 3: Finetuning QK Matrices on Long Sequences ---")
    
    # Freeze all parameters
    for param in model_short_tuned.parameters():
        param.requires_grad = False
    
    # Unfreeze only W_Q and W_K
    for layer in model_short_tuned.blocks:
        layer.attn.W_Q.requires_grad = True
        layer.attn._W_K.requires_grad = True
        
    # Create gradient masks if specified
    dims_to_train_mask_Q = parse_dim_mask(args.dims_to_train_mask_Q)
    dims_to_train_mask_K = parse_dim_mask(args.dims_to_train_mask_K)
    mask_Q, mask_K = None, None
    if dims_to_train_mask_Q:
        mask_Q = torch.zeros_like(model_short_tuned.blocks[0].attn.W_Q.data, requires_grad=False, device=device)
        for start, end in dims_to_train_mask_Q:
            mask_Q[:, :, start:end] = 1.
    if dims_to_train_mask_K:
        mask_K = torch.zeros_like(model_short_tuned.blocks[0].attn._W_K.data, requires_grad=False, device=device)
        for start, end in dims_to_train_mask_K:
            mask_K[:, :, start:end] = 1.

    trainable_params = [p for p in model_short_tuned.parameters() if p.requires_grad]
    optimizer_qk = torch.optim.Adam(trainable_params, lr=args.lr_qk)
    
    train_loop(model_short_tuned, long_loader, args.training_steps_long_qk, optimizer_qk, device, model_short_tuned.tokenizer, mask_Q=mask_Q, mask_K=mask_K, verify_mask_once=True)

    # --- STEP 4: Final evaluation on squad_long ---
    evaluate_model(model_short_tuned, long_loader, device, model_short_tuned.tokenizer, "Final Eval on Long Seqs (after QK tune)")

    if wandb.run:
        wandb.finish()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SQuAD Length Extrapolation Finetuning Experiment.")
    parser.add_argument("--model_name", type=str, default="meta-llama/Llama-3.2-1B-Instruct", help="Base model from Hugging Face.")
    parser.add_argument("--initial_checkpoint", type=str, default=None, help="Optional: Path to a model already finetuned on short sequences.")
    parser.add_argument("--short_length_max", type=int, default=50, help="Max token length for the 'short' dataset.")
    parser.add_argument("--long_length_range", type=str, default="400-1000", help="Token length range for the 'long' dataset pool (e.g., '101-500').")
    parser.add_argument("--num_long_samples", type=int, default=1000, help="Number of samples to randomly draw from the long dataset pool.")
    parser.add_argument("--max_length", type=int, default=1024, help="Max sequence length for padding and truncation.")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size for training.")
    parser.add_argument("--training_steps_short", type=int, default=1000, help="Training steps for initial finetuning on short sequences.")
    parser.add_argument("--training_steps_long_qk", type=int, default=1000, help="Training steps for QK-only finetuning on long sequences.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate for initial finetuning.")
    parser.add_argument("--lr_qk", type=float, default=1e-4, help="Learning rate for QK-only finetuning.")
    parser.add_argument("--dims_to_train_mask_Q", type=str, default="63-64", help="Dimension ranges to train for W_Q (e.g., '0-10,20-30').")
    parser.add_argument("--dims_to_train_mask_K", type=str, default="63-64", help="Dimension ranges to train for W_K (e.g., '0-10,20-30').")
    parser.add_argument("--wandb_project", type=str, default="squad_length_extrapolation", help="Wandb project name.")
    parser.add_argument("--wandb_name", type=str, default="llama1B-extrapolation-test", help="Wandb run name.")
    
    args = parser.parse_args()
    main(args)
