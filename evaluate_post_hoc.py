import os
import sys
import json
import random
import numpy as np
import torch
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tqdm
from omegaconf import OmegaConf, DictConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.utils.data import DataLoader, Dataset
import traceback
import argparse
import subprocess

from headinfer.mp import mp_headinfer
from headinfer.cache import OffloadedCache



# --- Copy of configurations and environment setup from finetune_niah_single.py ---



# Set random seed for reproducibility (match original script)
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)




# --- Copy of classes and functions from finetune_niah_single.py ---

class NIAHDataset(Dataset):
    def __init__(self, data, tokenizer, max_length=131072):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # Handle list of outputs by concatenating them
        outputs = item.get('outputs', [])
        if isinstance(outputs, list):
            answer = ", ".join(outputs)
        else:
            answer = str(outputs)
            
        # Construct full text: Input + Answer Prefix + Answer
        # Ensure keys exist, default to empty string if not
        inp = item.get('input', '')
        prefix = item.get('answer_prefix', '')
        
        full_text = inp + prefix + answer
        
        full_ids = self.tokenizer.encode(full_text, add_special_tokens=False)
        input_part_ids = self.tokenizer.encode(inp + prefix, add_special_tokens=False)
        
        full_tensor = torch.tensor(full_ids, dtype=torch.long)
        
        # Truncate
        if len(full_tensor) > self.max_length:
            full_tensor = full_tensor[:self.max_length]
            
        input_ids = full_tensor[:-1].clone()
        target_ids = full_tensor[1:].clone()
        
        # Mask prompt
        prompt_len = len(input_part_ids)
        if prompt_len > 1:
            mask_len = min(prompt_len - 1, len(target_ids) - 1)
            target_ids[:mask_len] = -100
            
        return input_ids, target_ids, item.get('length', len(full_ids))

def collate_fn(batch):
    # Batch size is typically 1 for these long context tasks
    input_ids = [b[0] for b in batch]
    target_ids = [b[1] for b in batch]
    lengths = [b[2] for b in batch]
    
    # Pad to max in batch
    max_len = max(len(ids) for ids in input_ids)
    padded_inputs = torch.stack([torch.nn.functional.pad(ids, (0, max_len - len(ids)), value=0) for ids in input_ids])
    padded_targets = torch.stack([torch.nn.functional.pad(ids, (0, max_len - len(ids)), value=-100) for ids in target_ids])
    
    return padded_inputs, padded_targets, lengths

def load_data(cfg):
    data_path = cfg.data.path
    min_train_len = cfg.finetuning.train_min_len
    max_train_len = cfg.finetuning.train_max_len
    
    print(f"Loading data from {data_path}", flush=True)
    
    # Parameters for sampling
    bin_size = cfg.finetuning.get("bin_size", 2000)
    samples_per_bin = cfg.finetuning.get("eval_samples_per_bin", 10)
    filter_max_len = cfg.data.get("filter_max_len", 110000)
    
    print(f"Streaming data. ID range: [{min_train_len}, {max_train_len}].")
    print(f"OOD sampling: bin_size={bin_size}, max_per_bin={samples_per_bin}")
    
    id_data = [] # Keep all ID data
    ood_bins = {} # Reservoir sampling for OOD
    ood_bin_counts = {}
    
    total_lines = 0
    
    with open(data_path, 'r') as f:
        for line in f:
            if not line.strip(): continue
            total_lines += 1
            
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            length = item["length"]
            
            if filter_max_len is not None and length > filter_max_len:
                continue

            # Check if ID or OOD
            is_id = min_train_len <= length <= max_train_len

            if is_id:
                id_data.append(item)
            else:
                # OOD - Apply Reservoir Sampling
                bin_center = int((length + bin_size / 2) // bin_size) * bin_size
                
                current_count = ood_bin_counts.get(bin_center, 0)
                
                if current_count < samples_per_bin:
                    if bin_center not in ood_bins:
                        ood_bins[bin_center] = []
                    ood_bins[bin_center].append(item)
                else:
                    r = random.randint(0, current_count)
                    if r < samples_per_bin:
                        ood_bins[bin_center][r] = item
                
                ood_bin_counts[bin_center] = current_count + 1

    print(f"Processed {total_lines} lines.", flush=True)
    
    # Flatten OOD
    ood_data = []
    for b_items in ood_bins.values():
        ood_data.extend(b_items)
            
    print(f"ID Samples saved (No filtering): {len(id_data)}")
    print(f"OOD Samples retained after sampling: {len(ood_data)}")
    
    # Split ID data into Train/Val/Test
    # Shuffle ID data
    random.seed(42)
    random.shuffle(id_data)
    
    # Split as per request: Test ~100, Val ~50, Train = Rest
    n = len(id_data)
    
    # Ensure we have enough data, otherwise fallback to small percentages
    target_test = 100
    target_val = 50
    
    if n < (target_test + target_val + 10): 
        print(f"Warning: Dataset size {n} too small for fixed split. Using percentages.")
        n_train = int(n * 0.7)
        n_val = int(n * 0.1)
    else:
        n_test = target_test
        n_val = target_val
        n_train = n - n_val - n_test
    
    train_data = id_data[:n_train]
    val_data = id_data[n_train:n_train+n_val]
    test_id_data = id_data[n_train+n_val:]
    
    print(f"ID Split -> Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_id_data)}", flush=True)
    
    # For global evaluation, we combine Test ID + OOD
    eval_data = test_id_data + ood_data
    
    print(f"Final Evaluation Set: {len(eval_data)} (Test ID + OOD)", flush=True)
    
    return train_data, val_data, eval_data


def evaluate_length_buckets_headinfer(model, test_loader, device, cfg, stage="post_finetune", task_name="NIAH", run_dir=None, eval_run_dir=None):
    print(f"--- Starting Length Evaluation ({stage}) [headinfer] ---", flush=True)
    model.eval()
    results = []
    with torch.inference_mode():
        for batch in tqdm.tqdm(test_loader, desc=f"Evaluating ({stage}) [headinfer]"):
            input_ids, target_ids, lengths = batch
            input_ids = input_ids.to(device)
            target_ids = target_ids.to(device)
            # Compute number of unmasked tokens (valid targets)
            k = (target_ids != -100).sum().item()
            # Use headinfer for efficient inference, keeping only logits for unmasked positions
            outputs = model(input_ids, use_cache=True, past_key_values=OffloadedCache(), num_logits_to_keep=k)
            predictions = torch.argmax(outputs.logits, dim=-1)  # Shape: [batch, k]
            # The predictions correspond to the last k positions of target_ids
            last_k_target = target_ids[:, -k:]
            last_k_mask = last_k_target != -100  # Should all be True for the unmasked part
            correct = (predictions == last_k_target) & last_k_mask
            for i in range(len(lengths)):
                valid_tokens = last_k_mask[i].sum().item()
                if valid_tokens > 0:
                    acc = correct[i].sum().item() / valid_tokens
                    results.append({
                        "length": lengths[i],
                        "accuracy": acc
                    })
            del outputs, predictions
            torch.cuda.empty_cache()
    if not results:
        print("No results collected.")
        return
    df = pd.DataFrame(results)
    bin_size = cfg.finetuning.get("bin_size", 2000)
    min_len = df['length'].min()
    max_len = df['length'].max()
    print(f"Data length range: {min_len} - {max_len}")
    df['length_bin'] = ((df['length'] + bin_size / 2) // bin_size * bin_size).astype(int)
    agg_df = df.groupby('length_bin')['accuracy'].mean().reset_index()
    counts_df = df.groupby('length_bin')['accuracy'].count().reset_index()
    counts_df.rename(columns={'accuracy': 'count'}, inplace=True)
    agg_df = pd.merge(agg_df, counts_df, on='length_bin')
    agg_df.rename(columns={'length_bin': 'token_length'}, inplace=True)
    agg_df['token_length'] = agg_df['token_length'].astype(float)
    agg_df = agg_df.dropna()
    if run_dir is None:
        run_dir = os.getcwd()
    log_file = os.path.join(run_dir, "eval_counts.txt")
    with open(log_file, "w") as f:
        f.write(agg_df[['token_length', 'count', 'accuracy']].to_string())
    print(f"Saved evaluation counts to {log_file}")
    csv_path = os.path.join(run_dir, f"{task_name}_{stage}_interpolation_extrapolation_results.csv")
    agg_df.to_csv(csv_path, index=False)
    print(f"Saved results to {csv_path}", flush=True)
    try:
        plt.figure(figsize=(14, 8))
        if stage in ["post_finetune", "cross_finetune"]:
            if stage == "post_finetune":
                pre_csv_path = os.path.join(run_dir, f"{task_name}_pre_finetune_interpolation_extrapolation_results.csv")
            else:  # cross_finetune
                pre_csv_path = os.path.join(eval_run_dir, f"{task_name}_pre_finetune_interpolation_extrapolation_results.csv")
            if os.path.exists(pre_csv_path):
                pre_df = pd.read_csv(pre_csv_path)
                sns.lineplot(data=pre_df, x="token_length", y="accuracy", label="Pre-Finetune", linestyle="--", marker="x")
        sns.lineplot(data=agg_df, x="token_length", y="accuracy", label=f"{stage.replace('_', ' ').title()}", marker="o")
        plt.axvline(x=cfg.finetuning.train_min_len, color='r', linestyle=':', alpha=0.5, label='Train Min')
        plt.axvline(x=cfg.finetuning.train_max_len, color='r', linestyle=':', alpha=0.5, label='Train Max')
        plt.title(f"Model Performance by Sequence Length: {task_name}")
        plt.xlabel("Sequence Length")
        plt.ylabel("Accuracy")
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.legend()
        plot_path = os.path.join(run_dir, f"{task_name}_{stage}_plot.png")
        plt.savefig(plot_path)
        plt.close()
        print(f"Saved plot to {plot_path}")
    except Exception as e:
        print(f"Plotting failed: {e}")
        traceback.print_exc()

# --- Post-Hoc Execution Logic ---

def worker_main(run_dir):
    print(f"\n{'='*50}")
    print(f"Processing run directory: {run_dir}", flush=True)
    print(f"{'='*50}")
    config_path = os.path.join(run_dir, ".hydra", "config.yaml")
    model_path = os.path.join(run_dir, "model_finetuned.pt")
    if not os.path.exists(config_path):
        print(f"Skipping: Config not found at {config_path}")
        return
    if not os.path.exists(model_path):
        print(f"Skipping: Model checkpoint not found at {model_path}")
        return
    cfg = OmegaConf.load(config_path)
    print(f"Task: {os.path.basename(cfg.data.path)}")
    print(f"Loading model: {cfg.model.name}")
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model.name,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        low_cpu_mem_usage=True
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Data
    _, _, eval_data = load_data(cfg)
    eval_dataset = NIAHDataset(eval_data, tokenizer, max_length=cfg.data.max_length)
    test_loader = DataLoader(eval_dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)
    task_name = os.path.basename(cfg.data.path).replace(".jsonl", "")
    # Load finetuned weights
    print(f"Loading finetuned weights from {model_path}")
    state_dict = torch.load(model_path, map_location="cpu")
    # Clean module prefix if needed
    clean_sd = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            clean_sd[k[7:]] = v
        else:
            clean_sd[k] = v
    missing, unexpected = model.load_state_dict(clean_sd, strict=False)
    print(f"Weights loaded. Missing: {len(missing)} keys. Unexpected: {len(unexpected)} keys.")
    if len(unexpected) > 0:
        print(f"Unexpected keys: {unexpected[:5]} ...")
    # Run Eval with headinfer
    print("Running evaluation", flush=True)
    mp_headinfer(model)
    evaluate_length_buckets_headinfer(
        model,
        test_loader,
        device,
        cfg,
        stage="post_finetune",
        task_name=task_name,
        run_dir=run_dir
    )
    print(f"Finished processing {run_dir}")

def main():
    parser = argparse.ArgumentParser(description="Post-hoc evaluation of finetuned models with headinfer (single GPU)")
    parser.add_argument("root_dir", nargs='?', help="Root directory containing run subdirectories")
    parser.add_argument("--run-dir", help="Internal use: Specific run directory for worker process")
    args = parser.parse_args()
    # WORKER MODE
    if args.run_dir:
        try:
            worker_main(args.run_dir)
        except Exception as e:
            print(f"Detailed Error in worker: {e}")
            traceback.print_exc()
        return
    # MANAGER MODE
    root_dir = args.root_dir
    if not root_dir or not os.path.exists(root_dir):
        print(f"Directory {root_dir} does not exist. Usage: python evaluate_post_hoc.py <root_dir>")
        sys.exit(1)
    # Find all subdirectories containing model_finetuned.pt
    subdirs = []
    if os.path.exists(os.path.join(root_dir, "model_finetuned.pt")):
        subdirs.append(root_dir)
    else:
        for root, dirs, files in os.walk(root_dir):
            if "model_finetuned.pt" in files:
                subdirs.append(root)
    print(f"Found {len(subdirs)} model checkpoints to evaluate.")
    subdirs.sort()
    for i, d in enumerate(subdirs):
        print(f"Launching evaluation for {d} ({i+1}/{len(subdirs)})", flush=True)
        try:
            worker_main(d)
        except Exception as e:
            print(f"Detailed Error in worker: {e}")
            traceback.print_exc()

if __name__ == "__main__":
    main()