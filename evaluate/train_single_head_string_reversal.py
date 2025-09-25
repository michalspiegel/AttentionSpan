import sys
sys.path.insert(0, "..")
sys.path.insert(0, "../generators")
sys.path.insert(0, "../attention_evaluation")

from generators import *
from attention_evaluation import aggregate_attention, evaluate_attention, visualize_attention, compare_attention_runs, evaluate_attention_prediction_correlation, visualize_scores_on_reference_map, analyze_error_positions

from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from torch.utils.data import DataLoader, Dataset
import torch
from torch.optim import AdamW
from tqdm import tqdm
import itertools
from typing import Tuple
import hydra
from omegaconf import DictConfig, OmegaConf
import wandb
import random
import numpy as np

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from collections import deque

OmegaConf.register_new_resolver("as_tuple", lambda *args: tuple(args))

@hydra.main(config_path="configs", config_name="transformers_config", version_base="1.2")
def main(cfg: DictConfig):
    wandb.login()
    wandb.init(**cfg.wandb, config=dict(cfg))
    model, tokenizer = load_model(cfg.model)
    
    if cfg.training is not None:
        train_dataset = load_dataset(tokenizer, cfg.training.train_dataset)
        val_dataset_id = load_dataset(tokenizer, cfg.training.val_dataset_id)
        val_dataset_ood = load_dataset(tokenizer, cfg.training.val_dataset_ood)
        model = train(model, tokenizer, train_dataset, val_dataset_id, val_dataset_ood, cfg.training)
    
    # Load two evaluation datasets from the config.
    if cfg.evaluation is not None:
        if "interpolation_extrapolation" in cfg.evaluation and cfg.evaluation.interpolation_extrapolation.enabled:
            evaluate_interpolation_extrapolation(model, tokenizer, cfg.evaluation)

        eval_dataset1 = load_dataset(tokenizer, cfg.evaluation.dataset1)
        eval_dataset2 = load_dataset(tokenizer, cfg.evaluation.dataset2)
        
        accuracy = evaluate_two_distributions(model, tokenizer, eval_dataset1, eval_dataset2, cfg.evaluation)

    wandb.finish()
    return accuracy



def load_model(cfg: DictConfig):
    # The model should use eager attention implementation to be able to return attentions
    if cfg.is_pretrained:
        model = AutoModelForCausalLM.from_pretrained(cfg.name, attn_implementation="eager")
    else:
        config = AutoConfig.from_pretrained(cfg.name, attn_implementation="eager", **cfg.model_configuration)
        model = AutoModelForCausalLM.from_config(config)
    
    if cfg.load_from_checkpoint:
        model.load_state_dict(torch.load(cfg.checkpoint_filepath, weights_only=True))
    tokenizer = AutoTokenizer.from_pretrained(cfg.name)
    print(model)
    return model, tokenizer


def load_dataset(tokenizer, config: DictConfig) -> Dataset:
    data_generator = globals()[config.generator](tokenizer=tokenizer, **config.generator_parameters)
    samples = itertools.islice(data_generator.generate_samples(), config.num_samples)
    dataset = data_generator.generate_dataset(samples)
    return dataset


def train(model: torch.nn.Module, tokenizer, train_dataset: Dataset, val_dataset_id: Dataset, val_dataset_ood: Dataset, config: DictConfig):
    if config.batch_size >= 64 and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    train_data_loader = DataLoader(train_dataset, batch_size=config.batch_size)
    val_data_loader_id = DataLoader(val_dataset_id, batch_size=config.batch_size)
    val_data_loader_ood = DataLoader(val_dataset_ood, batch_size=config.batch_size)
    
    device = torch.device(config.device)
    model.to(device)
    optimizer = AdamW(model.parameters(), lr=config.learning_rate)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=config.ignore_index)
    model.train()
    
    step = 0
    early_stopping_cfg = config.get("early_stopping", None)
    if early_stopping_cfg and early_stopping_cfg.enabled:
        ood_acc_history = deque(maxlen=early_stopping_cfg.patience)
    
    for epoch in range(config.epochs):
        total_loss = 0.0
        train_iterator = tqdm(train_data_loader)
        for batch in train_iterator:
            input_ids = batch["input_ids"].to(device)
            labels = batch["target_ids"].to(device)
            optimizer.zero_grad()
            outputs = model(input_ids)
            loss = criterion(outputs.logits.view(-1, outputs.logits.size(-1)), labels.view(-1))
            loss.backward()
            optimizer.step()
            step += 1
            total_loss += loss.item()
            train_iterator.set_postfix(loss=loss.item())
            
            if step % 10 == 0:
                wandb.log({"train_loss": loss.item(), "step": step, "epoch": epoch})


            if step % 10 == 0:
                val_acc_id = run_inference(model, val_data_loader_id, config, tokenizer)
                val_acc_ood = run_inference(model, val_data_loader_ood, config, tokenizer)
                grad_norm = np.sqrt(sum([torch.norm(p.grad.detach().to(torch.float32).cpu())**2 for p in model.parameters() if p.grad is not None]))
                print(f"VAL ID ACC: {val_acc_id}, VAL OOD ACC: {val_acc_ood}", flush=True)
                wandb.log({"val/acc_id": val_acc_id, "val/acc_ood": val_acc_ood, "train/grad_norm": grad_norm, "step": step, "epoch": epoch})
                model.train()

                if early_stopping_cfg and early_stopping_cfg.enabled:
                    ood_acc_history.append(val_acc_ood)
                    if (val_acc_id >= early_stopping_cfg.id_accuracy_threshold and
                        all(acc >= early_stopping_cfg.ood_accuracy_threshold for acc in ood_acc_history) and
                        len(ood_acc_history) == early_stopping_cfg.patience):
                        
                        print(f"Early stopping triggered at step {step}.")
                        if config.save_checkpoint:
                            torch.save(model.state_dict(), config.checkpoint_filepath)
                        return model

        avg_loss = total_loss / len(train_data_loader)
        print(f"Epoch {epoch + 1}/{config.epochs}, Loss: {avg_loss:.4f}")
        wandb.log({"avg_train_loss": avg_loss, "epoch": epoch})
    
    if config.save_checkpoint:
        torch.save(model.state_dict(), config.checkpoint_filepath)

    return model

# Function to register hooks to capture gradients for each head.
def capture_head_gradients(attn_tensor, storage):
    # attn_tensor has shape (batch, layers, heads, N, N)
    def hook(grad):
        storage.append(grad)
    attn_tensor.register_hook(hook)

@torch.no_grad()
def run_inference(model: torch.nn.Module, data_loader: DataLoader, cfg: DictConfig, tokenizer):
    accurate = 0
    total = 0
    model.eval()
    device = torch.device(cfg.device)
    for batch_idx, batch in enumerate(tqdm(data_loader, leave=False)):
        input_ids = batch["input_ids"].to(device)
        labels = batch["target_ids"].to(device)
        outputs = model.forward(input_ids, output_attentions=False)
        preds = torch.argmax(outputs.logits, dim=-1)
    
        # Process predictions.
        for pred_ids, inpt_ids, label_ids in zip(preds, input_ids, labels):
            pred_list = pred_ids.tolist()
            label_list = label_ids.tolist()
            # Remove positions with ignore index (-100).
            valid_idx = [i for i, lbl in enumerate(label_list) if lbl != -100]
            filtered_preds = [pred_list[i] for i in valid_idx]
            filtered_labels = [label_list[i] for i in valid_idx]
            if filtered_preds == filtered_labels:
                accurate += 1
            total += 1
        
    return accurate / total if total > 0 else 0


@torch.no_grad()
def evaluate_two_distributions(model: torch.nn.Module, tokenizer, dataset1: Dataset, dataset2: Dataset, config: DictConfig):
    """
    Evaluate the model on two different test distributions. For each distribution, we:
      - Compute prediction accuracy.
      - Aggregate attention scores.
      - Evaluate the aggregated attention statistics.
      - Validate whether the attention scores for individual tokens correlate with prediction correctness.
    Finally, we compare the attention distributions across the two datasets.
    """
    device = torch.device(config.device)
    model.eval()
    model.to(device)
    
    # Prepare accumulators for dataset-level evaluation.
    eval_results = {"dataset1": {"accurate": 0, "total": 0, "percentages": []},
                    "dataset2": {"accurate": 0, "total": 0, "percentages": []}}
    
    # Define a helper function to process one dataset.
    def process_dataset(dataset, key: str):
        data_loader = DataLoader(dataset, batch_size=config.batch_size, drop_last=True)
        # Accumulators for attention prediction correlation.
        all_target_ids = []
        all_predicted_ids = []
        all_attentions = []
        all_attn_labels = []
        all_aggr_att = []
        all_piecewice_acc = []
        
        for batch_idx, batch in enumerate(tqdm(data_loader)):
            input_ids = batch["input_ids"].to(device)
            labels = batch["target_ids"].to(device)
            attn_labels = batch["attn_labels"].to(device)
            outputs = model.forward(input_ids, output_attentions=True)
            preds = torch.argmax(outputs.logits, dim=-1)
            # Aggregate attention.
            # outputs.attentions is a tuple of tensors at each layer.
            attentions = torch.stack(outputs.attentions, dim=1)  # shape: (batch, layers, heads, N, N)
            attentions = attentions.detach().to(torch.float64)
            agg_attn = aggregate_attention(attentions)
            # Process predictions.
            id = 0
            for pred_ids, inpt_ids, label_ids in zip(preds, input_ids, labels):
                pred_list = pred_ids.tolist()
                label_list = label_ids.tolist()
                # Remove positions with ignore index (-100).
                valid_idx = [i for i, lbl in enumerate(label_list) if lbl != -100]
                filtered_preds = [pred_list[i] for i in valid_idx]
                filtered_labels = [label_list[i] for i in valid_idx]
                if filtered_preds == filtered_labels:
                    eval_results[key]["accurate"] += 1
                piecewice_acc = []
                for pred, label in zip(filtered_preds, filtered_labels):
                    if pred == label:
                        piecewice_acc.append(1)
                    else:
                        piecewice_acc.append(0)
                all_piecewice_acc.append(piecewice_acc)

                eval_results[key]["total"] += 1
                id += 1
            
                # Optionally visualize the attention.
                if config.visualize and input_ids.size(0) == 1:
                    tokens = [tokenizer.decode(t, skip_special_tokens=False) for t in inpt_ids]
                    visualize_attention(agg_attn.squeeze(0), attn_labels.squeeze(0), tokens, pred_list, label_list,
                                        name=config.name + "_" + str(random.getrandbits(32)))
                    #visualize_scores_on_reference_map(agg_attn.squeeze(0), attn_labels.squeeze(0), tokens,
                    #                     name=config.name + "_" + str(random.getrandbits(32)))
            # Compute percentages from aggregated attention.
            percentages = []  # Use the provided compute_percentages logic inside evaluate_attention.
            attn_eval = evaluate_attention(agg_attn, attn_labels)
            percentages = attn_eval.get("percentages", [])
            eval_results[key]["percentages"] += [percentages]
            
            # For attention prediction correlation evaluation.
            all_target_ids.append(labels)
            all_predicted_ids.append(preds)
            all_attentions.append(agg_attn)
            all_attn_labels.append(attn_labels)
            all_aggr_att.append(agg_attn)
            
        # Compute and log prediction accuracy.
        accuracy = (eval_results[key]["accurate"] / eval_results[key]["total"]) * 100 if eval_results[key]["total"] > 0 else 0.0
        wandb.log({f"{key}_accuracy": accuracy})
        print(f"{key} Accuracy: {accuracy:.2f}%")

        piecewise_acc_analysis= analyze_error_positions(all_piecewice_acc)
        print(f"{key}_piecewise_acc: {piecewise_acc_analysis}")
        wandb.log({f"{key}_piecewise_acc": piecewise_acc_analysis})

        attn_eval = evaluate_attention(torch.stack(all_aggr_att,dim=0), torch.stack(all_attn_labels, dim=0))
        wandb.log({f"{key}_attention_eval": attn_eval})
        print(f"{key} Attention Evaluation: {attn_eval}")

        corr_result = evaluate_attention_prediction_correlation(
            torch.stack(all_attentions, dim=0),
            torch.stack(all_attn_labels, dim=0),
            torch.stack(all_target_ids, dim=0),
            torch.stack(all_predicted_ids, dim=0)
        )
        wandb.log({f"{key}_attn_prediction_corr": corr_result})
        print(f"{key} Attention-Prediction Correlation: {corr_result}")
    
    # Process both datasets.
    process_dataset(dataset1, "dataset1")
    process_dataset(dataset2, "dataset2")
    
    # Now, compare the attention percentages across the two datasets using the provided function.
    try:
        comparison = compare_attention_runs(eval_results["dataset1"]["percentages"],
                                              eval_results["dataset2"]["percentages"])
        wandb.log({"attn_distribution_comparison": comparison})
        print("Attention Distribution Comparison:", comparison)
    except ValueError as e:
        print("Insufficient samples for attention comparison:", e)
        wandb.log({"attn_distribution_comparison": str(e)})
    
    # Return accuracy on test data
    return  (eval_results["dataset2"]["accurate"] / eval_results["dataset2"]["total"])

def evaluate_interpolation_extrapolation(model, tokenizer, cfg):
    print("\n--- Starting Interpolation and Extrapolation Evaluation ---")
    device = torch.device(cfg.device)
    model.to(device)
    model.eval()

    interp_cfg = cfg.interpolation_extrapolation
    min_len = interp_cfg.min_len
    max_len = interp_cfg.max_len
    num_steps = interp_cfg.num_steps

    if "train_dataset" in cfg:
        train_max_len = cfg.train_dataset.generator_parameters.length[1]
    else:
        # Fallback if not in training mode, find a reasonable value
        train_max_len = (min_len + max_len) / 2 

    lengths_to_test = np.unique(np.linspace(min_len, max_len, num=num_steps, dtype=int))
    
    print(f"Testing {len(lengths_to_test)} different lengths from {min_len} to {max_len}...")
    
    results = []

    with torch.no_grad():
        for length in tqdm(lengths_to_test, desc="Evaluating Lengths"):
            # Create a new generator and dataset for each length
            generator_params = cfg.dataset1.generator_parameters.copy()
            generator_params['length'] = (int(length), int(length))
            
            # Create a temporary config for load_dataset
            temp_dataset_cfg = cfg.dataset1.copy()
            temp_dataset_cfg.generator_parameters = generator_params
            temp_dataset_cfg.num_samples = interp_cfg.get("num_samples_per_length", 10)

            dataset = load_dataset(tokenizer, temp_dataset_cfg)
            data_loader = DataLoader(dataset, batch_size=cfg.batch_size)
            
            # Get average token length for this generator setting
            sample_input_ids = next(iter(data_loader))['input_ids']
            avg_token_len = sample_input_ids.shape[1]

            accuracy = run_inference(model, data_loader, cfg, tokenizer)
            
            results.append({
                "length_param": length,
                "token_length": avg_token_len,
                "accuracy": accuracy
            })

    if not results:
        print("No evaluation results to save.")
        return

    results_df = pd.DataFrame(results)
    
    csv_path = f"{cfg.name}_interpolation_extrapolation_results.csv"
    results_df.to_csv(csv_path, index=False)
    print(f"\nSaved evaluation results to '{csv_path}'")

    plt.figure(figsize=(12, 7))
    sns.lineplot(data=results_df, x="token_length", y="accuracy", marker="o")
    plt.title(f"Model Performance by Sequence Length ({cfg.name})")
    plt.xlabel("Sequence Length (in tokens)")
    plt.ylabel("Accuracy")
    plt.grid(True, which="both", ls="--")
    
    # Find token length corresponding to max training length
    # This is an approximation
    generator_params_train = cfg.dataset1.generator_parameters.copy()
    generator_params_train['length'] = (int(train_max_len), int(train_max_len))
    temp_dataset_cfg_train = cfg.dataset1.copy()
    temp_dataset_cfg_train.generator_parameters = generator_params_train
    temp_dataset_cfg_train.num_samples = 1
    train_len_dataset = load_dataset(tokenizer, temp_dataset_cfg_train)
    if len(train_len_dataset) > 0:
        train_max_token_len = train_len_dataset[0]['input_ids'].shape[0]
        plt.axvline(x=train_max_token_len, color='r', linestyle='--', label=f'Max Training Length (approx. {train_max_token_len} tokens)')

    plt.legend()
    
    plot_path = f"{cfg.name}_interpolation_extrapolation_plot.png"
    plt.savefig(plot_path)
    print(f"Saved performance plot to '{plot_path}'")
    plt.close()

    if wandb.run:
        wandb.log({"interpolation_extrapolation_results": wandb.Table(dataframe=results_df)})

if __name__ == "__main__":
    main()
