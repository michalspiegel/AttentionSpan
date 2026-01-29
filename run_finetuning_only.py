import os
import sys
import subprocess
import pandas as pd
import hydra
from omegaconf import DictConfig, OmegaConf
import numpy as np
import json
from datetime import datetime
import glob
import re

def log_step(message):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}")
    sys.stdout.flush()

def run_command(command, log_file):
    """Executes a command and logs its output."""
    print(f"Executing: {' '.join(command)}")
    with open(log_file, 'a') as f:
        f.write(f"--- Executing: {' '.join(command)} ---\n")
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            print(line, end='')
            f.write(line)
        process.wait()
        f.write(f"--- Finished with exit code {process.returncode} ---\n\n")
    return process.returncode

def aggregate_and_plot_results(results_dir):
    log_step("Aggregating results and generating plots...")
    
    # Path to hydra logs where results are stored
    hydra_base_dir = os.path.join(results_dir, "hydra_logs", "finetuning")
    if not os.path.exists(hydra_base_dir):
        log_step(f"No hydra logs found at {hydra_base_dir}")
        return

    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        log_step("matplotlib or seaborn not installed. Skipping plotting.")
        return

    # Group data by (Model Family, Range)
    grouped_data = {} 

    # Iterate over each experiment directory
    for run_dir in os.listdir(hydra_base_dir):
        full_run_dir = os.path.join(hydra_base_dir, run_dir)
        if not os.path.isdir(full_run_dir):
            continue
            
        # Parse Directory Name
        # Format: {chk_filename}_range{start}_{end}
        # e.g. llama_addition_range600_1000
        
        # 1. Extract Range
        range_match = re.search(r"_range(\d+_\d+)", run_dir)
        if range_match:
            range_str = range_match.group(1)
            prefix_part = run_dir.replace(f"_range{range_str}", "")
        else:
            range_str = "unknown"
            prefix_part = run_dir
            
        # 2. Extract Model Family (Prefix)
        # e.g. llama_addition -> llama
        # e.g. qwen_multiplication -> qwen
        model_family = prefix_part.split('_')[0]
        
        group_key = (model_family, range_str)
        if group_key not in grouped_data:
            grouped_data[group_key] = []
            
        # Find results CSVs in this run directory
        csv_files = glob.glob(os.path.join(full_run_dir, "*_interpolation_extrapolation_results.csv"))
        for f in csv_files:
            basename = os.path.basename(f)
            
            # Identify Task and Stage from filename
            # Format: {generator_name}_{stage}_interpolation_extrapolation_results.csv
            if "_pre_finetune_" in basename:
                stage = "Pre-Finetune"
                task = basename.split("_pre_finetune_")[0]
            elif "_post_finetune_" in basename:
                stage = "Post-Finetune"
                task = basename.split("_post_finetune_")[0]
            else:
                continue
            
            try:
                df = pd.read_csv(f)
                if not df.empty:
                    df['Task'] = task
                    df['Stage'] = stage
                    # We might want to track which specific run this came from, but for aggregation over tasks it's fine
                    grouped_data[group_key].append(df)
            except Exception as e:
                print(f"Error reading {f}: {e}")

    # Generate Plots
    for (model_family, range_key_str), dfs in grouped_data.items():
        if not dfs:
            continue
            
        log_step(f"Generating aggregated plot for Family: {model_family}, Range: {range_key_str.replace('_', '-')}")
        
        full_df = pd.concat(dfs, ignore_index=True)
        
        plt.figure(figsize=(16, 10))
        
        # Get unique tasks to ensure color consistency if desired, though sns handles hue map automatically
        tasks_found = sorted(full_df['Task'].unique())
        
        sns.lineplot(
            data=full_df, 
            x="token_length", 
            y="accuracy", 
            hue="Task",
            style="Stage",
            markers=True,
            dashes={"Pre-Finetune": (2, 2), "Post-Finetune": ""},
            linewidth=2.5,
            err_style=None # Disable error bands if duplicates exist to keep lines clean, or keep them if intended
        )
        
        # Try to parse the range string to get min/max tokens for visualization
        # range_key_str format is typically "start_end" e.g. "600_1000"
        try:
            # We need to map the "start" key (e.g. 600) to actual token length depending on task
            # But here we are aggregating across tasks which might have different token mappings for "600" param?
            # Actually, the range_key_str in run_finetuning_only comes from:
            # run_identifier = f"{chk_filename...}_range{start_key}_{end_key}"
            # where start_key is like "600".
            # AND calibration_config maps "600" to a param value.
            # Wait, the user request says: "visualize also the training distribution bounds similar to this script"
            # In `run_finetuning_only.py` we defined:
            # finetune_ranges = [ {"start": "600", "end": "1000", ...} ]
            # The keys "600" and "1000" ARE the target token lengths roughly.
            # In `finetune_on_ood.py`, we translate these to params, then measure actual tokens.
            # But the keys themselves (start_key, end_key) in `run_finetuning_only` represent the TARGET token range.
            # So we can just plot these values directly as the bounds.
            
            if "_" in range_key_str:
                r_start, r_end = range_key_str.split('_')
                if r_start.isdigit() and r_end.isdigit():
                    t_min = int(r_start)
                    t_max = int(r_end)
                    
                    plt.axvline(x=t_min, color='orange', linestyle=':', linewidth=2, label=f'Train Min ({t_min})')
                    plt.axvline(x=t_max, color='orange', linestyle=':', linewidth=2, label=f'Train Max ({t_max})')
                    plt.axvspan(t_min, t_max, color='orange', alpha=0.1, label='Finetuning Range')
        except Exception as e:
            print(f"Could not parse range for plotting: {range_key_str} ({e})")
        
        plt.title(f"Aggregated Performance: {model_family.upper()} (Range: {range_key_str.replace('_', '-')})\nPre-Finetune (Dashed) vs Post-Finetune (Solid)")
        plt.xlabel("Sequence Length (Tokens)")
        plt.ylabel("Accuracy")
        plt.ylim(-0.05, 1.05)
        plt.grid(True, which="both", ls="--", alpha=0.5)
        plt.legend(bbox_to_anchor=(1.01, 1), loc='upper left', borderaxespad=0.)
        plt.tight_layout()
        
        output_plot = os.path.join(results_dir, f"aggregated_{model_family}_range{range_key_str}.png")
        plt.savefig(output_plot, dpi=150)
        log_step(f"Saved plot to {output_plot}")
        plt.close()

@hydra.main(config_path="experiment_configs", config_name="base_experiment_config", version_base="1.2")
def main(cfg: DictConfig):
    """
    Main finetuning loop.
    Replaces training phase with loading existing checkpoints from `source_dir`.
    """
    log_step("Starting main function")
    
    # --- Setup ---
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = f"finetuning_results_{timestamp}"
    os.makedirs(results_dir, exist_ok=True)
    log_step(f"Created results directory: {results_dir}")
    
    results_csv_path = os.path.join(results_dir, "finetuning_results.csv")
    all_results = []

    # Ensure source_dir is provided
    if not hasattr(cfg, 'source_dir') or not cfg.source_dir:
        print("ERROR: Please provide `source_dir` pointing to the directory containing trained model checkpoints.")
        print("Usage: python run_finetuning_only.py source_dir=/path/to/checkpoints ...")
        return

    source_dir = cfg.source_dir
    log_step(f"Loading checkpoints from: {source_dir}")

    # Load calibration data
    try:
        log_step("Loading calibration data...")
        with open("task_length_calibration_config.json", 'r') as f:
            calibration_config = json.load(f)
        calibration_results_df = pd.read_csv("task_length_calibration_results.csv")
        log_step("Calibration data loaded successfully")
    except FileNotFoundError:
        print("ERROR: Calibration files not found. Please run calibrate_task_lengths.py first.")
        return

    log_step(f"Processing {len(cfg.tasks)} tasks")
    for task_cfg_path in cfg.tasks:
        log_step(f"Processing task config: {task_cfg_path}")
        
        # Determine task name from file path
        task_name = task_cfg_path.split('_')[-1].split('.')[0]
        if "reversal" in task_name: # Handle "string_reversal"
            task_name = "string_reversal"
        if "assignment" in task_name:
            task_name = "value_assignment"
        model = task_cfg_path.split("_")[1]
        
        if task_name not in calibration_config:
            log_step(f"Warning: Task '{task_name}' not found in calibration config. Skipping.")
            continue
            
        # Load task config to find checkpoint path
        task_config_path = os.path.join("evaluate/configs", task_cfg_path)
        if not os.path.exists(task_config_path):
             log_step(f"Warning: Config file not found at {task_config_path}. Skipping.")
             continue
             
        task_conf = OmegaConf.load(task_config_path)
        model_name = task_conf.model.name
        
        # Extract checkpoint filename from config and construct full path
        chk_filename = os.path.basename(task_conf.model.checkpoint_filepath)
        checkpoint_path = os.path.join(source_dir, chk_filename)
        
        if not os.path.exists(checkpoint_path):
            log_step(f"WARNING: Checkpoint not found at {checkpoint_path}. Skipping.")
            continue
        
        # Log training length for reference from calibration
        train_length_param = calibration_config[task_name]['600']
        
        log_step(f"Found checkpoint: {checkpoint_path}")

        # --- 2. Finetuning Phase ---
        
        # Define finetuning ranges
        # 1. 600-1000 tokens (OOD)
        # 2. 1500-1750 tokens
        finetune_ranges = [
            {"start": "600", "end": "2000", "seed": 42},
        ]

        for ft_range in finetune_ranges:
            start_key = ft_range["start"]
            end_key = ft_range["end"]
            
            min_len_param = calibration_config[task_name][start_key]
            max_len_param = calibration_config[task_name][end_key]
            
            ft_seed = ft_range["seed"]

            log_step(f"Starting Finetuning for {task_name} (Range: {start_key}-{end_key} tokens, Length: {min_len_param}-{max_len_param}, Seed: {ft_seed})")
            
            run_identifier = f"{chk_filename.replace('.weights', '')}_range{start_key}_{end_key}"
            finetune_log_path = os.path.join(results_dir, f"finetune_{run_identifier}.log")
            
            # Construct finetuning command
            # NOTE: subprocess.run with a list of args does not support shell redirection like "&>".
            # The args below passed "&>" and the log path as arguments to the python script, which likely caused issues.
            # Removing them and handling output capture via capture_output=True instead.
            finetune_command = [
                "python", "finetune_on_ood.py",
                f"hydra.run.dir={results_dir}/hydra_logs/finetuning/{run_identifier}",
                f"model.name={model_name}",
                f"model.weights_path={checkpoint_path}",
                f"task_config=evaluate/configs/{task_cfg_path}",
                f"finetuning.ood_length={max_len_param}", # Fallback
                f"finetuning.lr={1e-3}",
                f"+finetuning.ood_length_min={min_len_param}",
                f"+finetuning.ood_length_max={max_len_param}",
                f"finetuning.seed={ft_seed}"
            ]
            
            log_step(f"Running command: {' '.join(finetune_command)}")

            # Run finetuning and capture results
            try:
                # Run subprocess allowing stdout/stderr to stream to the console
                subprocess.run(finetune_command, check=True)
                
                log_step("Command finished successfully")

                # Read results from the JSON file generated by the subprocess
                # The subprocess path is determined by hydra.run.dir passed in command
                hydra_run_dir = f"{results_dir}/hydra_logs/finetuning/{run_identifier}"
                json_results_path = os.path.join(hydra_run_dir, "finetuning_results.json")
                
                log_step(f"Reading results from: {json_results_path}")
                with open(json_results_path, 'r') as f:
                    finetune_results = json.load(f)
                
                # Log results
                run_result = {
                    "model_name": model_name,
                    "task": task_name,
                    "finetuning_seed": ft_seed,
                    "training_length_param": train_length_param,
                    "finetune_token_range": f"{start_key}-{end_key}",
                    "finetune_length_min": min_len_param,
                    "finetune_length_max": max_len_param,
                    "avg_accuracy_last_10": finetune_results.get("avg_accuracy_last_10"),
                    "avg_accuracy_last_3": finetune_results.get("avg_accuracy_last_3")
                }
                all_results.append(run_result)
                
                # Save partial results
                pd.DataFrame(all_results).to_csv(results_csv_path, index=False)
                log_step(f"Saved partial results to {results_csv_path}")
                
            except subprocess.CalledProcessError as e:
                log_step(f"ERROR: Finetuning failed for {task_name} at range {start_key}-{end_key} with return code {e.returncode}.")
                if hasattr(e, 'stdout') and e.stdout:
                    log_step(f"STDOUT: {e.stdout[-500:]}") # Print last 500 chars
                if hasattr(e, 'stderr') and e.stderr:
                    log_step(f"STDERR: {e.stderr[-500:]}")
            except json.JSONDecodeError as e:
                log_step(f"ERROR: Failed to decode JSON results for {task_name}.")
                log_step(f"Error details: {e}")

    log_step("Finetuning Experiment Finished")
    if all_results:
        print("Final results:")
        final_df = pd.DataFrame(all_results)
        print(final_df)
        print(f"Results saved to {results_csv_path}")
    else:
        print("No results were generated.")

    # --- Generate Aggregated Plots ---
    aggregate_and_plot_results(results_dir)

if __name__ == "__main__":
    main()
