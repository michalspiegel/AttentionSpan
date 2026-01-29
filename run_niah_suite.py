import os
os.environ['MKL_THREADING_LAYER'] = 'GNU'
os.environ['TRITON_CACHE_DIR'] = '/var/tmp/xspiege1' 
import sys
import subprocess
import pandas as pd
import hydra
from omegaconf import DictConfig, OmegaConf
import glob
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from hydra.core.hydra_config import HydraConfig

def log_step(message):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}")
    sys.stdout.flush()

def aggregate_and_plot_results(results_dir, train_min=None, train_max=None):
    log_step("Aggregating results and generating combined plots...")
    
    # Iterate over task directories
    # Structure: results_dir / task_name / ...
    # We look for csv files recursively or just in immediate subdirs if we structured it well
    
    csv_files = glob.glob(os.path.join(results_dir, "*", "*interpolation_extrapolation_results.csv"))
    if not csv_files:
        log_step("No results CSVs found.")
        return

    try:
        plt.figure(figsize=(16, 10))
        
        # We want to enable semantic coloring: Color by Task, Style by Stage (Pre/Post)
        # But if we have 10 tasks, it might be busy.
        
        tasks = set()
        dfs = []
        
        for f in csv_files: 
            basename = os.path.basename(f)
            # Expected format: {task_name}_{stage}_interpolation_extrapolation_results.csv
            if "_pre_finetune_" in basename:
                stage = "Pre-Finetune"
                task = basename.replace("_pre_finetune_interpolation_extrapolation_results.csv", "")
            elif "_post_finetune_" in basename:
                stage = "Post-Finetune"
                task = basename.replace("_post_finetune_interpolation_extrapolation_results.csv", "")
            else:
                continue
                
            tasks.add(task)
            df = pd.read_csv(f)
            df['Task'] = task
            df['Stage'] = stage
            dfs.append(df)
            
        if not dfs:
            return
            
        full_df = pd.concat(dfs, ignore_index=True)
        
        # Plot
        # Hue = Task, Style = Stage
        sns.lineplot(
            data=full_df, 
            x="token_length", 
            y="accuracy", 
            hue="Task", 
            style="Stage", 
            markers=True, 
            dashes={"Pre-Finetune": (2, 2), "Post-Finetune": ""},
            linewidth=2
        )
        
        plt.title("Aggregated Performance: NIAH Tasks")
        plt.xlabel("Sequence Length")
        plt.ylabel("Accuracy")
        plt.grid(True, which="both", ls="--", alpha=0.5)
        plt.ylim(-0.05, 1.05)
        
        # Plot training bounds if provided
        if train_min is not None and train_max is not None:
             try:
                 t_min = int(train_min)
                 t_max = int(train_max)
                 plt.axvline(x=t_min, color='orange', linestyle=':', linewidth=2, label=f'Train Min ({t_min})')
                 plt.axvline(x=t_max, color='orange', linestyle=':', linewidth=2, label=f'Train Max ({t_max})')
                 plt.axvspan(t_min, t_max, color='orange', alpha=0.1, label='Finetuning Range')
             except:
                 pass

        plt.legend(bbox_to_anchor=(1.01, 1), loc='upper left')
        plt.tight_layout()
        
        out_path = os.path.join(results_dir, "aggregated_niah_results.png")
        plt.savefig(out_path, dpi=150)
        log_step(f"Saved aggregated plot to {out_path}")
        plt.close()
        
        # Also save a table
        summary = full_df.groupby(['Task', 'Stage', 'token_length'])['accuracy'].mean().reset_index()
        summary.to_csv(os.path.join(results_dir, "aggregated_niah_summary.csv"), index=False)
        
    except Exception as e:
        log_step(f"Aggregation failed: {e}")
        import traceback
        traceback.print_exc()

@hydra.main(config_path="configs", config_name="niah_experiment_config", version_base="1.2")
def main(cfg: DictConfig):
    log_step("Starting NIAH Suite")
    
    # Create base output directory explicitly so we can pass abs paths
    # Hydra creates one for this script, we can use it
    base_dir = os.path.abspath(HydraConfig.get().run.dir if HydraConfig.initialized() else os.getcwd())
    log_step(f"Output directory: {base_dir}")
    
    tasks_dir = cfg.tasks_dir
    tasks = cfg.tasks
    
    for task_file in tasks:
        task_name = task_file.replace(".jsonl", "")
        log_step(f"--- Processing {task_name} ---")
        
        task_data_path = os.path.join(tasks_dir, task_file)
        if not os.path.exists(task_data_path):
            log_step(f"File not found: {task_data_path}. Skipping.")
            continue
            
        # Define output dir for this task
        task_out_dir = os.path.join(base_dir, task_name)
        
        cmd = [
            "accelerate", "launch", "finetune_niah_single.py",
            f"hydra.run.dir={task_out_dir}",
            f"data.path={task_data_path}",
            f"finetuning.train_min_len={cfg.training.min_len}",
            f"finetuning.train_max_len={cfg.training.max_len}",
            f"finetuning.num_steps={cfg.training.steps}",
            f"finetuning.learning_rate={cfg.training.learning_rate}"
        ]
        
        if cfg.source_dir:
            # Look for checkpoint for this task if structure matches? 
            # Or just ignore if source_dir is broad.
            # Assuming Finetuning from base Llama unless specified.
            pass
            
        log_step(f"Running: {' '.join(cmd)}")
        
        try:
            subprocess.run(cmd, check=True)
            log_step(f"Finished {task_name}")
        except subprocess.CalledProcessError as e:
            log_step(f"Failed {task_name}: {e}")
            
    # Aggregate
    aggregate_and_plot_results(base_dir, cfg.training.min_len, cfg.training.max_len)

if __name__ == "__main__":
    main()
