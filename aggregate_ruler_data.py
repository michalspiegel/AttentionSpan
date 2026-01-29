import os
import json
from pathlib import Path

def aggregate_data():
    # Base path containing the length folders
    base_path = Path("/nlp/projekty/aver/xspiege1/algorithmic_reasoning/ruler/scripts/benchmark_root/llama-3.2-1B-Instruct/synthetic")
    
    # Dictionary to hold aggregated data: {task_name: [list of json lines]}
    aggregated_tasks = {}
    
    # 1. Iterate over length folders
    print(f"Scanning {base_path}...")
    
    if not base_path.exists():
        print(f"Error: Path {base_path} does not exist.")
        return

    # Sort folders to process in some order (numerical if possible, but string sort is fine for now)
    length_folders = sorted([p for p in base_path.iterdir() if p.is_dir()])
    
    for length_folder in length_folders:
        length_name = length_folder.name
        data_path = length_folder / "data"
        
        if not data_path.exists():
            print(f"Skipping {length_name}: no 'data' folder found.")
            continue
            
        print(f"Processing length: {length_name}")
        
        # 2. Iterate over task folders inside data
        task_folders = [p for p in data_path.iterdir() if p.is_dir()]
        
        for task_folder in task_folders:
            task_name = task_folder.name
            validation_file = task_folder / "validation.jsonl"
            
            if not validation_file.exists():
                # print(f"  Skipping task {task_name}: no validation.jsonl found.")
                continue
                
            # Read the file
            with open(validation_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                
            if task_name not in aggregated_tasks:
                aggregated_tasks[task_name] = []
            
            # Optionally add metadata about which length it came from? 
            # The prompt asks to "join them into 1 single jsonl", implying simple concatenation.
            # But usually for RULER/NIAH it helps to know the length to distinguish samples.
            # However, sticking to strict instructions: "join them into 1 single jsonl"
            aggregated_tasks[task_name].extend(lines)
            
            print(f"  Loaded {len(lines)} samples for {task_name}")

    # 3. Write output files
    output_dir = Path("aggregated_ruler_data")
    output_dir.mkdir(exist_ok=True)
    
    print("\nWriting output files...")
    for task_name, lines in aggregated_tasks.items():
        output_file = output_dir / f"{task_name}.jsonl"
        with open(output_file, 'w', encoding='utf-8') as f:
            f.writelines(lines)
        print(f"Written {len(lines)} samples to {output_file}")

if __name__ == "__main__":
    aggregate_data()
