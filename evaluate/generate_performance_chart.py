import matplotlib.pyplot as plt
import numpy as np
import re
from pathlib import Path

def parse_log_file(file_path):
    """
    Parses a log file to extract accuracy at different steps.
    This is a basic parser based on the provided log file format.
    It assumes a single accuracy value for a given length.
    You might need to adapt it if your logs for different lengths are structured differently.
    """
    try:
        with open(file_path, 'r') as f:
            content = f.read()

        # Find sequence length
        length_match = re.search(r"Tokenized sequence length for OOD data: (\d+)", content)
        if not length_match:
            print(f"Warning: Could not find sequence length in {file_path}")
            return None, None

        length = int(length_match.group(1))

        # Find final accuracy after intervention
        # This looks for the last reported accuracy in the training steps
        accuracy_matches = re.findall(r"Step \d+/1000: Loss = [\d\.]+, Accuracy = ([\d\.]+)%", content)
        if not accuracy_matches:
             # Fallback to before intervention accuracy if no training steps are found
            accuracy_match = re.search(r"Performance on OOD data BEFORE intervention:.*?Accuracy: ([\d\.]+)%", content)
            if not accuracy_match:
                print(f"Warning: Could not find accuracy in {file_path}")
                return length, None
            accuracy = float(accuracy_match.group(1))
        else:
            # Use the accuracy from the last step
            accuracy = float(accuracy_matches[-1])

        return length, accuracy
    except FileNotFoundError:
        print(f"Warning: Log file not found at {file_path}")
        return None, None
    except Exception as e:
        print(f"An error occurred while parsing {file_path}: {e}")
        return None, None


def plot_performance_comparison(data, save_path="performance_comparison.png"):
    """
    Generates and saves a line plot comparing model performance.

    Args:
        data (dict): A dictionary containing performance data.
                     Example:
                     {
                         "No Intervention": {"lengths": [100, 200], "accuracies": [95, 90]},
                         "Bias Intervention": {"lengths": [100, 200], "accuracies": [97, 93]},
                         "MHA Full Intervention": {"lengths": [100, 200], "accuracies": [99, 98]}
                     }
        save_path (str): The path to save the generated plot image.
    """
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(12, 8))

    for label, values in data.items():
        # Sort data points by length for a clean plot
        if values["lengths"]:
            sorted_points = sorted(zip(values["lengths"], values["accuracies"]))
            lengths, accuracies = zip(*sorted_points)
            ax.plot(lengths, accuracies, marker='o', linestyle='-', label=label)

    ax.set_title('Model Performance on Addition Task', fontsize=16)
    ax.set_xlabel('Number of Digits', fontsize=12)
    ax.set_ylabel('Accuracy (%)', fontsize=12)
    ax.legend(title='Intervention Type', fontsize=10)
    ax.set_ylim(0, 101)
    ax.grid(True)

    # Add a note about placeholder data
    plt.figtext(0.5, 0.01, "Note: This chart uses placeholder data and needs to be updated with actual experimental results.",
                ha="center", fontsize=8, color="gray")

    plt.savefig(save_path)
    print(f"Chart saved to {save_path}")
    plt.close()

if __name__ == '__main__':

    # 2. Define placeholder data for the plot.
    #    REPLACE THESE LISTS WITH YOUR ACTUAL MEASURED DATA.
    performance_data = {
        "No Intervention": {
            "lengths": [10, 20, 50, 100, 200, 600],
            "accuracies": [100, 61, 26, 19, 14, 9]
        },
        "Bias Intervention": {
            "lengths": [10, 20, 50, 100, 200, 600],
            "accuracies": [100, 100, 85, 25, 15, 10]
        },
        "MHA Intervention": {
            # Using the parsed data point and adding placeholders for others
            "lengths": [10, 20, 50, 100, 200, 600],
            "accuracies": [100, 100, 100, 100, 100, 100]
        }
    }

    # --- Plotting ---
    plot_performance_comparison(performance_data)
