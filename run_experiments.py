import subprocess
import os
import sys
import matplotlib.pyplot as plt
import pandas as pd

def run_experiment(downsample, upsample, loss):
    cmd = [
        sys.executable, "train.py",
        "--downsample", downsample,
        "--upsample", upsample,
        "--loss", loss,
        "--epochs", "1"
    ]
    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

def plot_comparisons():
    results_dir = 'results'
    files = [f for f in os.listdir(results_dir) if f.endswith('.csv')]
    
    plt.figure(figsize=(12, 5))
    
    # Plot Val Dice
    plt.subplot(1, 2, 1)
    for file in files:
        df = pd.read_csv(os.path.join(results_dir, file))
        name = file.replace('.csv', '')
        plt.plot(df['epoch'], df['val_dice'], label=name)
    plt.title('Validation Dice Score')
    plt.xlabel('Epoch')
    plt.ylabel('Dice Score')
    plt.legend()
    plt.grid(True)
    
    # Plot Val Loss
    plt.subplot(1, 2, 2)
    for file in files:
        df = pd.read_csv(os.path.join(results_dir, file))
        name = file.replace('.csv', '')
        plt.plot(df['epoch'], df['val_loss'], label=name)
    plt.title('Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('results/comparison_plot.png')
    print("Saved comparison plot to results/comparison_plot.png")

def main():
    experiments = [
        ("maxpool", "transpose", "bce"),
        ("maxpool", "transpose", "dice"),
        ("strided_conv", "transpose", "bce"),
        ("strided_conv", "upsampling", "dice")
    ]
    
    for ds, us, loss in experiments:
        run_experiment(ds, us, loss)
        
    plot_comparisons()

if __name__ == "__main__":
    main()
