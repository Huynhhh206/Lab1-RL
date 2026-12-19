"""Các hàm trực quan hóa dùng chung."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def moving_average(values, window=10):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return values
    window = max(1, min(window, len(values)))
    return np.convolve(values, np.ones(window) / window, mode="valid")


def plot_learning_curve(returns, env_name, output_path, window=10, episode_count=None, seed=None):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    episode_numbers = np.arange(1, len(returns) + 1)
    plt.figure(figsize=(9, 5))
    plt.plot(episode_numbers, returns, alpha=0.35, label="Return mỗi episode")
    average = moving_average(returns, window)
    if len(average):
        average_episodes = np.arange(window, len(returns) + 1)
        plt.plot(average_episodes, average, linewidth=2, label=f"Trung bình trượt ({window})")
    plt.xlabel("Episode")
    plt.ylabel("Return")
    title = f"Random Agent - {env_name}"
    if episode_count is not None:
        title += f" ({episode_count} episodes"
        if seed is not None:
            title += f", seed={seed}"
        title += ")"
    plt.title(title)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Đã lưu learning curve: {output_path}")


def plot_convergence(history, title, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9, 5))
    plt.plot(np.arange(1, len(history) + 1), history)
    plt.xlabel("Iteration")
    plt.ylabel("Maximum value change")
    plt.title(title)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Đã lưu convergence curve: {output_path}")
