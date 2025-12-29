# t-SNE Visualization Project

This project provides tools and demos for performing t-SNE dimensionality reduction and visualization using `numpy`, `matplotlib`, `opentsne`, and `torch`.

## Project Setup & Sharing

This project is managed using `uv`. To share this project with others, you **do not** need to share the `.venv` directory. You only need to share the source code and the configuration files:
- `pyproject.toml`
- `uv.lock`

### Prerequisites

Ensure you have `uv` installed.
```bash
# macOS/Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### Reproducing the Environment

To set up the environment on a new machine, simply run:

```bash
uv sync
```

This command will read `uv.lock` and automatically create a virtual environment (`.venv`) with the exact same dependencies.

## Running Demos

You can run the scripts using `uv run`, which automatically uses the environment created by `uv`.

### 1. Basic Demo
Generates synthetic data and visualizes it.

```bash
uv run demo.py
```

### 2. File Loading Demo
Supports loading data from `.npy` (NumPy) or `.pt` (PyTorch) files. Can handle multiple files and automatically generates labels based on filenames.

**Usage:**
```bash
uv run demo_file.py <file_path_1> <file_path_2> ... --save_path <output_image.png>
```

**Example:**
```bash
# Assuming you have data files named cluster_A.npy and cluster_B.pt
uv run demo_file.py cluster_A.npy cluster_B.pt --save_path my_tsne_result.png
```
