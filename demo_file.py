import argparse
import os
import numpy as np
import torch
from tsne_visualizer import TSNEVisualizer

def load_data(file_path):
    """
    Load data from a file. Supports .npy and .pt files.
    
    Args:
        file_path (str): Path to the data file.
        
    Returns:
        np.ndarray: The loaded data as a numpy array.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
        
    ext = os.path.splitext(file_path)[1].lower()
    
    if ext == '.npy':
        print(f"Loading .npy file: {file_path}")
        data = np.load(file_path)
    elif ext == '.pt':
        print(f"Loading .pt file: {file_path}")
        # Load pytorch tensor
        data = torch.load(file_path, weights_only=True) # weights_only for security
        
        # Determine if it's a tensor or mapping etc.
        if isinstance(data, torch.Tensor):
            data = data.detach().cpu().numpy()
        else:
            # Maybe it is a dict with 'data' key? Or just try to convert.
            # For simplicity, let's assume if it is not a tensor, it might be a dict containing tensors.
            # But the requirement is "tensor data file". Let's stick to tensor.
            print("Loaded object is not a raw tensor. Attempting to extract tensor...")
            # If it's a dict, look for common keys
            if isinstance(data, dict):
                for key in ['data', 'features', 'embeddings', 'tensor']:
                    if key in data and isinstance(data[key], torch.Tensor):
                        print(f"Found tensor in key '{key}'")
                        data = data[key].detach().cpu().numpy()
                        break
            
            # If still not numpy array, ensure it is one
            if not isinstance(data, np.ndarray):
                 raise ValueError(f"Could not extract tensor data from {file_path}. Loaded type: {type(data)}")

    else:
        raise ValueError(f"Unsupported file extension: {ext}. Supported: .npy, .pt")
        
    return data

def main():
    parser = argparse.ArgumentParser(description="Run t-SNE on data from a file.")
    parser.add_argument("file_paths", type=str, nargs='+', help="Path to the .npy or .pt file(s) containing the data.")
    parser.add_argument("--perplexity", type=float, default=30, help="Perplexity parameter for t-SNE.")
    parser.add_argument("--save_path", type=str, default="tsne_file_result.png", help="Path to save the result plot.")
    # Removed --labels_path as we are generating labels automatically from filenames
    
    args = parser.parse_args()
    
    all_data = []
    all_labels = []

    try:
        for file_path in args.file_paths:
            print(f"Loading data from {file_path}...")
            data = load_data(file_path)
            print(f"Data Loaded from {file_path}. Shape: {data.shape}")
            
            # Ensure data is 2D (samples, features)
            if data.ndim > 2:
                 data = data.reshape(data.shape[0], -1)
            elif data.ndim == 1:
                 data = data.reshape(-1, 1)

            all_data.append(data)
            
            # Generate labels based on filename
            filename = os.path.splitext(os.path.basename(file_path))[0]
            # Create a label array for this file's data
            # using the filename as the label for all samples in this file
            labels = np.array([filename] * data.shape[0])
            all_labels.append(labels)

        # Concatenate all data and labels
        if not all_data:
            print("No data loaded.")
            return

        combined_data = np.concatenate(all_data, axis=0)
        combined_labels = np.concatenate(all_labels, axis=0)
        
        print(f"Combined Data Shape: {combined_data.shape}")
        print(f"Combined Labels Shape: {combined_labels.shape}")

        # Initialize visualizer
        visualizer = TSNEVisualizer(perplexity=args.perplexity)
        
        # Fit data
        print("Running t-SNE...")
        visualizer.fit(combined_data)
        
        # Plot
        print(f"Plotting results to {args.save_path}...")
        visualizer.plot(labels=combined_labels, save_path=args.save_path, title=f"t-SNE for Multiple Files")
        
        print("Done!")
        
    except Exception as e:
        print(f"Error: {e}")
        # traceback for debugging
        import traceback
        traceback.print_exc()
        return

if __name__ == "__main__":
    main()
