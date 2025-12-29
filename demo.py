import numpy as np
import os
from tsne_visualizer import TSNEVisualizer

def main():
    print("Generating random high-dimensional data...")
    # Generate synthetic data: 3 clusters
    n_samples = 300
    
    # Cluster 1: centered at 0, shape (100, 10, 10) -> flattened to 100
    data1 = np.random.randn(100, 10, 10, 10, 10) 
    labels1 = np.zeros(100)

    # Cluster 2: centered at 3, shape (100, 10, 10)
    data2 = np.random.randn(100, 10, 10, 10, 10) + 3
    labels2 = np.ones(100)

    # Cluster 3: centered at -3, shape (100, 10, 10)
    data3 = np.random.randn(100, 10, 10, 10, 10) - 3
    labels3 = np.ones(100) * 2

    # Combine data
    data = np.concatenate([data1, data2, data3], axis=0)
    labels = np.concatenate([labels1, labels2, labels3], axis=0)

    print(f"Original data shape: {data.shape}")

    # Initialize visualizer
    visualizer = TSNEVisualizer(perplexity=20)

    # Fit data
    print("Running t-SNE...")
    visualizer.fit(data)

    # Plot
    save_path = "tsne_demo_result.png"
    print(f"Plotting results to {save_path}...")
    visualizer.plot(labels=labels, save_path=save_path, title="Demo t-SNE with 3 Clusters")

    print("Done!")

if __name__ == "__main__":
    main()
