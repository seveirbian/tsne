import numpy as np
import matplotlib.pyplot as plt
from openTSNE import TSNE

class TSNEVisualizer:
    def __init__(self, n_components=2, perplexity=30, **kwargs):
        """
        Initialize the TSNEVisualizer.

        Args:
            n_components (int): Number of dimensions to embed into. Default is 2.
            perplexity (float): The perplexity is related to the number of nearest neighbors that is used in other manifold learning algorithms.
            **kwargs: Additional arguments passed to openTSNE.TSNE.
        """
        self.n_components = n_components
        self.perplexity = perplexity
        self.kwargs = kwargs
        self.embedding = None

    def fit(self, data):
        """
        Fit t-SNE to the data.

        Args:
            data (list or np.ndarray): The input data. Can be a list of vectors or a numpy array.
                                       Arbitrary shapes will be flattened.

        Returns:
            np.ndarray: The embedding of the data.
        """
        # Convert to numpy array
        data = np.array(data)

        # Flatten if necessary (keep the first dimension as batch/samples)
        if data.ndim > 2:
            print(f"Flattening data from shape {data.shape} to ({data.shape[0]}, -1)")
            data = data.reshape(data.shape[0], -1)
        elif data.ndim == 1:
            # If a single vector is passed, reshape to (1, -1) but t-SNE usually needs more than 1 sample
            # However, if it's a list of scalars, it might be (N,), which needs to be (N, 1)
            data = data.reshape(-1, 1)

        print(f"Data shape for t-SNE: {data.shape}")

        tsne = TSNE(
            n_components=self.n_components,
            perplexity=self.perplexity,
            n_jobs=-1, # Use all available cores
            **self.kwargs
        )
        
        self.embedding = tsne.fit(data)
        return self.embedding

    def plot(self, labels=None, save_path=None, title="t-SNE Visualization"):
        """
        Plot the t-SNE embedding.

        Args:
            labels (list or np.ndarray, optional): Labels for coloring the points.
            save_path (str, optional): Path to save the plot.
            title (str, optional): Title of the plot.
        """
        if self.embedding is None:
            raise ValueError("No embedding found. Please call fit() first.")

        plt.figure(figsize=(10, 8))
        
        if labels is not None:
            unique_labels = np.unique(labels)
            for label in unique_labels:
                mask = labels == label
                plt.scatter(
                    self.embedding[mask, 0], 
                    self.embedding[mask, 1], 
                    label=label, 
                    alpha=0.7
                )
            plt.legend()
        else:
            plt.scatter(self.embedding[:, 0], self.embedding[:, 1], alpha=0.7)

        plt.title(title)
        plt.xlabel("t-SNE 1")
        plt.ylabel("t-SNE 2")
        plt.grid(True, linestyle='--', alpha=0.5)

        if save_path:
            plt.savefig(save_path)
            print(f"Plot saved to {save_path}")
        
        # We don't call plt.show() here because it might block execution in some environments
        # or require a GUI backend. The user can call plt.show() if running interactively.
        plt.close()
