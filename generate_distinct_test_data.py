import numpy as np
import torch

# Cluster A
data_a = np.random.randn(100, 50).astype(np.float32)
np.save("cluster_C.npy", data_a)
print("Saved cluster_C.npy")

# Cluster B (shifted)
data_b = np.random.randn(100, 50).astype(np.float32) + 5
data_tensor_b = torch.from_numpy(data_b)
torch.save(data_tensor_b, "cluster_D.pt")
print("Saved cluster_D.pt")
