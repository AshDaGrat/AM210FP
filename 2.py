import time
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim

# monkey.py must define: image_matrix = <2D numpy array>
img = Image.open("monkey.png").convert("L")
image_matrix = np.array(img, dtype=float) / 255.0


# =========================
# SVD via eigen decomposition (numpy)
# =========================

def svd_via_eigendecomp(A):
    """
    Compute SVD of A using eigen decomposition of A^T A.
    Uses numpy matrix operations and eigen decomposition.
    A: (m, n)
    Returns U (m, m), Sigma (m, n), V (n, n), singular values (min(m, n),)
    """
    AtA = A.T @ A  # (n, n)

    eigvals, V = np.linalg.eigh(AtA)

    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    V = V[:, idx]

    sing_vals = np.sqrt(np.clip(eigvals, 0.0, None))

    m, n = A.shape
    min_dim = min(m, n)

    Sigma = np.zeros((m, n))
    Sigma[np.arange(min_dim), np.arange(min_dim)] = sing_vals[:min_dim]

    U = np.zeros((m, m))
    for i in range(min_dim):
        if sing_vals[i] > 1e-12:
            U[:, i] = (A @ V[:, i]) / sing_vals[i]

    return U, Sigma, V, sing_vals


def reconstruct_full(A):
    U, Sigma, V, sing_vals = svd_via_eigendecomp(A)
    recon = U @ Sigma @ V.T
    return recon, sing_vals


def reconstruct_rank_n(A, n):
    U, Sigma, V, sing_vals = svd_via_eigendecomp(A)
    m, p = Sigma.shape
    max_rank = min(m, p)
    k = min(n, max_rank)

    Sigma_k = Sigma.copy()
    if k < max_rank:
        Sigma_k[k:, :] = 0
        Sigma_k[:, k:] = 0

    recon_k = U @ Sigma_k @ V.T
    return recon_k, sing_vals


def save_grayscale_image_rescaled(A, path):
    """
    Rescales A linearly using its own min and max, then saves as 8-bit grayscale.
    """
    A = A.astype(float)
    A_min = A.min()
    A_max = A.max()
    if A_max > A_min:
        A_norm = (A - A_min) / (A_max - A_min)
    else:
        A_norm = np.zeros_like(A)
    A_uint8 = (A_norm * 255.0).astype(np.uint8)
    img = Image.fromarray(A_uint8, mode="L")
    img.save(path)


# =========================
# Linear autoencoder in PyTorch
# =========================

class LinearAutoencoder(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.encoder = nn.Linear(input_dim, hidden_dim, bias=True)
        self.decoder = nn.Linear(hidden_dim, input_dim, bias=True)

    def forward(self, x):
        h = self.encoder(x)   # linear hidden
        y = self.decoder(h)   # linear output
        return h, y


def train_autoencoder_pytorch(x_np, hidden_dim=50, epochs=2000, lr=1e-3, seed=42):
    """
    x_np: numpy array of shape (1, D)
    Returns: trained model, hidden representation, reconstruction, train_time, run_time, loss_history
    """
    torch.manual_seed(seed)

    device = torch.device("cpu")

    x = torch.from_numpy(x_np.astype(np.float32)).to(device)  # shape (1, D)

    input_dim = x.shape[1]
    model = LinearAutoencoder(input_dim, hidden_dim).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    loss_history = []

    train_start = time.perf_counter()
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        h, y = model(x)
        loss = criterion(y, x)
        loss.backward()
        optimizer.step()
        loss_history.append(loss.item())
    train_end = time.perf_counter()
    train_time = train_end - train_start

    # Forward timing
    run_start = time.perf_counter()
    model.eval()
    with torch.no_grad():
        h_final, y_final = model(x)
    run_end = time.perf_counter()
    run_time = run_end - run_start

    # Move tensors back to numpy
    h_np = h_final.detach().cpu().numpy()
    y_np = y_final.detach().cpu().numpy()

    # Save weights
    torch.save(model.state_dict(), "linear_autoencoder_pytorch.pth")
    np.save("monkey_compressed_hidden_pytorch.npy", h_np)

    return model, h_np, y_np, train_time, run_time, loss_history


# =========================
# Main script
# =========================

def main():
    # Load image from monkey.py and normalize if needed
    A = image_matrix.astype(float)
    if A.max() > 1.0:
        A = A / 255.0

    # ---------- SVD full reconstruction ----------
    svd_full_start = time.perf_counter()
    A_full, sing_vals_full = reconstruct_full(A)
    svd_full_end = time.perf_counter()
    svd_full_time = svd_full_end - svd_full_start

    save_grayscale_image_rescaled(A_full, "monkey_reconstructed_full.png")

    # ---------- SVD rank-n reconstruction ----------
    n_singular = 50
    svd_rank_start = time.perf_counter()
    A_rank_n, sing_vals_rank = reconstruct_rank_n(A, n_singular)
    svd_rank_end = time.perf_counter()
    svd_rank_time = svd_rank_end - svd_rank_start

    save_grayscale_image_rescaled(
        A_rank_n, f"monkey_reconstructed_rank_{n_singular}.png"
    )

    # ---------- PyTorch linear autoencoder on flattened image ----------
    x_np = A.reshape(1, -1)        # shape (1, D)

    model, h_np, y_np, train_time, run_time, loss_history = train_autoencoder_pytorch(
        x_np,
        hidden_dim=50,
        epochs=1000,
        lr=1e-4,
    )

    # Save reconstructed image from network with per image rescaling
    y_img = y_np.reshape(A.shape)
    save_grayscale_image_rescaled(y_img, "monkey_reconstructed_nn_pytorch.png")

    # Print timings 
    print("SVD full reconstruction time (s):", svd_full_time)
    print("SVD rank-{} reconstruction time (s): {}".format(n_singular, svd_rank_time))
    print("NN (PyTorch) training time (s):", train_time)
    print("NN (PyTorch) single forward run time (s):", run_time)


if __name__ == "__main__":
    main()