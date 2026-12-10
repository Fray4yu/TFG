import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------
# Hiperparámetros por defecto de cada arquitectura
# ----------------------------------------------------------------------------
CONFIG = {
    "tcn": dict(window=16, hidden=32, n_blocks=3, kernel=3, dropout=0.1),
    "gnn": dict(window=1, hidden=32, n_layers=2, dropout=0.1, k_neighbors=5),
    "gnn_tcn": dict(window=16, hidden=16, n_blocks=3, kernel=3, n_layers=2,
                    dropout=0.1, k_neighbors=5),
}


# ----------------------------------------------------------------------------
# Bloques básicos
# ----------------------------------------------------------------------------
class CausalConv1d(nn.Module):
    """Convolución dilatada causal (no mira al futuro)."""

    def __init__(self, c_in, c_out, kernel, dilation):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(c_in, c_out, kernel, dilation=dilation)

    def forward(self, x):                       # (B, C, T)
        return self.conv(F.pad(x, (self.pad, 0)))


class TemporalBlock(nn.Module):
    def __init__(self, c_in, c_out, kernel, dilation, dropout):
        super().__init__()
        self.conv1 = CausalConv1d(c_in, c_out, kernel, dilation)
        self.conv2 = CausalConv1d(c_out, c_out, kernel, dilation)
        self.drop = nn.Dropout(dropout)
        self.res = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        h = self.drop(F.relu(self.conv1(x)))
        h = self.drop(F.relu(self.conv2(h)))
        return F.relu(h + self.res(x))


def tcn_stack(c_in, hidden, n_blocks, kernel, dropout):
    """Pila de bloques TCN con dilataciones 1, 2, 4, ..."""
    return nn.Sequential(*[
        TemporalBlock(c_in if i == 0 else hidden, hidden, kernel, 2 ** i, dropout)
        for i in range(n_blocks)
    ])


class GraphConv(nn.Module):
    """GCN denso: H' = A_hat @ H @ W"""

    def __init__(self, c_in, c_out):
        super().__init__()
        self.lin = nn.Linear(c_in, c_out)

    def forward(self, x, A_hat):                # x: (B, N, C)
        return torch.einsum("nm,bmc->bnc", A_hat, self.lin(x))


def readout(h):
    """Pooling sobre nodos: media y máximo concatenados. (B, N, C) -> (B, 2C)"""
    return torch.cat([h.mean(1), h.max(1).values], dim=-1)


# ----------------------------------------------------------------------------
# Redes completas. Entrada: x de forma (B, L, N) = (batch, ventana, features)
# ----------------------------------------------------------------------------
class TCNNet(nn.Module):
    """TCN: las features son canales y la convolución va a lo largo del tiempo."""

    def __init__(self, n_features, hidden, n_blocks, kernel, dropout, **_):
        super().__init__()
        self.tcn = tcn_stack(n_features, hidden, n_blocks, kernel, dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.tcn(x.transpose(1, 2))         # (B, hidden, L)
        return self.head(h[:, :, -1]).squeeze(-1)


class GNNNet(nn.Module):
    """GNN: cada feature es un nodo; su vector de nodo es su ventana temporal."""

    def __init__(self, window, hidden, n_layers, dropout, A_hat, **_):
        super().__init__()
        self.register_buffer("A_hat", A_hat)
        self.inp = nn.Linear(window, hidden)
        self.gcn = nn.ModuleList([GraphConv(hidden, hidden) for _ in range(n_layers)])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * hidden, 1)

    def forward(self, x):
        h = F.relu(self.inp(x.transpose(1, 2)))  # (B, N, hidden)
        for g in self.gcn:
            h = self.drop(h + F.relu(g(h, self.A_hat)))
        return self.head(readout(h)).squeeze(-1)


class GNNTCNNet(nn.Module):
    """TCN por nodo (temporal, pesos compartidos) -> GNN entre nodos (espacial)."""

    def __init__(self, hidden, n_blocks, kernel, n_layers, dropout, A_hat, **_):
        super().__init__()
        self.register_buffer("A_hat", A_hat)
        self.tcn = tcn_stack(1, hidden, n_blocks, kernel, dropout)
        self.gcn = nn.ModuleList([GraphConv(hidden, hidden) for _ in range(n_layers)])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * hidden, 1)

    def forward(self, x):
        B, L, N = x.shape
        z = x.permute(0, 2, 1).reshape(B * N, 1, L)
        h = self.tcn(z)[:, :, -1].reshape(B, N, -1)   # (B, N, hidden)
        for g in self.gcn:
            h = self.drop(h + F.relu(g(h, self.A_hat)))
        return self.head(readout(h)).squeeze(-1)


# ----------------------------------------------------------------------------
# FUNCIÓN QUE DEFINE LA COMPOSICIÓN DE LOS MODELOS
# ----------------------------------------------------------------------------
def build_network(kind, n_features, A_hat=None, **cfg):
    """Devuelve la red `kind` ('tcn', 'gnn' o 'gnn_tcn') ya construida."""
    nets = {"tcn": TCNNet, "gnn": GNNNet, "gnn_tcn": GNNTCNNet}
    if kind not in nets:
        raise ValueError(f"Arquitectura '{kind}' no válida. Opciones: {list(nets)}")
    return nets[kind](n_features=n_features, A_hat=A_hat, **cfg)


def build_adjacency(X, k):
    """Grafo kNN por |correlación| entre features (nodos), normalizado."""
    corr = np.abs(np.nan_to_num(np.corrcoef(X, rowvar=False)))
    np.fill_diagonal(corr, 0)
    n = corr.shape[0]
    k = min(k, n - 1)
    nbrs = np.argsort(-corr, axis=1)[:, :k]
    A = np.zeros_like(corr)
    A[np.repeat(np.arange(n), k), nbrs.ravel()] = 1
    A = np.maximum(A, A.T) + np.eye(n)           # simétrica + self-loops
    d = A.sum(1) ** -0.5
    return torch.tensor(d[:, None] * A * d[None, :], dtype=torch.float32)


# ----------------------------------------------------------------------------
# Wrappers estilo sklearn
# ----------------------------------------------------------------------------
def _segment_starts(y):
    """Índice de inicio del rodamiento al que pertenece cada muestra."""
    n = len(y)
    is_break = np.zeros(n, dtype=bool)
    is_break[0] = True
    is_break[1:] = np.diff(y) > 0                # la RUL sube -> otro rodamiento
    return np.maximum.accumulate(np.where(is_break, np.arange(n), 0))


def _window_index(seg_start, window, device):
    """Índices (n, window) de cada ventana; se repite la 1ª muestra si falta pasado."""
    idx = np.arange(len(seg_start))[:, None] + np.arange(-window + 1, 1)[None, :]
    idx = np.maximum(idx, seg_start[:, None])
    return torch.as_tensor(idx, dtype=torch.long, device=device)


class _TorchRegressor:
    kind = None

    def __init__(self, seed=0, epochs=50, batch_size=128, lr=1e-3,
                 weight_decay=1e-4, device=None, **overrides):
        self.seed, self.epochs, self.batch_size = seed, epochs, batch_size
        self.lr, self.weight_decay = lr, weight_decay
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.cfg = {**CONFIG[self.kind], **overrides}

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        torch.backends.cudnn.deterministic = True

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32).ravel()
        dev, L = self.device, self.cfg["window"]

        A_hat = None
        if self.kind in ("gnn", "gnn_tcn"):
            A_hat = build_adjacency(X, self.cfg["k_neighbors"])
        self.net = build_network(self.kind, X.shape[1], A_hat=A_hat, **self.cfg).to(dev)

        self.y_mean, self.y_std = float(y.mean()), float(y.std() + 1e-8)
        Xt = torch.as_tensor(X, device=dev)
        yt = torch.as_tensor((y - self.y_mean) / self.y_std, device=dev)
        idx = _window_index(_segment_starts(y), L, dev)

        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr,
                               weight_decay=self.weight_decay)
        loss_fn = nn.MSELoss()
        gen = torch.Generator().manual_seed(self.seed)
        n = len(y)

        for _ in range(self.epochs):
            self.net.train()
            perm = torch.randperm(n, generator=gen).to(dev)
            for i in range(0, n, self.batch_size):
                b = perm[i:i + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(self.net(Xt[idx[b]]), yt[b])
                loss.backward()
                opt.step()
        return self

    @torch.no_grad()
    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        dev, L = self.device, self.cfg["window"]
        Xt = torch.as_tensor(X, device=dev)
        idx = _window_index(np.zeros(len(X), dtype=int), L, dev)  # un solo rodamiento
        self.net.eval()
        out = [self.net(Xt[idx[i:i + 512]]) for i in range(0, len(X), 512)]
        return torch.cat(out).cpu().numpy() * self.y_std + self.y_mean


# Una clase por arquitectura: así type(est).__name__ distingue los ficheros de salida
class TCNRegressor(_TorchRegressor):
    kind = "tcn"


class GNNRegressor(_TorchRegressor):
    kind = "gnn"


class GNNTCNRegressor(_TorchRegressor):
    kind = "gnn_tcn"
