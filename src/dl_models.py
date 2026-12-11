"""Modelos de Deep Learning (PyTorch) y ensamble híbrido para recomendación.

Arquitecturas:
1. NeuMFRecommender: Neural Matrix Factorization (GMF + MLP + sesgos usuario/ítem).
2. ContentHybridRecommender: Red neuronal híbrida que fusiona embeddings colaborativos
   con embeddings semánticos de películas (mitiga cold-start de ítems y cola larga).
3. HybridEnsembleRecommender: Combinación convexa entre mejor clásico y mejor DL,
   calibrada exclusivamente en validación.

Todos exponen `.fit(train, val)` y `.predict(df)` con salida acotada en [0.5, 5.0]
y serialización portable (pesos en CPU) para entrenar en GPU (Colab) e inferir en CPU.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .models import _clip


def _get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _seed_torch(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class NeuMFNet(nn.Module):
    """Neural Matrix Factorization (GMF + MLP + sesgos explícitos)."""

    def __init__(
        self,
        n_users: int,
        n_items: int,
        emb_dim: int = 32,
        mlp_dims: tuple[int, ...] = (64, 32),
        dropout: float = 0.15,
        mu: float = 3.5,
    ):
        super().__init__()
        self.register_buffer("mu", torch.tensor(float(mu), dtype=torch.float32))
        # Índice 0 reservado para cold-start (padding_idx=0 -> vector nulo)
        self.u_bias = nn.Embedding(n_users + 1, 1, padding_idx=0)
        self.i_bias = nn.Embedding(n_items + 1, 1, padding_idx=0)
        self.u_gmf = nn.Embedding(n_users + 1, emb_dim, padding_idx=0)
        self.i_gmf = nn.Embedding(n_items + 1, emb_dim, padding_idx=0)
        self.u_mlp = nn.Embedding(n_users + 1, emb_dim, padding_idx=0)
        self.i_mlp = nn.Embedding(n_items + 1, emb_dim, padding_idx=0)

        layers: list[nn.Module] = []
        in_dim = emb_dim * 2
        for h in mlp_dims:
            layers.extend(
                [nn.Linear(in_dim, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(dropout)]
            )
            in_dim = h
        self.mlp = nn.Sequential(*layers)
        self.head = nn.Linear(emb_dim + in_dim, 1)
        self._init_weights()

    def _init_weights(self) -> None:
        for emb in (self.u_gmf, self.i_gmf, self.u_mlp, self.i_mlp):
            nn.init.normal_(emb.weight, std=0.05)
            with torch.no_grad():
                emb.weight[0].zero_()
        for b in (self.u_bias, self.i_bias):
            nn.init.zeros_(b.weight)

    def forward(self, u: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
        gmf = self.u_gmf(u) * self.i_gmf(i)
        mlp_in = torch.cat([self.u_mlp(u), self.i_mlp(i)], dim=-1)
        mlp_out = self.mlp(mlp_in)
        inter = self.head(torch.cat([gmf, mlp_out], dim=-1)).squeeze(-1)
        bias = self.u_bias(u).squeeze(-1) + self.i_bias(i).squeeze(-1)
        return self.mu + bias + inter


class ContentHybridNet(nn.Module):
    """Red híbrida: embeddings colaborativos + proyección de embeddings semánticos."""

    def __init__(
        self,
        n_users: int,
        n_items: int,
        content_matrix: np.ndarray,
        emb_dim: int = 32,
        content_proj_dim: int = 32,
        mlp_dims: tuple[int, ...] = (64, 32),
        dropout: float = 0.2,
        mu: float = 3.5,
    ):
        super().__init__()
        self.register_buffer("mu", torch.tensor(float(mu), dtype=torch.float32))
        self.u_bias = nn.Embedding(n_users + 1, 1, padding_idx=0)
        self.i_bias = nn.Embedding(n_items + 1, 1, padding_idx=0)
        self.u_emb = nn.Embedding(n_users + 1, emb_dim, padding_idx=0)
        self.i_emb = nn.Embedding(n_items + 1, emb_dim, padding_idx=0)

        # Matriz de embeddings de contenido (fila 0 = vector cero para ítems desconocidos)
        content_dim = content_matrix.shape[1]
        padded = np.vstack([np.zeros((1, content_dim), dtype=np.float32), content_matrix])
        self.content_emb = nn.Embedding.from_pretrained(
            torch.from_numpy(padded), freeze=True, padding_idx=0
        )
        self.content_proj = nn.Sequential(
            nn.Linear(content_dim, content_proj_dim),
            nn.LayerNorm(content_proj_dim),
            nn.ReLU(),
        )
        self.u_content_proj = nn.Linear(emb_dim, content_proj_dim)

        layers: list[nn.Module] = []
        in_dim = emb_dim * 2 + content_proj_dim
        for h in mlp_dims:
            layers.extend(
                [nn.Linear(in_dim, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(dropout)]
            )
            in_dim = h
        self.mlp = nn.Sequential(*layers)
        self.head = nn.Linear(emb_dim + content_proj_dim + in_dim, 1)
        self._init_weights()

    def _init_weights(self) -> None:
        for emb in (self.u_emb, self.i_emb):
            nn.init.normal_(emb.weight, std=0.05)
            with torch.no_grad():
                emb.weight[0].zero_()
        for b in (self.u_bias, self.i_bias):
            nn.init.zeros_(b.weight)

    def forward(
        self, u: torch.Tensor, i_collab: torch.Tensor, i_content: torch.Tensor
    ) -> torch.Tensor:
        ue = self.u_emb(u)
        ie = self.i_emb(i_collab)
        ce = self.content_proj(self.content_emb(i_content))
        gmf_collab = ue * ie
        gmf_content = self.u_content_proj(ue) * ce
        mlp_out = self.mlp(torch.cat([ue, ie, ce], dim=-1))
        inter = self.head(torch.cat([gmf_collab, gmf_content, mlp_out], dim=-1)).squeeze(-1)
        bias = self.u_bias(u).squeeze(-1) + self.i_bias(i_collab).squeeze(-1)
        return self.mu + bias + inter


class _BaseTorchRecommender:
    """Base portable (entrena en GPU/CPU, guarda estado en CPU, predice por lotes)."""

    def __init__(
        self,
        batch_size: int = 4096,
        epochs: int = 15,
        lr: float = 0.002,
        weight_decay: float = 1e-4,
        patience: int = 3,
        seed: int = 42,
    ):
        self.batch_size = batch_size
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.patience = patience
        self.seed = seed
        self.history: list[dict] = []
        self.best_epoch: int = 0
        self.state_dict_: dict | None = None
        self.users_: pd.Index | None = None
        self.items_: pd.Index | None = None
        self.mu_: float = 3.5

    def _encode_ids(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        u = self.users_.get_indexer(df.userId) + 1
        i = self.items_.get_indexer(df.movieId) + 1
        return u.astype(np.int64), i.astype(np.int64)

    def _build_net(self) -> nn.Module:
        raise NotImplementedError

    def _make_tensors(self, df: pd.DataFrame, with_target: bool = False):
        raise NotImplementedError

    def _forward_batch(self, net: nn.Module, batch: tuple, device: torch.device):
        raise NotImplementedError

    def fit(self, train: pd.DataFrame, val: pd.DataFrame | None = None):
        _seed_torch(self.seed)
        device = _get_device()
        self.users_ = pd.Index(np.sort(train.userId.unique()))
        self.items_ = pd.Index(np.sort(train.movieId.unique()))
        self.mu_ = float(train.rating.mean())

        net = self._build_net().to(device)
        opt = torch.optim.AdamW(
            net.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(self.epochs, 1))
        loss_fn = nn.MSELoss()

        tr_ds = TensorDataset(*self._make_tensors(train, with_target=True))
        gen = torch.Generator().manual_seed(self.seed)
        tr_loader = DataLoader(
            tr_ds, batch_size=self.batch_size, shuffle=True, generator=gen
        )

        val_loader = None
        if val is not None and len(val) > 0:
            val_ds = TensorDataset(*self._make_tensors(val, with_target=True))
            val_loader = DataLoader(val_ds, batch_size=self.batch_size * 2, shuffle=False)

        best_val = float("inf")
        best_state = None
        no_improve = 0
        self.history = []

        for ep in range(1, self.epochs + 1):
            net.train()
            tr_sq_err, tr_n = 0.0, 0
            for batch in tr_loader:
                y = batch[-1].to(device)
                opt.zero_grad(set_to_none=True)
                pred = self._forward_batch(net, batch[:-1], device)
                loss = loss_fn(pred, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                tr_sq_err += float(((pred.detach() - y) ** 2).sum().item())
                tr_n += len(y)
            sched.step()
            tr_rmse = float(np.sqrt(tr_sq_err / max(tr_n, 1)))

            val_rmse = float("nan")
            if val_loader is not None:
                net.eval()
                va_sq_err, va_n = 0.0, 0
                with torch.no_grad():
                    for batch in val_loader:
                        y = batch[-1].to(device)
                        pred = torch.clamp(self._forward_batch(net, batch[:-1], device), 0.5, 5.0)
                        va_sq_err += float(((pred - y) ** 2).sum().item())
                        va_n += len(y)
                val_rmse = float(np.sqrt(va_sq_err / max(va_n, 1)))

            self.history.append({"epoch": ep, "train_rmse": round(tr_rmse, 5), "val_rmse": round(val_rmse, 5)})

            if val_loader is not None:
                if val_rmse < best_val - 1e-4:
                    best_val = val_rmse
                    self.best_epoch = ep
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= self.patience:
                        break
            else:
                self.best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        self.state_dict_ = best_state or {
            k: v.detach().cpu().clone() for k, v in net.state_dict().items()
        }
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if len(df) == 0:
            return np.array([], dtype=np.float32)
        device = _get_device()
        net = self._build_net().to(device)
        net.load_state_dict(self.state_dict_)
        net.eval()

        ds = TensorDataset(*self._make_tensors(df, with_target=False))
        loader = DataLoader(ds, batch_size=self.batch_size * 4, shuffle=False)
        preds = []
        with torch.no_grad():
            for batch in loader:
                p = self._forward_batch(net, batch, device)
                preds.append(p.detach().cpu().numpy())
        return _clip(np.concatenate(preds, axis=0))


class NeuMFRecommender(_BaseTorchRecommender):
    """Wrapper de Neural Matrix Factorization compatible con `ranking_eval` y `final_eval`."""

    def __init__(
        self,
        emb_dim: int = 32,
        mlp_dims: tuple[int, ...] = (64, 32),
        dropout: float = 0.15,
        batch_size: int = 4096,
        epochs: int = 15,
        lr: float = 0.002,
        weight_decay: float = 1e-4,
        patience: int = 3,
        seed: int = 42,
    ):
        super().__init__(batch_size, epochs, lr, weight_decay, patience, seed)
        self.emb_dim = emb_dim
        self.mlp_dims = tuple(mlp_dims)
        self.dropout = dropout

    def _build_net(self) -> nn.Module:
        return NeuMFNet(
            len(self.users_),
            len(self.items_),
            self.emb_dim,
            self.mlp_dims,
            self.dropout,
            self.mu_,
        )

    def _make_tensors(self, df: pd.DataFrame, with_target: bool = False):
        u, i = self._encode_ids(df)
        tensors = [torch.from_numpy(u), torch.from_numpy(i)]
        if with_target:
            tensors.append(torch.from_numpy(df.rating.to_numpy(dtype=np.float32)))
        return tensors

    def _forward_batch(self, net: nn.Module, batch: tuple, device: torch.device):
        return net(batch[0].to(device), batch[1].to(device))


class ContentHybridRecommender(_BaseTorchRecommender):
    """Wrapper de red neuronal híbrida (colaborativo + embeddings semánticos de películas)."""

    def __init__(
        self,
        movie_ids: np.ndarray,
        movie_embeddings: np.ndarray,
        emb_dim: int = 32,
        content_proj_dim: int = 32,
        mlp_dims: tuple[int, ...] = (64, 32),
        dropout: float = 0.2,
        batch_size: int = 4096,
        epochs: int = 15,
        lr: float = 0.002,
        weight_decay: float = 1e-4,
        patience: int = 3,
        seed: int = 42,
    ):
        super().__init__(batch_size, epochs, lr, weight_decay, patience, seed)
        self.content_items_ = pd.Index(np.asarray(movie_ids, dtype=np.int64))
        self.content_matrix_ = np.asarray(movie_embeddings, dtype=np.float32)
        self.emb_dim = emb_dim
        self.content_proj_dim = content_proj_dim
        self.mlp_dims = tuple(mlp_dims)
        self.dropout = dropout

    def _build_net(self) -> nn.Module:
        return ContentHybridNet(
            len(self.users_),
            len(self.items_),
            self.content_matrix_,
            self.emb_dim,
            self.content_proj_dim,
            self.mlp_dims,
            self.dropout,
            self.mu_,
        )

    def _make_tensors(self, df: pd.DataFrame, with_target: bool = False):
        u, i_collab = self._encode_ids(df)
        i_content = (self.content_items_.get_indexer(df.movieId) + 1).astype(np.int64)
        tensors = [
            torch.from_numpy(u),
            torch.from_numpy(i_collab),
            torch.from_numpy(i_content),
        ]
        if with_target:
            tensors.append(torch.from_numpy(df.rating.to_numpy(dtype=np.float32)))
        return tensors

    def _forward_batch(self, net: nn.Module, batch: tuple, device: torch.device):
        return net(batch[0].to(device), batch[1].to(device), batch[2].to(device))


class HybridEnsembleRecommender:
    """Ensamble ponderado (mejor clásico + mejor Deep Learning), peso alpha fijado en val."""

    def __init__(self, model_a, model_b, alpha: float = 0.5, name_a: str = "item_knn", name_b: str = "dl"):
        self.model_a = model_a
        self.model_b = model_b
        self.alpha = float(alpha)
        self.name_a = name_a
        self.name_b = name_b

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        pa = np.asarray(self.model_a.predict(df), dtype=np.float64)
        pb = np.asarray(self.model_b.predict(df), dtype=np.float64)
        return _clip(self.alpha * pa + (1.0 - self.alpha) * pb)
