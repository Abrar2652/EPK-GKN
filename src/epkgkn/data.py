from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from .core import GraphRecord


TU_DATASETS = [
    "BZR", "MUTAG", "NCI1", "PTC_MR", "DD", "ENZYMES", "PROTEINS",
    "COLLAB", "IMDB-BINARY", "IMDB-MULTI", "REDDIT-BINARY", "REDDIT-MULTI-5K",
]


@dataclass
class DatasetBundle:
    name: str
    records: List[GraphRecord]
    pyg_data: List[object]
    y: torch.Tensor
    task_type: str  # multiclass | binary | multilabel | regression
    metric: str
    output_dim: int
    fixed_split: Optional[Dict[str, np.ndarray]] = None


def _require_pyg():
    try:
        import torch_geometric  # noqa
    except Exception as e:
        raise ImportError(
            "torch-geometric is required for real benchmark datasets. Run ./bootstrap_env.sh first."
        ) from e


def _ensure_float_x(data_list: List[object], dataset_name: str) -> None:
    # TU social datasets follow the paper's stated evidence protocol.
    if dataset_name in {"COLLAB", "IMDB-BINARY", "IMDB-MULTI"}:
        max_deg = 0
        for d in data_list:
            deg = torch.bincount(d.edge_index[0], minlength=d.num_nodes)
            max_deg = max(max_deg, int(deg.max()) if deg.numel() else 0)
        dim = max_deg + 1
        for d in data_list:
            deg = torch.bincount(d.edge_index[0], minlength=d.num_nodes).clamp_max(max_deg)
            d.x = F.one_hot(deg.long(), num_classes=dim).float()
        return
    if dataset_name in {"REDDIT-BINARY", "REDDIT-MULTI-5K"}:
        for d in data_list:
            deg = torch.bincount(d.edge_index[0], minlength=d.num_nodes).float()[:, None]
            d.x = deg / deg.norm(p=2).clamp_min(1.0)
        return

    # Molecular/bioinformatics TU: use provided attrs/labels if available.
    for d in data_list:
        if getattr(d, "x", None) is None:
            deg = torch.bincount(d.edge_index[0], minlength=d.num_nodes).float()[:, None]
            d.x = deg / max(float(deg.max()) if deg.numel() else 1.0, 1.0)
        else:
            d.x = d.x.float()


def _ogb_atom_onehot(x: torch.Tensor) -> torch.Tensor:
    """Deterministic one-hot expansion of OGB molecular categorical atom features."""
    try:
        from ogb.utils.features import get_atom_feature_dims
        dims = get_atom_feature_dims()
        if x.shape[1] == len(dims):
            cols = [F.one_hot(x[:, i].long().clamp_min(0), num_classes=int(dims[i])).float() for i in range(len(dims))]
            return torch.cat(cols, dim=1)
    except Exception:
        pass
    x = x.float()
    denom = x.abs().amax(dim=0, keepdim=True).clamp_min(1.0)
    return x / denom


def _records_from_pyg(data_list: List[object], prefix: str) -> List[GraphRecord]:
    records: List[GraphRecord] = []
    for i, d in enumerate(data_list):
        y = d.y.detach().cpu()
        records.append(GraphRecord(
            edge_index=d.edge_index.detach().cpu().long(),
            x=d.x.detach().cpu().float(),
            y=y,
            graph_id=f"{prefix}:{i}",
            num_nodes=int(d.num_nodes),
        ))
    return records


def load_dataset(name: str, root: str | Path = "data") -> DatasetBundle:
    _require_pyg()
    root = Path(root)
    if name in TU_DATASETS:
        from torch_geometric.datasets import TUDataset
        # use_node_attr=True retains continuous attrs when the dataset provides them; PyG also includes labels in x.
        ds = TUDataset(str(root / "TU"), name=name, use_node_attr=True)
        data_list = [ds[i].clone() for i in range(len(ds))]
        _ensure_float_x(data_list, name)
        y = torch.tensor([int(d.y.view(-1)[0]) for d in data_list], dtype=torch.long)
        output_dim = int(y.max().item()) + 1
        return DatasetBundle(
            name=name, records=_records_from_pyg(data_list, name), pyg_data=data_list, y=y,
            task_type="multiclass", metric="accuracy", output_dim=output_dim,
        )

    if name in {"ogbg-molhiv", "ogbg-molpcba"}:
        from ogb.graphproppred import PygGraphPropPredDataset
        ds = PygGraphPropPredDataset(name=name, root=str(root / "OGB"))
        data_list = [ds[i].clone() for i in range(len(ds))]
        for d in data_list:
            d.x = _ogb_atom_onehot(d.x)
        split = ds.get_idx_split()
        fixed = {k: np.asarray(v.cpu() if torch.is_tensor(v) else v, dtype=int) for k, v in split.items()}
        if "valid" in fixed:
            fixed["val"] = fixed.pop("valid")
        y = torch.cat([d.y.reshape(1, -1) for d in data_list], dim=0).float()
        if name == "ogbg-molhiv":
            return DatasetBundle(name, _records_from_pyg(data_list, name), data_list, y,
                                 "binary", "rocauc", 1, fixed)
        return DatasetBundle(name, _records_from_pyg(data_list, name), data_list, y,
                             "multilabel", "ap", int(y.shape[1]), fixed)


    if name == "ZINC":
        from torch_geometric.datasets import ZINC
        all_data: List[object] = []
        split_idx: Dict[str, np.ndarray] = {}
        offset = 0
        for split_name, key in [("train", "train"), ("val", "val"), ("test", "test")]:
            ds = ZINC(str(root / "ZINC"), subset=True, split=split_name)
            items = [ds[i].clone() for i in range(len(ds))]
            # Standard ZINC atom types are integer categorical node labels.  Use a fixed
            # 28-way one-hot representation, consistent across train/val/test splits.
            for d in items:
                if d.x is None:
                    raise RuntimeError("ZINC graph has no node features")
                xi = d.x.view(-1).long().clamp(min=0, max=27)
                d.x = F.one_hot(xi, num_classes=28).float()
            all_data.extend(items)
            split_idx[key] = np.arange(offset, offset + len(items), dtype=int)
            offset += len(items)
        y = torch.cat([d.y.reshape(1, -1) for d in all_data], dim=0).float()
        return DatasetBundle(name, _records_from_pyg(all_data, name), all_data, y,
                             "regression", "mae", int(y.shape[1]), split_idx)

    if name in {"Peptides-func", "Peptides-struct"}:
        from torch_geometric.datasets import LRGBDataset
        all_data: List[object] = []
        split_idx: Dict[str, np.ndarray] = {}
        offset = 0
        for split_name, key in [("train", "train"), ("val", "val"), ("test", "test")]:
            ds = LRGBDataset(str(root / "LRGB"), name=name, split=split_name)
            items = [ds[i].clone() for i in range(len(ds))]
            for d in items:
                # Peptides node features follow OGB-style categorical atom features.
                # Expand them to deterministic one-hot evidence when the 9-field schema is detected.
                if d.x is not None and d.x.ndim == 2 and d.x.shape[1] == 9:
                    d.x = _ogb_atom_onehot(d.x.long())
                else:
                    d.x = d.x.float()
            all_data.extend(items)
            split_idx[key] = np.arange(offset, offset + len(items), dtype=int)
            offset += len(items)
        y = torch.cat([d.y.reshape(1, -1) for d in all_data], dim=0).float()
        if name == "Peptides-func":
            return DatasetBundle(name, _records_from_pyg(all_data, name), all_data, y,
                                 "multilabel", "ap", int(y.shape[1]), split_idx)
        return DatasetBundle(name, _records_from_pyg(all_data, name), all_data, y,
                             "regression", "mae", int(y.shape[1]), split_idx)

    raise ValueError(f"Unknown dataset: {name}")


def get_split(bundle: DatasetBundle, fold: int = 0, seed: int = 0) -> Dict[str, np.ndarray]:
    if bundle.fixed_split is not None:
        return bundle.fixed_split

    y = bundle.y.detach().cpu().numpy().reshape(-1)
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=0)
    outer = list(skf.split(np.zeros(len(y)), y))[fold]
    trainval_idx, test_idx = outer
    y_tv = y[trainval_idx]
    # Internal validation split prevents choosing epochs on the test fold.
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=seed)
    tr_local, va_local = next(sss.split(np.zeros(len(trainval_idx)), y_tv))
    return {
        "train": trainval_idx[tr_local],
        "val": trainval_idx[va_local],
        "test": test_idx,
    }


def pyg_subset(bundle: DatasetBundle, indices: Sequence[int]):
    return [bundle.pyg_data[int(i)] for i in indices]


def _laplacian_pe_for_graph(data, k: int) -> torch.Tensor:
    """Compute k non-trivial normalized-Laplacian eigenvectors, deterministically sign-fixed."""
    if k <= 0:
        return torch.zeros((int(data.num_nodes), 0), dtype=torch.float32)
    import scipy.sparse as sp
    from scipy.sparse.csgraph import laplacian
    from scipy.sparse.linalg import eigsh
    n = int(data.num_nodes)
    if n <= 1:
        return torch.zeros((n, k), dtype=torch.float32)
    ei = data.edge_index.detach().cpu().long().numpy()
    if ei.size == 0:
        return torch.zeros((n, k), dtype=torch.float32)
    a = sp.coo_matrix((np.ones(ei.shape[1], dtype=np.float64), (ei[0], ei[1])), shape=(n, n)).tocsr()
    a = a.maximum(a.T)
    L = laplacian(a, normed=True)
    want = min(k + 1, n)
    try:
        if n <= 12 or want >= n:
            vals, vecs = np.linalg.eigh(L.toarray())
            order = np.argsort(vals)
            vecs = vecs[:, order]
        else:
            vals, vecs = eigsh(L.astype(np.float64), k=want, which='SM', tol=1e-3,
                               v0=np.linspace(1.0, 2.0, n, dtype=np.float64))
            order = np.argsort(vals)
            vecs = vecs[:, order]
    except Exception:
        vals, vecs = np.linalg.eigh(L.toarray())
        vecs = vecs[:, np.argsort(vals)]
    # Drop one trivial eigenvector and pad if the graph is too small.
    pe = vecs[:, 1:1+k] if vecs.shape[1] > 1 else np.zeros((n, 0), dtype=np.float64)
    if pe.shape[1] < k:
        pe = np.pad(pe, ((0, 0), (0, k-pe.shape[1])))
    # Eigenvector sign is arbitrary; fix each coordinate by its largest-magnitude entry.
    for j in range(pe.shape[1]):
        col = pe[:, j]
        if col.size:
            i = int(np.argmax(np.abs(col)))
            if col[i] < 0:
                pe[:, j] *= -1
    return torch.from_numpy(pe.astype(np.float32, copy=False))


def add_cached_laplacian_pe(
    bundle: DatasetBundle, cache_root: str | Path, k: int, force_rebuild: bool = False
) -> tuple[float, bool, int]:
    """Append cached Laplacian PE to PyG node features for the GraphGPS comparator.

    Returns (elapsed_seconds, cache_hit, cache_bytes).  ``force_rebuild`` is used by
    the efficiency suite so GraphGPS preprocessing cost is measured rather than hidden
    behind a cache produced by earlier experiments.
    """
    import time
    if k <= 0:
        return (0.0, True, 0)
    t0 = time.perf_counter()
    cache_root = Path(cache_root); cache_root.mkdir(parents=True, exist_ok=True)
    safe = bundle.name.replace('/', '_')
    path = cache_root / f'{safe}_lap{k}.pt'
    lock_path = path.with_suffix('.pt.lock')
    payload = None; cache_hit = False
    lock_f = open(lock_path, 'a+')
    try:
        try:
            import fcntl; fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        except Exception:
            pass
        if force_rebuild and path.exists():
            path.unlink()
        if path.exists():
            payload = torch.load(path, map_location='cpu'); cache_hit = True
        else:
            payload = [_laplacian_pe_for_graph(d, k) for d in bundle.pyg_data]
            torch.save(payload, path); cache_hit = False
    finally:
        try:
            import fcntl; fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
        except Exception:
            pass
        lock_f.close()
    if len(payload) != len(bundle.pyg_data):
        raise RuntimeError(f'LapPE cache length mismatch for {bundle.name}')
    for d, pe in zip(bundle.pyg_data, payload):
        # Avoid accidental double-appending within a process.
        if not getattr(d, '_epk_lappe_added', False):
            d.x = torch.cat([d.x.float(), pe.float()], dim=1)
            d._epk_lappe_added = True
    return (time.perf_counter() - t0, cache_hit, int(path.stat().st_size) if path.exists() else 0)
