import os
import torch
import numpy as np
import pandas as pd
import networkx as nx
from typing import Tuple, List, Optional
from functools import lru_cache
from sklearn.metrics.pairwise import cosine_similarity


class Constants:
    """Constant definitions"""
    EARTH_RADIUS = 6371  # km
    HOURS_PER_DAY = 24
    SAMPLES_PER_HOUR = 12


def log_string(log, string: str) -> None:
    """Log to file and console"""
    log.write(string + '\n')
    log.flush()
    print(string)


def metric(pred: np.ndarray, label: np.ndarray) -> Tuple[float, float, float]:
    """Calculate evaluation metrics"""
    with np.errstate(divide='ignore', invalid='ignore'):
        mask = np.not_equal(label, 0)
        mask = mask.astype(np.float32)
        mask /= np.mean(mask)
        mae = np.abs(np.subtract(pred, label)).astype(np.float32)
        wape = np.divide(np.sum(mae), np.sum(label))
        wape = np.nan_to_num(wape * mask)
        rmse = np.square(mae)
        mape = np.divide(mae, label)
        mae = np.nan_to_num(mae * mask)
        mae = np.mean(mae)
        rmse = np.nan_to_num(rmse * mask)
        rmse = np.sqrt(np.mean(rmse))
        mape = np.nan_to_num(mape * mask)
        mape = np.mean(mape)
    return mae, rmse, mape


def masked_mae(preds: torch.Tensor, labels: torch.Tensor, null_val: float = np.nan) -> torch.Tensor:
    """Calculate masked MAE loss"""
    if np.isnan(null_val):
        mask = ~torch.isnan(labels)
    else:
        mask = (labels != null_val)
    mask = mask.float()
    mask /= torch.mean((mask))
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
    loss = torch.abs(preds - labels)
    loss = loss * mask
    loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
    return torch.mean(loss)


def _compute_loss(y_true: torch.Tensor, y_predicted: torch.Tensor) -> torch.Tensor:
    """Calculate loss function"""
    return masked_mae(y_predicted, y_true, 0.0)


def seq2instance(data: np.ndarray, P: int, Q: int) -> Tuple[np.ndarray, np.ndarray]:
    """Convert time series data to training instances"""
    num_step, nodes, dims = data.shape
    num_sample = num_step - P - Q + 1

    # Use stride_tricks to optimize memory usage
    x = np.lib.stride_tricks.as_strided(
        data,
        shape=(num_sample, P, nodes, dims),
        strides=(data.strides[0], data.strides[0], data.strides[1], data.strides[2])
    ).copy()

    y = np.lib.stride_tricks.as_strided(
        data[Q:],
        shape=(num_sample, P, nodes, dims),
        strides=(data.strides[0], data.strides[0], data.strides[1], data.strides[2])
    ).copy()

    return x, y


def read_meta(path: str) -> Tuple[np.ndarray, pd.DataFrame]:
    """Read metadata file"""
    meta_df = pd.read_csv(path)
    lat = meta_df['Lat'].values
    lng = meta_df['Lng'].values
    locations = np.stack([lat, lng], 0)
    return locations, meta_df


@lru_cache(maxsize=128)
def haversine_distance(pos1: Tuple[float, float], pos2: Tuple[float, float]) -> float:
    """Calculate Haversine distance between two points"""
    lat1, lon1 = pos1
    lat2, lon2 = pos2
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * Constants.EARTH_RADIUS * np.arcsin(np.sqrt(a))


def construct_adj(data: np.ndarray, num_node: int) -> np.ndarray:
    """Construct adjacency matrix"""
    chunk_size = Constants.HOURS_PER_DAY * Constants.SAMPLES_PER_HOUR
    data_mean = np.mean([data[i:i + chunk_size] for i in range(0, data.shape[0], chunk_size)], axis=0)
    data_mean = data_mean.squeeze().T
    tem_matrix = cosine_similarity(data_mean, data_mean)
    tem_matrix = np.exp((tem_matrix - tem_matrix.mean()) / tem_matrix.std())
    return tem_matrix


def build_road_network(locations: np.ndarray, meta_df: Optional[pd.DataFrame] = None) -> Tuple[nx.DiGraph, np.ndarray]:
    """Build road network topology"""
    G = nx.DiGraph()

    if meta_df is not None and 'ID2' in meta_df.columns:
        sorted_indices = np.argsort(meta_df['ID2'].values)
    else:
        sorted_indices = np.argsort(locations[0])

    for i in range(locations.shape[1]):
        G.add_node(i, position=(locations[0, i], locations[1, i]))

    nodes_ordered = sorted_indices.tolist()
    for i in range(len(nodes_ordered) - 1):
        node1, node2 = nodes_ordered[i], nodes_ordered[i + 1]
        pos1 = (locations[0, node1], locations[1, node1])
        pos2 = (locations[0, node2], locations[1, node2])
        dist = haversine_distance(pos1, pos2)
        G.add_edge(node1, node2, weight=dist)

    return G, sorted_indices


def segment_road_network(sorted_indices: np.ndarray, num_segments: int) -> List[np.ndarray]:
    """Segment road network into a specified number of continuous road segments"""
    n = len(sorted_indices)
    segment_size = n // num_segments
    remainder = n % num_segments

    segments = []
    start_idx = 0

    for i in range(num_segments):
        seg_size = segment_size + (1 if i < remainder else 0)
        end_idx = min(start_idx + seg_size, n)
        segments.append(sorted_indices[start_idx:end_idx])
        start_idx = end_idx

    return segments


def roadNetworkPartition(locations: np.ndarray, times: int,
                         meta_df: Optional[pd.DataFrame] = None) -> Tuple[List[np.ndarray], int]:
    """Partition data points based on road network topology"""
    _, sorted_indices = build_road_network(locations, meta_df)
    num_segments = 2 ** times
    segments = segment_road_network(sorted_indices, num_segments)
    parts = [np.array(seg, dtype=int) for seg in segments]
    mxlen = max(len(seg) for seg in segments)
    return parts, mxlen


def reorderData(parts_idx: List[np.ndarray], mxlen: int,
                adj: np.ndarray, sps: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reorder data"""
    ori_parts_idx = np.array([], dtype=int)
    reo_parts_idx = np.array([], dtype=int)
    reo_all_idx = np.array([], dtype=int)

    for i, part_idx in enumerate(parts_idx):
        part_dist = adj[part_idx, :].copy()
        part_dist[:, part_idx] = 0

        if sps - part_idx.shape[0] > 0:
            local_part_idx = STAN(part_dist, sps - part_idx.shape[0])
            auged_part_idx = np.concatenate([part_idx, local_part_idx], 0)
        else:
            auged_part_idx = part_idx

        reo_parts_idx = np.concatenate([reo_parts_idx, np.arange(part_idx.shape[0]) + sps * i])
        ori_parts_idx = np.concatenate([ori_parts_idx, part_idx])
        reo_all_idx = np.concatenate([reo_all_idx, auged_part_idx])

    return ori_parts_idx, reo_parts_idx, reo_all_idx


import numpy as np


def STAN(dist_matrix: np.ndarray, auglen: int, exclude_diagonal: bool = False) -> np.ndarray:
    """
    Improved version: Supports 2D distance matrices of arbitrary shapes, efficiently selects the `auglen` most similar nodes.

    Parameters:
    - dist_matrix: Distance matrix (2D array), where larger values indicate higher similarity.
    - auglen: Number of nodes to select.
    - exclude_diagonal: Whether to exclude diagonal elements (only effective for square matrices).

    Returns:
    - NumPy array containing the indices of the `auglen` most similar nodes.
    """
    # Input check
    if dist_matrix.ndim != 2:
        raise ValueError("dist_matrix should be a 2D matrix")
    n_rows, n_cols = dist_matrix.shape

    # Handle diagonal exclusion (only for square matrices)
    if exclude_diagonal:
        if n_rows != n_cols:
            raise ValueError("exclude_diagonal is only effective for square matrices")
        mask = ~np.eye(n_rows, dtype=bool)
        candidates = dist_matrix[mask]
        rows, cols = np.where(mask)
    else:
        candidates = dist_matrix.ravel()
        cols = np.tile(np.arange(n_cols), n_rows)  # Generate corresponding column indices

    # Return empty if no valid candidates
    if len(candidates) == 0:
        return np.array([], dtype=int)

    # Sort by similarity in descending order (performance optimization)
    topk = min(auglen, len(candidates))
    partitioned_indices = np.argpartition(-candidates, topk - 1)[:topk]
    sorted_subindices = np.argsort(-candidates[partitioned_indices])
    selected_cols = cols[partitioned_indices[sorted_subindices]]

    # Deduplicate and preserve order
    seen = set()
    augidx = []
    for col in selected_cols:
        if col not in seen:
            seen.add(col)
            augidx.append(col)
        if len(augidx) == auglen:
            break

    return np.array(augidx, dtype=int)


def loadData(filepath: str, metapath: str, P: int, Q: int, train_ratio: float,
             test_ratio: float, adjpath: str, recurtimes: int, tod: int,
             dow: int, sps: int, log) -> Tuple:
    """Load and process data"""
    # Input validation
    if not os.path.exists(filepath) or not os.path.exists(metapath):
        raise FileNotFoundError("Data file not found")
    if not 0 <= train_ratio + test_ratio <= 1:
        raise ValueError("Invalid training/test ratio")

    # Load data
    Traffic = np.load(filepath)['data'][..., :1]
    locations, meta_df = read_meta(metapath)
    num_step = Traffic.shape[0]

    # Create time encoding
    TE = np.zeros([num_step, 2])
    TE[:, 0] = np.array([i % tod for i in range(num_step)])
    TE[:, 1] = np.array([(i // tod) % dow for i in range(num_step)])
    TE_tile = np.repeat(np.expand_dims(TE, 1), Traffic.shape[1], 1)

    log_string(log, f'Data shape: {Traffic.shape}')
    log_string(log, f'Locations shape: {locations.shape}')

    # Split dataset
    train_steps = round(train_ratio * num_step)
    test_steps = round(test_ratio * num_step)
    val_steps = num_step - train_steps - test_steps

    trainData = Traffic[: train_steps]
    valData = Traffic[train_steps: train_steps + val_steps]
    testData = Traffic[-test_steps:]

    trainTE = TE_tile[: train_steps]
    valTE = TE_tile[train_steps: train_steps + val_steps]
    testTE = TE_tile[-test_steps:]

    # Process adjacency matrix
    if os.path.exists(adjpath):
        adj = np.load(adjpath)
    else:
        adj = construct_adj(trainData, locations.shape[1])
        np.save(adjpath, adj)

    # Road network partitioning
    parts_idx, mxlen = roadNetworkPartition(locations, recurtimes, meta_df)
    print(f"Recursion times (recurtimes): {recurtimes}")
    print(f"Number of partitions: {2**recurtimes}")
    print(f"Number of nodes in each partition: {[len(part) for part in parts_idx]}")
    ori_parts_idx, reo_parts_idx, reo_all_idx = reorderData(parts_idx, mxlen, adj, sps)

    # Create sequence instances
    trainX, trainY = seq2instance(trainData, P, Q)
    valX, valY = seq2instance(valData, P, Q)
    testX, testY = seq2instance(testData, P, Q)

    trainXTE, trainYTE = seq2instance(trainTE, P, Q)
    valXTE, valYTE = seq2instance(valTE, P, Q)
    testXTE, testYTE = seq2instance(testTE, P, Q)

    # Calculate statistics
    mean, std = np.mean(trainX), np.std(trainX)

    # Log dataset information
    log_string(log, f'Training set shape: {trainY.shape}')
    log_string(log, f'Validation set shape: {valY.shape}')
    log_string(log, f'Test set shape: {testY.shape}')
    log_string(log, f'Mean: {mean} & Standard deviation: {std}')

    return (trainX, trainY, trainXTE, trainYTE, valX, valY, valXTE, valYTE,
            testX, testY, testXTE, testYTE, mean, std,
            ori_parts_idx, reo_parts_idx, reo_all_idx)