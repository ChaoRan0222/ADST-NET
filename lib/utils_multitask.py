import os
import torch
import numpy as np
import pandas as pd
import networkx as nx
from typing import Tuple, List, Optional
from functools import lru_cache
from sklearn.metrics.pairwise import cosine_similarity

# Global log object, set in main
log = None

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


def metric(pred: np.ndarray, label: np.ndarray, task_idx: int = None) -> Tuple[float, float, float]:
    """Calculate evaluation metrics, supports multi-task
    
    Args:
        pred: Predicted values [samples, time_steps, nodes, features]
        label: True values [samples, time_steps, nodes, features]
        task_idx: Specify the task index to evaluate, None means calculate the average of all features
    
    Returns:
        mae, rmse, mape: Evaluation metrics
    """
    # If task index is specified, only evaluate that task
    if task_idx is not None:
        pred = pred[..., task_idx:task_idx+1]
        label = label[..., task_idx:task_idx+1]
    
    with np.errstate(divide='ignore', invalid='ignore'):
        mask = np.not_equal(label, 0)
        mask = mask.astype(np.float32)
        mask /= np.mean(mask)
        mae = np.abs(np.subtract(pred, label)).astype(np.float32)
        wape = np.divide(np.sum(mae), np.sum(label)) # WAPE (Weighted Absolute Percentage Error) might be intended here, or it's an intermediate step for MAE if mask is applied later. Given the context of MAE, RMSE, MAPE, this seems like an unmasked WAPE or a part of masked MAE calculation.
        wape = np.nan_to_num(wape * mask) # This line seems to apply the mask to WAPE, but WAPE is not returned.
        rmse = np.square(mae)
        mape = np.divide(mae, label)
        mae = np.nan_to_num(mae * mask) # Masked MAE calculation
        mae = np.mean(mae)
        rmse = np.nan_to_num(rmse * mask) # Masked RMSE calculation
        rmse = np.sqrt(np.mean(rmse))
        mape = np.nan_to_num(mape * mask) # Masked MAPE calculation
        mape = np.mean(mape)
    return mae, rmse, mape


def masked_mae(preds: torch.Tensor, labels: torch.Tensor, null_val: float = np.nan) -> torch.Tensor:
    """Calculate MAE loss with mask"""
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


def _compute_loss(y_true: torch.Tensor, y_predicted: torch.Tensor, task_weights: torch.Tensor = None) -> torch.Tensor:
    """Calculate multi-task loss function using fixed task weights
    
    Args:
        y_true: True values [B, T, N, F], F is the number of features
        y_predicted: Predicted values [B, T, N, F]
        task_weights: Weights for each task [F], if None, uses preset fixed weights
        
    Returns:
        Weighted total loss
    """
    # Check if input dimensions match
    assert y_true.shape == y_predicted.shape, f"True values and predicted values dimensions must match, but got: y_true {y_true.shape}, y_predicted {y_predicted.shape}"
    
    # Get feature dimension
    num_features = y_true.shape[-1]
    
    # Calculate loss for each task
    task_losses = []
    for i in range(num_features):
        # Extract true and predicted values for the current task
        task_true = y_true[..., i]
        task_pred = y_predicted[..., i]
        # Calculate loss for this task
        task_loss = masked_mae(task_pred, task_true, 0.0)
        task_losses.append(task_loss)
    
    # Convert losses to tensor
    task_losses_tensor = torch.stack(task_losses)
    
    if task_weights is None and num_features > 1:
        # Use equal weights if not specified
        task_weights = torch.ones(num_features, device=y_true.device) / num_features
    
    # Calculate weighted total loss
    total_loss = torch.sum(task_weights * task_losses_tensor)
    
    return total_loss


def seq2instance(data: np.ndarray, P: int, Q: int) -> Tuple[np.ndarray, np.ndarray]:
    """Convert time series data into training instances"""
    num_step, nodes, dims = data.shape
    num_sample = num_step - P - Q + 1

    # Use stride_tricks to optimize memory usage
    x = np.lib.stride_tricks.as_strided(
        data,
        shape=(num_sample, P, nodes, dims),
        strides=(data.strides[0], data.strides[0], data.strides[1], data.strides[2])
    ).copy()

    # y should start after P, and its length is Q. The current y seems to be predicting the input sequence P itself, shifted by Q.
    # A more typical setup for seq2seq forecasting would be:
    # y_data = data[P:num_step-Q+1] or data[P+Q-1:] depending on the exact definition of Q
    # For predicting Q steps ahead after P input steps, y should be data[P:P+Q] for the first sample.
    # The current implementation of y is unusual for a P->Q prediction task if P is input length and Q is output length.
    # It seems to be creating sequences of length P, starting from index Q in the original data.
    # If P is input length and Q is output length, then y should probably be:
    # y = np.lib.stride_tricks.as_strided(
    #     data[P:], # Start y data after the first P observations used for x
    #     shape=(num_sample, Q, nodes, dims), # y has Q time steps
    #     strides=(data.strides[0], data.strides[0], data.strides[1], data.strides[2])
    # ).copy()
    # However, the current code uses P for the length of y as well, and starts y from index Q of the original data.
    # Let's stick to the direct translation of the provided logic for y:
    y = np.lib.stride_tricks.as_strided(
        data[Q:], # Original code uses data[P:] but the comment for Q (output_len) and P (input_len) in main file suggests data[P:] for x and data[P:P+Q] for y.
                  # Given the shape is (num_sample, P, ...), it seems to be taking P steps for y starting from index Q of original data.
                  # If Q is output length, this is not standard.
                  # If Q is a shift/offset for starting y, and P is the length of y, it's different.
                  # Let's assume the code `data[Q:]` and `shape=(num_sample, P, ...)` is intentional as written.
        shape=(num_sample, P, nodes, dims), # This implies the target sequence length is also P, not Q.
        strides=(data.strides[0], data.strides[0], data.strides[1], data.strides[2])
    ).copy()
    # A common alternative for P input steps and Q output steps:
    # y = np.array([data[i+P : i+P+Q] for i in range(num_sample)])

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
    tem_matrix = cosine_similarity(data_mean, data_mean) # Temporal similarity matrix
    tem_matrix = np.exp((tem_matrix - tem_matrix.mean()) / tem_matrix.std()) # Normalized similarity
    return tem_matrix


def build_road_network(locations: np.ndarray, meta_df: Optional[pd.DataFrame] = None) -> Tuple[nx.DiGraph, np.ndarray]:
    """Build road network topology"""
    G = nx.DiGraph()

    if meta_df is not None and 'ID2' in meta_df.columns: # Assuming 'ID2' is a sortable identifier for nodes
        sorted_indices = np.argsort(meta_df['ID2'].values)
    else:
        # Fallback: sort by latitude if 'ID2' is not available or meta_df is None
        sorted_indices = np.argsort(locations[0]) 

    for i in range(locations.shape[1]): # Add nodes
        G.add_node(i, position=(locations[0, i], locations[1, i]))

    nodes_ordered = sorted_indices.tolist() # Connect nodes sequentially based on sorted order
    for i in range(len(nodes_ordered) - 1):
        node1, node2 = nodes_ordered[i], nodes_ordered[i + 1]
        pos1 = (locations[0, node1], locations[1, node1])
        pos2 = (locations[0, node2], locations[1, node2])
        dist = haversine_distance(pos1, pos2)
        G.add_edge(node1, node2, weight=dist) # Add directed edge with distance as weight

    return G, sorted_indices


def segment_road_network(sorted_indices: np.ndarray, num_segments: int) -> List[np.ndarray]:
    """Segment the road network into a specified number of continuous road sections"""
    n = len(sorted_indices)
    segment_size = n // num_segments
    remainder = n % num_segments

    segments = []
    start_idx = 0

    for i in range(num_segments):
        seg_size = segment_size + (1 if i < remainder else 0) # Distribute remainder
        end_idx = min(start_idx + seg_size, n)
        segments.append(sorted_indices[start_idx:end_idx])
        start_idx = end_idx

    return segments


def roadNetworkPartition(locations: np.ndarray, times: int,
                         meta_df: Optional[pd.DataFrame] = None) -> Tuple[List[np.ndarray], int]:
    """Partition data points based on road network topology"""
    _, sorted_indices = build_road_network(locations, meta_df)
    num_segments = 2 ** times # Number of segments based on recursion depth
    segments = segment_road_network(sorted_indices, num_segments)
    parts = [np.array(seg, dtype=int) for seg in segments] # Convert segments to numpy arrays
    mxlen = max(len(seg) for seg in segments) # Maximum length of a segment
    return parts, mxlen


def reorderData(parts_idx: List[np.ndarray], mxlen: int, # mxlen is not used in this function
                adj: np.ndarray, sps: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reorder data""" # (Specifically, reorder node indices for patching)
    ori_parts_idx = np.array([], dtype=int) # Original indices of nodes within their primary partitions
    reo_parts_idx = np.array([], dtype=int) # Reordered local indices within each augmented patch
    reo_all_idx = np.array([], dtype=int)   # Reordered global indices for all augmented patches

    for i, part_idx in enumerate(parts_idx): # For each primary partition
        part_dist = adj[part_idx, :].copy() # Distances from nodes in this partition to all other nodes
        part_dist[:, part_idx] = 0 # Set distances within the partition to 0 (or -infinity for similarity if STAN expects higher is better)

        if sps - part_idx.shape[0] > 0: # If spatial patch size (sps) is larger than current partition
            # Find additional nodes to augment the patch
            local_part_idx = STAN(part_dist, sps - part_idx.shape[0]) 
            auged_part_idx = np.concatenate([part_idx, local_part_idx], 0) # Augmented patch indices
        else:
            # If partition is already large enough or larger, take the first 'sps' nodes (or all if smaller, though STAN handles this)
            # The current else implies using part_idx as is, which might be truncated later if it's larger than sps.
            # However, the STAN call is only if (sps - part_idx.shape[0] > 0).
            # If part_idx.shape[0] >= sps, auged_part_idx will just be part_idx.
            # It might be intended to truncate part_idx to sps if it's larger.
            auged_part_idx = part_idx[:sps] if part_idx.shape[0] > sps else part_idx


        # reo_parts_idx: local indices (0 to N-1) for the original nodes in part_idx within the final sps-sized patch
        reo_parts_idx = np.concatenate([reo_parts_idx, np.arange(part_idx.shape[0]) + sps * i]) # These are not local indices from 0 to N-1 for *each* patch, but rather global indices into a conceptual flattened list of patches.
                                                                                              # For example, for patch `i`, original nodes from `part_idx` will have local indices from `sps*i` to `sps*i + len(part_idx) - 1`. This might be for indexing into a larger tensor.
                                                                                              # A more typical reo_parts_idx would be `np.arange(part_idx.shape[0])` if it's truly local indices within the patch.
        ori_parts_idx = np.concatenate([ori_parts_idx, part_idx]) # Concatenate all original partition indices
        reo_all_idx = np.concatenate([reo_all_idx, auged_part_idx]) # Concatenate all augmented patch indices (global node IDs)

    return ori_parts_idx, reo_parts_idx, reo_all_idx


def STAN(dist_matrix: np.ndarray, auglen: int, exclude_diagonal: bool = False) -> np.ndarray:
    """
    Improved version: Supports arbitrary shaped 2D distance matrices, efficiently selects the `auglen` most similar nodes.

    Parameters:
    - dist_matrix: Distance matrix (2D array), higher values mean higher similarity.
    - auglen: Number of nodes to select.
    - exclude_diagonal: Whether to exclude diagonal elements (only effective for square matrices).

    Returns:
    - NumPy array containing `auglen` most similar node indices.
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
        # Need to map indices from flattened masked array back to original column indices
        original_indices_map = np.arange(n_rows * n_cols).reshape(n_rows, n_cols)
        flat_indices_after_mask = original_indices_map[mask]
        cols_map = flat_indices_after_mask % n_cols # Get column indices for the candidates
    else:
        candidates = dist_matrix.ravel()
        cols_map = np.tile(np.arange(n_cols), n_rows)  # Corresponding column indices

    # Return empty if no valid candidates
    if len(candidates) == 0:
        return np.array([], dtype=int)

    # Sort by similarity in descending order (performance optimization)
    # Using argpartition to find top-k efficiently
    topk = min(auglen, len(candidates))
    if topk == 0: # if auglen is 0 or no candidates
        return np.array([], dtype=int)
        
    partitioned_indices = np.argpartition(-candidates, topk - 1)[:topk] # Indices into 'candidates' array
    # Sort only the top-k elements
    sorted_subindices_within_topk = np.argsort(-candidates[partitioned_indices])
    # Get the actual indices from 'candidates' that correspond to the sorted top-k
    selected_candidate_indices = partitioned_indices[sorted_subindices_within_topk]
    # Map these candidate indices back to original column indices
    selected_cols = cols_map[selected_candidate_indices]


    # Deduplicate while preserving order
    seen = set()
    augidx = []
    for col in selected_cols:
        if col not in seen:
            seen.add(col)
            augidx.append(col)
        if len(augidx) == auglen: # Stop once we have enough unique nodes
            break

    return np.array(augidx, dtype=int)


def loadData(flow_filepath: str, speed_filepath: str = None, metapath: str = None, P: int = 12, Q: int = 12, 
             train_ratio: float = 0.6, test_ratio: float = 0.2, adjpath: str = None, 
             recurtimes: int = 8, tod: int = 96, dow: int = 7, sps: int = 2, log = None, 
             multi_task: bool = True) -> Tuple:
    """Load and process data, supports single-task or multi-task mode
    
    Args:
        flow_filepath: Flow data file path
        speed_filepath: Speed data file path, None means single-task mode
        metapath: Metadata file path
        P: Input sequence length
        Q: Output sequence length
        train_ratio: Training set ratio
        test_ratio: Test set ratio
        adjpath: Adjacency matrix file path
        recurtimes: Recursion times (for road network partitioning)
        tod: Number of time periods in a day (time of day)
        dow: Number of days in a week (day of week)
        sps: Spatial patch size
        log: Log object
        multi_task: Whether to enable multi-task mode
        
    Returns:
        Tuple of data and metadata
    """
    # Input validation
    if not os.path.exists(flow_filepath):
        raise FileNotFoundError(f"Flow data file does not exist: {flow_filepath}")
    
    if multi_task:
        if speed_filepath is None:
            raise ValueError("Speed data file path is required in multi-task mode")
        if not os.path.exists(speed_filepath):
            raise FileNotFoundError(f"Speed data file does not exist: {speed_filepath}")
    
    if metapath and not os.path.exists(metapath): # Check metapath only if provided
        raise FileNotFoundError(f"Metadata file does not exist: {metapath}")
    
    if not 0 <= train_ratio + test_ratio <= 1: # Ensure ratios are valid
        raise ValueError("Invalid train/test ratio")

    # Load data
    # Load flow data as an array with dimensions [time_steps, num_nodes, 1]
    Flow_Traffic = np.load(flow_filepath)['data'][..., :1]  # Flow data
    
    if multi_task:
        # Multi-task mode: load speed data
        Speed_Traffic = np.load(speed_filepath)['data'][..., :1]  # Speed data
        # Concatenate into data with two feature channels: [time_steps, num_nodes, 2]
        Traffic = np.concatenate([Flow_Traffic, Speed_Traffic], axis=-1)
        feature_dim = 2
    else:
        # Single-task mode: use only flow data
        Traffic = Flow_Traffic
        feature_dim = 1
    
    if log:
        log_string(log, f'Using {"multi-task" if multi_task else "single-task"} mode')
        log_string(log, f'Feature dimension: {feature_dim} ({", ".join(["flow"] + (["speed"] if multi_task else []))})')
    
    locations = None
    meta_df = None
    if metapath:
        locations, meta_df = read_meta(metapath)
    else:
        # If metadata is not provided, create simple location data (assuming nodes are on a straight line)
        nodes = Traffic.shape[1]
        lat = np.linspace(0, 1, nodes) # Placeholder latitudes
        lng = np.zeros(nodes)          # Placeholder longitudes
        locations = np.stack([lat, lng], 0)
    
    num_step = Traffic.shape[0]

    # Create time embeddings
    TE = np.zeros([num_step, 2]) # Time Embedding
    TE[:, 0] = np.array([i % tod for i in range(num_step)]) # Time of day
    TE[:, 1] = np.array([(i // tod) % dow for i in range(num_step)]) # Day of week
    TE_tile = np.repeat(np.expand_dims(TE, 1), Traffic.shape[1], 1) # Tile for each node

    if log:
        log_string(log, f'Data shape: {Traffic.shape}')
        log_string(log, f'Location shape: {locations.shape}')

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
    if adjpath and os.path.exists(adjpath):
        adj = np.load(adjpath)
    else:
        # Construct adjacency matrix using flow data (or first feature if multi-task)
        adj_data_source = trainData[..., 0:1] # Use flow data for adj construction
        adj = construct_adj(adj_data_source, locations.shape[1])
        if adjpath: # Save adjacency matrix only if adjpath was provided
            os.makedirs(os.path.dirname(adjpath), exist_ok=True) # Ensure directory exists
            np.save(adjpath, adj)

    # Road network partitioning
    parts_idx, mxlen = roadNetworkPartition(locations, recurtimes, meta_df)
    if log:
        log_string(log, f"Recursion times (recurtimes): {recurtimes}")
        log_string(log, f"Number of partitions: {2**recurtimes}")
        log_string(log, f"Number of nodes in each partition: {[len(part) for part in parts_idx]}")
    
    ori_parts_idx, reo_parts_idx, reo_all_idx = reorderData(parts_idx, mxlen, adj, sps)

    # Create sequence instances
    trainX, trainY = seq2instance(trainData, P, Q)
    valX, valY = seq2instance(valData, P, Q)
    testX, testY = seq2instance(testData, P, Q)

    trainXTE, trainYTE = seq2instance(trainTE, P, Q)
    valXTE, valYTE = seq2instance(valTE, P, Q)
    testXTE, testYTE = seq2instance(testTE, P, Q)

    # Calculate statistics for normalization
    if feature_dim == 1:
        # Single-task mode
        mean = np.mean(trainX)
        std = np.std(trainX)
        # Ensure mean and std have correct dimensions for broadcasting
        mean = np.array([mean]).reshape(1, 1, 1, 1)  # [1, 1, 1, 1]
        std = np.array([std]).reshape(1, 1, 1, 1)    # [1, 1, 1, 1]
        if log:
            log_string(log, f'Flow mean: {mean[0, 0, 0, 0]:.4f} & Flow std: {std[0, 0, 0, 0]:.4f}')
    else:
        # Multi-task mode - calculate mean and std for flow and speed separately
        mean = np.mean(trainX, axis=(0, 1, 2), keepdims=True)  # Shape [1, 1, 1, num_features]
        std = np.std(trainX, axis=(0, 1, 2), keepdims=True)    # Shape [1, 1, 1, num_features]
        if log:
            log_string(log, f'Flow mean: {mean[0, 0, 0, 0]:.4f} & Flow std: {std[0, 0, 0, 0]:.4f}')
            log_string(log, f'Speed mean: {mean[0, 0, 0, 1]:.4f} & Speed std: {std[0, 0, 0, 1]:.4f}')

    # Log dataset information
    if log:
        log_string(log, f'Training set shape: {trainX.shape} -> {trainY.shape}')
        log_string(log, f'Validation set shape: {valX.shape} -> {valY.shape}')
        log_string(log, f'Test set shape: {testX.shape} -> {testY.shape}')

    return (trainX, trainY, trainXTE, trainYTE, valX, valY, valXTE, valYTE,
            testX, testY, testXTE, testYTE, mean, std,
            ori_parts_idx, reo_parts_idx, reo_all_idx, feature_dim)