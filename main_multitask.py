import os
import time
import torch
import random
import argparse
import numpy as np
import configparser
from tqdm import tqdm
from models.model_multitask import SpatioTemporalPredictor
from lib.utils_multitask import log_string, loadData, _compute_loss, metric
import math

def init_seed(seed):
    """Initialize random seeds""" #
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

class Solver(object):
    DEFAULTS = {}

    def __init__(self, config):
        self.__dict__.update(Solver.DEFAULTS, **config)
        
        # Create necessary directories
        for path in [self.model_file, self.log_file]:
            if path:
                directory = os.path.dirname(path)
                if directory and not os.path.exists(directory):
                    os.makedirs(directory, exist_ok=True)
                    print(f"Created directory: {directory}")
        
        # Get log_dir from log_file path
        self.log_dir = os.path.dirname(self.log_file)
        
        # Initialize log file
        self.log = open(self.log_file, 'w')
        global log
        log = self.log
        
        # Initialize task weights
        self.flow_weight = getattr(self, 'flow_weight', 0.7)  # 默认值为0.7
        self.speed_weight = getattr(self, 'speed_weight', 0.3)  # 默认值为0.3
        
        log_string(self.log, '\n------------ Loading Data -------------') #
        
        # Determine single-task or multi-task mode based on configuration
        self.multi_task = self.multi_task if hasattr(self, 'multi_task') else True #
        
        if self.multi_task:
            # Multi-task mode: requires flow and speed data
            if not hasattr(self, 'speed_file') or not self.speed_file: #
                raise ValueError("Multi-task mode requires a speed data file") #
            speed_file = self.speed_file
        else:
            # Single-task mode: only requires flow data
            speed_file = None #
            
        # Load data
        result = loadData( #
            self.flow_file, speed_file,
            self.meta_file,
            self.input_len, self.output_len,
            self.train_ratio, self.test_ratio,
            self.adj_file, self.recur_times,
            self.tod, self.dow,
            self.spa_patchsize, self.log,
            multi_task=self.multi_task)
            
        # Unpack results
        (self.trainX, self.trainY, self.trainXTE, self.trainYTE, #
         self.valX, self.valY, self.valXTE, self.valYTE,
         self.testX, self.testY, self.testXTE, self.testYTE,
         self.mean, self.std,
         self.ori_parts_idx, self.reo_parts_idx, self.reo_all_idx,
         self.feature_dim) = result
         
        log_string(self.log, f'Feature dimension: {self.feature_dim}') #
        log_string(self.log, '------------ End -------------\n') #

        # Ensure mean and std are tensors
        self.mean = torch.FloatTensor(self.mean) #
        self.std = torch.FloatTensor(self.std) #

        self.best_epoch = 0
        self.patience = self.early_stop_patience
        self.counter = 0
        
        # Maintain best metrics for each task
        self.best_flow_mae = float('inf') #
        self.best_flow_mape = float('inf') #
        self.best_flow_rmse = float('inf') #
        
        if self.multi_task:
            self.best_speed_mae = float('inf') #
            self.best_speed_mape = float('inf') #
            self.best_speed_rmse = float('inf') #
        
        self.early_stop = False

        self.device = torch.device(f"cuda:{self.cuda}" if torch.cuda.is_available() else "cpu")
        # Move mean and std to the corresponding device
        self.mean = self.mean.to(self.device) #
        self.std = self.std.to(self.device) #
        
        self.build_model()

    def build_model(self):
        self.model = SpatioTemporalPredictor(
            self.tem_patchsize, self.tem_patchnum,
            self.node_num, self.spa_patchsize, self.spa_patchnum,
            self.tod, self.dow,
            self.layers, self.factors,
            self.input_dims, self.node_dims, self.tod_dims, self.dow_dims,
            self.ori_parts_idx, self.reo_parts_idx, self.reo_all_idx,
            feature_dim=self.feature_dim,
            multi_task=self.multi_task
        ).to(self.device)

        total_params = sum(p.numel() for p in self.model.parameters())
        log_string(self.log, f'Total model parameters: {total_params:,}') #

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )

        # Convert milestone string to list of integers
        milestones = [int(x.strip()) for x in self.lr_milestones.split(',')]
        
        self.lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
            self.optimizer,
            milestones=milestones,
            gamma=self.lr_gamma,
        )

    def train(self):
        log_string(self.log, "======================TRAIN MODE======================")
        min_loss = 10000000.0
        num_train = self.trainX.shape[0]

        train_start_time = time.time()
        
        # Output task weights in multi-task mode
        if self.multi_task:
            log_string(self.log, "Multi-task mode with flow and speed prediction")
            log_string(self.log, f"Task weights - Flow: {self.flow_weight:.2f}, Speed: {self.speed_weight:.2f}")
            log_string(self.log, "Flow temperature initialized to 0.5 (after softplus ≈ 1.2)")
            log_string(self.log, "Speed temperature initialized to 0.1 (after softplus ≈ 0.7)")

        for epoch in tqdm(range(1, self.max_epoch + 1), disable=True):
            epoch_start_time = time.time()

            self.model.train()
            train_l_sum, batch_count = 0.0, 0
            permutation = np.random.permutation(num_train)
            self.trainX = self.trainX[permutation]
            self.trainY = self.trainY[permutation]
            self.trainXTE = self.trainXTE[permutation]
            num_batch = math.ceil(num_train / self.batch_size)
            with tqdm(total=num_batch) as pbar:
                for batch_idx in range(num_batch):
                    start_idx = batch_idx * self.batch_size
                    end_idx = min(num_train, (batch_idx + 1) * self.batch_size)

                    X = self.trainX[start_idx: end_idx]
                    Y = self.trainY[start_idx: end_idx]
                    TE = torch.from_numpy(self.trainXTE[start_idx: end_idx]).to(self.device)
                    NormX = torch.from_numpy((X - self.mean.cpu().numpy()) / self.std.cpu().numpy()).float().to(self.device)

                    Y = torch.from_numpy(Y).float().to(self.device)
                    
                    # Output shape information only in the first batch of the first epoch
                    if batch_idx == 0 and epoch == 1: #
                        log_string(self.log, f'Input shapes - X: {X.shape}, Y: {Y.shape}') #

                    self.optimizer.zero_grad()

                    y_hat = self.model(NormX, TE)
                    
                    # Output prediction shape information only in the first batch of the first epoch
                    if batch_idx == 0 and epoch == 1: #
                        log_string(self.log, f'Prediction shape - y_hat: {y_hat.shape}') #

                    # Denormalize directly on GPU
                    y_hat_denorm = y_hat * self.std + self.mean #
                    
                    # Calculate loss
                    if self.multi_task:
                        # Use weights from config
                        task_weights = torch.tensor([self.flow_weight, self.speed_weight]).to(self.device)
                        loss = _compute_loss(Y, y_hat_denorm, task_weights)
                    else:
                        # Use simple MAE loss in single-task mode
                        loss = _compute_loss(Y, y_hat_denorm) #

                    loss.backward()
                    self.optimizer.step()

                    train_l_sum += loss.item()
                    batch_count += 1
                    pbar.update(1)
                    pbar.set_description(f'Epoch {epoch}, Loss: {train_l_sum / batch_count:.6f}')

            # Update learning rate
            self.lr_scheduler.step() #

            # Validate
            if self.multi_task: #
                flow_val_metrics, flow_val_rmses, flow_val_mapes, speed_val_metrics, speed_val_rmses, speed_val_mapes = self.vali()
                val_loss = flow_val_metrics[-1] + speed_val_metrics[-1]  # Use the sum of MAEs from both tasks as overall validation loss #
            else:
                flow_val_metrics, flow_val_rmses, flow_val_mapes = self.vali()
                val_loss = flow_val_metrics[-1]  # Use only flow MAE as validation loss in single-task mode #
                
            # Record training information
            train_loss = train_l_sum / batch_count #
            epoch_time = time.time() - epoch_start_time
            
            # Output basic training information
            log_string(self.log, f'Epoch: {epoch}, Training Loss: {train_loss:.6f}, Validation Loss: {val_loss:.6f}, Time: {epoch_time:.2f}s') #
            
            # Update model saving logic
            if self.multi_task: #
                # Count how many metrics are better than the historical best
                better_metrics_count = 0 #
                
                # Check flow metrics
                if flow_val_metrics[-1] < self.best_flow_mae: #
                    better_metrics_count += 1
                if flow_val_rmses[-1] < self.best_flow_rmse: #
                    better_metrics_count += 1
                if flow_val_mapes[-1] < self.best_flow_mape: #
                    better_metrics_count += 1
                    
                # Check speed metrics
                if speed_val_metrics[-1] < self.best_speed_mae: #
                    better_metrics_count += 1
                if speed_val_rmses[-1] < self.best_speed_rmse: #
                    better_metrics_count += 1
                if speed_val_mapes[-1] < self.best_speed_mape: #
                    better_metrics_count += 1
                    
                # If more than three metrics are better than the historical best, save the model
                if better_metrics_count >= 3: #
                    # Update best flow metrics
                    self.best_flow_mae = min(self.best_flow_mae, flow_val_metrics[-1]) #
                    self.best_flow_rmse = min(self.best_flow_rmse, flow_val_rmses[-1]) #
                    self.best_flow_mape = min(self.best_flow_mape, flow_val_mapes[-1]) #
                    
                    # Update best speed metrics
                    self.best_speed_mae = min(self.best_speed_mae, speed_val_metrics[-1]) #
                    self.best_speed_rmse = min(self.best_speed_rmse, speed_val_rmses[-1]) #
                    self.best_speed_mape = min(self.best_speed_mape, speed_val_mapes[-1]) #
                    
                    self.best_epoch = epoch
                    self.counter = 0
                    
                    # Save best model
                    torch.save(self.model.state_dict(), self.model_file) #
                    log_string(self.log, f'*Model saved* {better_metrics_count} metrics improved') #
                    log_string(self.log, f'Flow metrics: MAE: {flow_val_metrics[-1]:.6f}, RMSE: {flow_val_rmses[-1]:.6f}, MAPE: {flow_val_mapes[-1]:.6f}') #
                    log_string(self.log, f'Speed metrics: MAE: {speed_val_metrics[-1]:.6f}, RMSE: {speed_val_rmses[-1]:.6f}, MAPE: {speed_val_mapes[-1]:.6f}') #
                else:
                    self.counter += 1
            else:
                # Use original logic for single-task mode
                if flow_val_metrics[-1] < self.best_flow_mae: #
                    self.best_flow_mae = flow_val_metrics[-1]
                    self.best_flow_rmse = flow_val_rmses[-1]
                    self.best_flow_mape = flow_val_mapes[-1]
                    self.best_epoch = epoch
                    self.counter = 0
                    
                    # Save best model
                    torch.save(self.model.state_dict(), self.model_file) #
                    log_string(self.log, f'*Flow metrics improved* MAE: {self.best_flow_mae:.6f}, RMSE: {self.best_flow_rmse:.6f}, MAPE: {self.best_flow_mape:.6f}') #
                else:
                    self.counter += 1
            
            # Early stopping check
            if self.use_early_stop: #
                if self.counter >= self.patience:
                    self.early_stop = True
                    break

        training_time = time.time() - train_start_time
        log_string(self.log, f'Total training time: {training_time/3600:.2f} hours') #
        
        # Output best metrics based on task mode
        log_string(self.log, f'Flow task best metrics (Epoch {self.best_epoch}): MAE: {self.best_flow_mae:.6f}, RMSE: {self.best_flow_rmse:.6f}, MAPE: {self.best_flow_mape:.6f}') #
        
        if self.multi_task:
            log_string(self.log, f'Speed task best metrics: MAE: {self.best_speed_mae:.6f}, RMSE: {self.best_speed_rmse:.6f}, MAPE: {self.best_speed_mape:.6f}') #
        
        if self.early_stop:
            log_string(self.log, f'Training stopped early at epoch {epoch} due to no improvement in validation metrics') #

    def validate(self): #
        """Validation function""" #
        self.model.eval()
        total_metrics = {'mae': [], 'rmse': [], 'mape': []}
        
        with torch.no_grad():
            num_val = self.valX.shape[0]
            num_batch = (num_val - 1) // self.batch_size + 1
            pred_list = []
            label_list = []
            
            for batch_idx in range(num_batch):
                start_idx = batch_idx * self.batch_size
                end_idx = min(num_val, (batch_idx + 1) * self.batch_size)
                
                X = torch.from_numpy((self.valX[start_idx:end_idx] - self.mean) / self.std).float().to(self.device)
                Y = self.valY[start_idx:end_idx]
                TE = torch.from_numpy(self.valXTE[start_idx:end_idx]).to(self.device)
                
                y_pred = self.model(X, TE)
                y_pred = y_pred.cpu().numpy() * self.std + self.mean
                
                pred_list.append(y_pred)
                label_list.append(Y)
            
            # Concatenate prediction results from all batches
            predictions = np.concatenate(pred_list, axis=0) #
            labels = np.concatenate(label_list, axis=0) #
            
            # Calculate metrics for each task separately
            for task_idx in range(self.feature_dim): #
                task_pred = predictions[..., task_idx:task_idx+1]
                task_label = labels[..., task_idx:task_idx+1]
                mae, rmse, mape = [], [], []
                
                # Calculate metrics for each prediction step
                for i in range(predictions.shape[1]): #
                    m1, m2, m3 = metric(task_pred[:, i], task_label[:, i])
                    mae.append(m1)
                    rmse.append(m2)
                    mape.append(m3)
                
                # Calculate average metrics
                m1, m2, m3 = metric(task_pred, task_label) #
                mae.append(m1)
                rmse.append(m2)
                mape.append(m3)
                
                total_metrics['mae'].append(np.array(mae))
                total_metrics['rmse'].append(np.array(rmse))
                total_metrics['mape'].append(np.array(mape))
        
        return total_metrics

    def test(self):
        log_string(self.log, "======================TEST MODE======================") #
        self.model.load_state_dict(torch.load(self.model_file, map_location=self.device))
        self.model.eval()
        num_val = self.testX.shape[0]
        pred = []
        label = []

        num_batch = math.ceil(num_val / self.batch_size)
        with torch.no_grad():
            for batch_idx in range(num_batch):
                if isinstance(self.model, torch.nn.Module):
                    start_idx = batch_idx * self.batch_size
                    end_idx = min(num_val, (batch_idx + 1) * self.batch_size)

                    X = self.testX[start_idx: end_idx]
                    Y = self.testY[start_idx: end_idx]
                    TE = torch.from_numpy(self.testXTE[start_idx: end_idx]).to(self.device)
                    NormX = torch.from_numpy((X - self.mean.cpu().numpy()) / self.std.cpu().numpy()).float().to(self.device)

                    y_hat = self.model(NormX, TE)

                    # Apply denormalization for each prediction channel on GPU
                    denorm_y_hat = y_hat * self.std + self.mean #
                    # Transfer results to CPU and convert to numpy
                    pred.append(denorm_y_hat.cpu().numpy()) #
                    label.append(Y)

        pred = np.concatenate(pred, axis=0)
        label = np.concatenate(label, axis=0)

        # Flow prediction evaluation
        log_string(self.log, '--- Flow Prediction Results (by time step) ---') #
        flow_maes = []
        flow_rmses = []
        flow_mapes = []

        # Calculate and output metrics for each time step
        for i in range(pred.shape[1]): #
            # Use predictions directly in single-task mode, extract flow channel (0) in multi-task mode
            pred_flow = pred[:, i] if not self.multi_task else pred[:, i, :, 0:1] #
            label_flow = label[:, i] if not self.multi_task else label[:, i, :, 0:1] #
            
            mae, rmse, mape = metric(pred_flow, label_flow)
            flow_maes.append(mae)
            flow_rmses.append(rmse)
            flow_mapes.append(mape)
            log_string(self.log, f'Time step {i+1}: MAE: {mae:.4f}, RMSE: {rmse:.4f}, MAPE: {mape:.4f}') #

        # Calculate average metrics for flow
        if not self.multi_task: #
            # Single-task mode
            flow_mae, flow_rmse, flow_mape = metric(pred, label) #
        else:
            # Multi-task mode
            flow_mae, flow_rmse, flow_mape = metric(pred[..., 0:1], label[..., 0:1]) #
            
        flow_maes.append(flow_mae)
        flow_rmses.append(flow_rmse)
        flow_mapes.append(flow_mape)
        log_string(self.log, f'Flow overall metrics: MAE: {flow_mae:.4f}, RMSE: {flow_rmse:.4f}, MAPE: {flow_mape:.4f}') #
        
        # If multi-task mode, also evaluate speed prediction
        if self.multi_task: #
            speed_maes = []
            speed_rmses = []
            speed_mapes = []
            
            log_string(self.log, '--- Speed Prediction Results (by time step) ---') #
            # Calculate and output metrics for each time step
            for i in range(pred.shape[1]): #
                mae, rmse, mape = metric(pred[:, i, :, 1:2], label[:, i, :, 1:2])
                speed_maes.append(mae)
                speed_rmses.append(rmse)
                speed_mapes.append(mape)
                log_string(self.log, f'Time step {i+1}: MAE: {mae:.4f}, RMSE: {rmse:.4f}, MAPE: {mape:.4f}') #

            # Calculate average metrics for speed
            speed_mae, speed_rmse, speed_mape = metric(pred[..., 1:2], label[..., 1:2]) #
            speed_maes.append(speed_mae)
            speed_rmses.append(speed_rmse)
            speed_mapes.append(speed_mape)
            log_string(self.log, f'Speed overall metrics: MAE: {speed_mae:.4f}, RMSE: {speed_rmse:.4f}, MAPE: {speed_mape:.4f}') #
            
            # Return evaluation metrics for both tasks
            return (np.stack(flow_maes, 0), np.stack(flow_rmses, 0), np.stack(flow_mapes, 0), #
                    np.stack(speed_maes, 0), np.stack(speed_rmses, 0), np.stack(speed_mapes, 0))
        else:
            # Return only flow metrics in single-task mode
            return (np.stack(flow_maes, 0), np.stack(flow_rmses, 0), np.stack(flow_mapes, 0)) #

    def vali(self):
        self.model.eval()
        num_val = self.valX.shape[0]
        pred = []
        label = []

        num_batch = math.ceil(num_val / self.batch_size)
        with torch.no_grad():
            for batch_idx in range(num_batch):
                if isinstance(self.model, torch.nn.Module):
                    start_idx = batch_idx * self.batch_size
                    end_idx = min(num_val, (batch_idx + 1) * self.batch_size)

                    X = self.valX[start_idx: end_idx]
                    Y = self.valY[start_idx: end_idx]
                    TE = torch.from_numpy(self.valXTE[start_idx: end_idx]).to(self.device)
                    NormX = torch.from_numpy((X - self.mean.cpu().numpy()) / self.std.cpu().numpy()).float().to(self.device)

                    y_hat = self.model(NormX, TE)

                    # Apply denormalization for each prediction channel on GPU
                    denorm_y_hat = y_hat * self.std + self.mean #
                    # Transfer results to CPU and convert to numpy
                    pred.append(denorm_y_hat.cpu().numpy()) #
                    label.append(Y)

        pred = np.concatenate(pred, axis=0)
        label = np.concatenate(label, axis=0)

        # Flow metrics
        flow_maes = [] #
        flow_rmses = [] #
        flow_mapes = [] #
        
        # Evaluate flow prediction for each time step separately
        log_string(self.log, '--- Flow Validation Results (by time step) ---') #
        for i in range(pred.shape[1]):
            # Use predictions directly in single-task mode, extract flow channel (0) in multi-task mode
            pred_flow = pred[:, i] if not self.multi_task else pred[:, i, :, 0:1] #
            label_flow = label[:, i] if not self.multi_task else label[:, i, :, 0:1] #
            
            mae, rmse, mape = metric(pred_flow, label_flow)
            flow_maes.append(mae)
            flow_rmses.append(rmse)
            flow_mapes.append(mape)
            log_string(self.log, f'Time step {i+1}: MAE: {mae:.4f}, RMSE: {rmse:.4f}, MAPE: {mape:.4f}') #

        # Calculate average metrics for flow
        if not self.multi_task: #
            # Single-task mode
            flow_mae, flow_rmse, flow_mape = metric(pred, label) #
        else:
            # Multi-task mode
            flow_mae, flow_rmse, flow_mape = metric(pred[..., 0:1], label[..., 0:1]) #
            
        flow_maes.append(flow_mae)
        flow_rmses.append(flow_rmse)
        flow_mapes.append(flow_mape)
        log_string(self.log, f'Flow overall metrics: MAE: {flow_mae:.4f}, RMSE: {flow_rmse:.4f}, MAPE: {flow_mape:.4f}') #
        
        # If multi-task mode, also evaluate speed prediction
        if self.multi_task: #
            speed_maes = []
            speed_rmses = []
            speed_mapes = []
            
            log_string(self.log, '--- Speed Validation Results (by time step) ---') #
            # Calculate and output metrics for each time step
            for i in range(pred.shape[1]): #
                mae, rmse, mape = metric(pred[:, i, :, 1:2], label[:, i, :, 1:2])
                speed_maes.append(mae)
                speed_rmses.append(rmse)
                speed_mapes.append(mape)
                log_string(self.log, f'Time step {i+1}: MAE: {mae:.4f}, RMSE: {rmse:.4f}, MAPE: {mape:.4f}') #

            # Calculate average metrics for speed
            speed_mae, speed_rmse, speed_mape = metric(pred[..., 1:2], label[..., 1:2]) #
            speed_maes.append(speed_mae)
            speed_rmses.append(speed_rmse)
            speed_mapes.append(speed_mape)
            log_string(self.log, f'Speed overall metrics: MAE: {speed_mae:.4f}, RMSE: {speed_rmse:.4f}, MAPE: {speed_mape:.4f}') #
            
            # Return evaluation metrics for both tasks
            return (np.stack(flow_maes, 0), np.stack(flow_rmses, 0), np.stack(flow_mapes, 0), #
                    np.stack(speed_maes, 0), np.stack(speed_rmses, 0), np.stack(speed_mapes, 0))
        else:
            # Return only flow metrics in single-task mode
            return (np.stack(flow_maes, 0), np.stack(flow_rmses, 0), np.stack(flow_mapes, 0)) #

def main(args):
    # Read configuration file
    config = configparser.ConfigParser()
    config.read(args.config_file)
    
    # Set random seed
    init_seed(config['Train'].getint('seed', 1)) #
    
    # Create configuration dictionary
    config_dict = {
        # File paths
        'flow_file': config['file']['flow'],
        'speed_file': config['file']['speed'] if 'speed' in config['file'] and not args.single_task else None,
        'meta_file': config['file'].get('meta', None),
        'adj_file': config['file'].get('adj', None),
        'model_file': config['file']['model'],
        'log_file': config['file']['log'],
        
        # Data parameters
        'input_len': config['data'].getint('input_len', 12),
        'output_len': config['data'].getint('output_len', 12),
        'train_ratio': config['data'].getfloat('train_ratio', 0.6),
        'val_ratio': config['data'].getfloat('val_ratio', 0.2),
        'test_ratio': config['data'].getfloat('test_ratio', 0.2),
        
        # Training parameters
        'cuda': config['train'].getint('cuda', 0),
        'max_epoch': config['train'].getint('max_epoch', 200),
        'batch_size': config['train'].getint('batch_size', 64),
        'learning_rate': config['train'].getfloat('learning_rate', 0.001),
        'weight_decay': config['train'].getfloat('weight_decay', 0.001),
        'seed': config['train'].getint('seed', 150),
        'use_early_stop': config['train'].getboolean('use_early_stop', True),
        'early_stop_patience': config['train'].getint('early_stop_patience', 20),
        'lr_milestones': config['train'].get('lr_milestones', '1,10,30,50,70,90'),
        'lr_gamma': config['train'].getfloat('lr_gamma', 0.6),
        'flow_weight': config['train'].getfloat('flow_weight', 0.7),
        'speed_weight': config['train'].getfloat('speed_weight', 0.3),
        
        # Model parameters
        'node_num': config['param'].getint('nodes'),
        'tem_patchsize': config['param'].getint('temp_patch_size', 12),
        'tem_patchnum': config['param'].getint('temp_patch_num', 1),
        'spa_patchsize': config['param'].getint('spatial_patch_size', 2),
        'spa_patchnum': config['param'].getint('spatial_patch_num', 256),
        'layers': config['param'].getint('layers', 4),
        'factors': config['param'].getint('attn_reduce_factor', 32),
        'node_dims': config['param'].getint('node_embed_dim', 48),
        'tod_dims': config['param'].getint('tod_embed_dim', 30),
        'dow_dims': config['param'].getint('dow_embed_dim', 30),
        'tod': config['param'].getint('tod', 96),
        'dow': config['param'].getint('dow', 7),
        'recur_times': config['param'].getint('partition_recur_depth', 8),
        'input_dims': config['param'].getint('input_dim', 48),
        
        # Task mode
        'multi_task': not args.single_task
    }
    
    # Initialize random seeds
    init_seed(config_dict['seed'])

    # Create solver and run
    solver = Solver(config_dict)
    solver.train()
    solver.test()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config_file', type=str, default='config/d05_multitask.conf')
    parser.add_argument('--multi_task', action='store_true', help='Enable multi-task learning mode (predict flow and speed)')
    parser.add_argument('--single_task', action='store_true', help='Enable single-task learning mode (predict flow only)')
    parser.add_argument('--detailed_validation', action='store_true', help='Display detailed metrics for each time step during validation')
    args = parser.parse_args()

    # Read configuration
    config = configparser.ConfigParser()
    config.read(args.config_file)

    # Create configuration dictionary
    config_dict = {
        # File paths
        'flow_file': config['file']['flow'],
        'speed_file': config['file']['speed'] if 'speed' in config['file'] and not args.single_task else None,
        'meta_file': config['file'].get('meta', None),
        'adj_file': config['file'].get('adj', None),
        'model_file': config['file']['model'],
        'log_file': config['file']['log'],
        
        # Data parameters
        'input_len': config['data'].getint('input_len', 12),
        'output_len': config['data'].getint('output_len', 12),
        'train_ratio': config['data'].getfloat('train_ratio', 0.6),
        'val_ratio': config['data'].getfloat('val_ratio', 0.2),
        'test_ratio': config['data'].getfloat('test_ratio', 0.2),
        
        # Training parameters
        'cuda': config['train'].getint('cuda', 0),
        'max_epoch': config['train'].getint('max_epoch', 200),
        'batch_size': config['train'].getint('batch_size', 64),
        'learning_rate': config['train'].getfloat('learning_rate', 0.001),
        'weight_decay': config['train'].getfloat('weight_decay', 0.001),
        'seed': config['train'].getint('seed', 150),
        'use_early_stop': config['train'].getboolean('use_early_stop', True),
        'early_stop_patience': config['train'].getint('early_stop_patience', 20),
        'lr_milestones': config['train'].get('lr_milestones', '1,10,30,50,70,90'),
        'lr_gamma': config['train'].getfloat('lr_gamma', 0.6),
        'flow_weight': config['train'].getfloat('flow_weight', 0.7),
        'speed_weight': config['train'].getfloat('speed_weight', 0.3),
        
        # Model parameters
        'node_num': config['param'].getint('nodes'),
        'tem_patchsize': config['param'].getint('temp_patch_size', 12),
        'tem_patchnum': config['param'].getint('temp_patch_num', 1),
        'spa_patchsize': config['param'].getint('spatial_patch_size', 2),
        'spa_patchnum': config['param'].getint('spatial_patch_num', 256),
        'layers': config['param'].getint('layers', 4),
        'factors': config['param'].getint('attn_reduce_factor', 32),
        'node_dims': config['param'].getint('node_embed_dim', 48),
        'tod_dims': config['param'].getint('tod_embed_dim', 30),
        'dow_dims': config['param'].getint('dow_embed_dim', 30),
        'tod': config['param'].getint('tod', 96),
        'dow': config['param'].getint('dow', 7),
        'recur_times': config['param'].getint('partition_recur_depth', 8),
        'input_dims': config['param'].getint('input_dim', 48),
        
        # Task mode
        'multi_task': not args.single_task
    }

    # Initialize random seeds
    init_seed(config_dict['seed'])

    # Create solver and run
    solver = Solver(config_dict)
    # solver.train()
    solver.test()