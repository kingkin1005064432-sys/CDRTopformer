import torch
import numpy as np
from sklearn.metrics import r2_score, explained_variance_score


def masked_mae_loss(y_pred, y_true):
    mask = (y_true != 0).float()
    mask /= mask.mean()
    loss = torch.abs(y_pred - y_true)
    loss = loss * mask
    # trick for nans:
    # https://discuss.pytorch.org/t/how-to-set-nan-in-tensor-to-0/3918/3
    loss[loss != loss] = 0
    return loss.mean()


def masked_mae_torch(preds, labels, null_val=np.nan, reduce=True, mask_val=None):
    labels[torch.abs(labels) < 1e-4] = 0
    if np.isnan(null_val):
        mask = ~torch.isnan(labels)
    else:
        mask = labels.ne(null_val)
    if mask_val:
        mask &= labels.ge(mask_val)
    mask = mask.float()
    mask /= torch.mean(mask)
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
    loss = torch.abs(torch.sub(preds, labels))
    loss = loss * mask
    loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
    if reduce:
        return torch.mean(loss)
    else:
        return loss


def log_cosh_loss(preds, labels):
    loss = torch.log(torch.cosh(preds - labels))
    return torch.mean(loss)


def huber_loss(preds, labels, delta=1.0):
    residual = torch.abs(preds - labels)
    condition = torch.le(residual, delta)
    small_res = 0.5 * torch.square(residual)
    large_res = delta * residual - 0.5 * delta * delta
    return torch.mean(torch.where(condition, small_res, large_res))
    # lo = torch.nn.SmoothL1Loss()
    # return lo(preds, labels)


def quantile_loss(preds, labels, delta=0.25):
    condition = torch.ge(labels, preds)
    large_res = delta * (labels - preds)
    small_res = (1 - delta) * (preds - labels)
    return torch.mean(torch.where(condition, large_res, small_res))


def masked_mape_torch(preds, labels, null_val=np.nan, eps=0, mask_val=None):
    labels[torch.abs(labels) < 1e-4] = 0
    if np.isnan(null_val) and eps != 0:
        loss = torch.abs((preds - labels) / (labels + eps))
        return torch.mean(loss)
    if np.isnan(null_val):
        mask = ~torch.isnan(labels)
    else:
        mask = labels.ne(null_val)
    if mask_val:
        mask &= labels.ge(mask_val)
    mask = mask.float()
    mask /= torch.mean(mask)
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
    loss = torch.abs((preds - labels) / labels)
    loss = loss * mask
    loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
    return torch.mean(loss)


def masked_mse_torch(preds, labels, null_val=np.nan, mask_val=None):
    labels[torch.abs(labels) < 1e-4] = 0
    if np.isnan(null_val):
        mask = ~torch.isnan(labels)
    else:
        mask = labels.ne(null_val)
    if mask_val:
        mask &= labels.ge(mask_val)
    mask = mask.float()
    mask /= torch.mean(mask)
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
    loss = torch.square(torch.sub(preds, labels))
    loss = loss * mask
    loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
    return torch.mean(loss)


def masked_rmse_torch(preds, labels, null_val=np.nan, mask_val=None):
    labels[torch.abs(labels) < 1e-4] = 0
    return torch.sqrt(masked_mse_torch(preds=preds, labels=labels,
                                       null_val=null_val, mask_val=mask_val))


def r2_score_torch(preds, labels):
    preds = preds.cpu().flatten()
    labels = labels.cpu().flatten()
    return r2_score(labels, preds)


def explained_variance_score_torch(preds, labels):
    preds = preds.cpu().flatten()
    labels = labels.cpu().flatten()
    return explained_variance_score(labels, preds)


def masked_rmse_np(preds, labels, null_val=np.nan):
    return np.sqrt(masked_mse_np(preds=preds, labels=labels,
                                 null_val=null_val))


def masked_mse_np(preds, labels, null_val=np.nan):
    with np.errstate(divide='ignore', invalid='ignore'):
        if np.isnan(null_val):
            mask = ~np.isnan(labels)
        else:
            mask = np.not_equal(labels, null_val)
        mask = mask.astype('float32')
        mask /= np.mean(mask)
        rmse = np.square(np.subtract(preds, labels)).astype('float32')
        rmse = np.nan_to_num(rmse * mask)
        return np.mean(rmse)


def masked_mae_np(preds, labels, null_val=np.nan):
    with np.errstate(divide='ignore', invalid='ignore'):
        if np.isnan(null_val):
            mask = ~np.isnan(labels)
        else:
            mask = np.not_equal(labels, null_val)
        mask = mask.astype('float32')
        mask /= np.mean(mask)
        mae = np.abs(np.subtract(preds, labels)).astype('float32')
        mae = np.nan_to_num(mae * mask)
        return np.mean(mae)


def masked_mape_np(preds, labels, null_val=np.nan):
    with np.errstate(divide='ignore', invalid='ignore'):
        if np.isnan(null_val):
            mask = ~np.isnan(labels)
        else:
            mask = np.not_equal(labels, null_val)
        mask = mask.astype('float32')
        mask /= np.mean(mask)
        mape = np.abs(np.divide(np.subtract(
            preds, labels).astype('float32'), labels))
        mape = np.nan_to_num(mask * mape)
        return np.mean(mape)


def r2_score_np(preds, labels):
    preds = preds.flatten()
    labels = labels.flatten()
    return r2_score(labels, preds)


def explained_variance_score_np(preds, labels):
    preds = preds.flatten()
    labels = labels.flatten()
    return explained_variance_score(labels, preds)


def smooth_l1_loss(preds, labels, beta=1.0):
    residual = preds - labels
    abs_residual = torch.abs(residual)
    condition = torch.lt(abs_residual, beta)
    small_res = 0.5 * (residual ** 2 / beta)
    large_res = abs_residual - (0.5 * beta)
    return torch.mean(torch.where(condition, small_res, large_res))

def value_weighted_mae_torch(preds, labels, null_val=np.nan, reduce=True, mask_val=None, beta=0.5, delta=1.0):
    labels[torch.abs(labels) < 1e-4] = 0
    if np.isnan(null_val):
        mask = ~torch.isnan(labels)
    else:
        mask = labels.ne(null_val)
    if mask_val:
        mask &= labels.ge(mask_val)
    mask = mask.float()
    
    
    mask_mean = torch.mean(mask)
    if mask_mean > 0:
        mask /= mask_mean
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
    
    # Value weighting
    mean_y = torch.mean(labels[mask > 0]) if mask_mean > 0 else 1.0
    w_v = torch.pow(mean_y / torch.clamp(torch.abs(labels), min=delta), beta)
    w_v = torch.clamp(w_v, 0.8, 1.2)
    
    
    if mask_mean > 0:
        w_v = w_v / torch.mean(w_v[mask > 0])
        
    loss = torch.abs(torch.sub(preds, labels))
    loss = loss * mask * w_v
    loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
    if reduce:
        return torch.mean(loss)
    else:
        return loss

def topo_weighted_mae_torch(preds, labels, topo_weights, null_val=np.nan, reduce=True, mask_val=None):
    labels[torch.abs(labels) < 1e-4] = 0
    if np.isnan(null_val):
        mask = ~torch.isnan(labels)
    else:
        mask = labels.ne(null_val)
    if mask_val:
        mask &= labels.ge(mask_val)
    mask = mask.float()
    
    mask_mean = torch.mean(mask)
    if mask_mean > 0:
        mask /= mask_mean
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
    
    # Topo weighting
    # topo_weights shape: [N], we need to broadcast it to [B, T, N, D]
    w_t = topo_weights.clone()
    
    # preds typically has shape (B, T, N, D)
    if len(preds.shape) == 4:
        w_t = w_t.unsqueeze(0).unsqueeze(0).unsqueeze(-1)
    elif len(preds.shape) == 3:
        w_t = w_t.unsqueeze(0).unsqueeze(-1)
        
    w_t = w_t.to(preds.device)
    
    if mask_mean > 0:
        w_t = w_t / torch.mean(w_t.expand_as(mask)[mask > 0])
        
    loss = torch.abs(torch.sub(preds, labels))
    loss = loss * mask * w_t
    loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
    if reduce:
        return torch.mean(loss)
    else:
        return loss

def joint_weighted_mae_torch(preds, labels, topo_weights, null_val=np.nan, reduce=True, mask_val=None, beta=0.5, delta=1.0):
    labels[torch.abs(labels) < 1e-4] = 0
    if np.isnan(null_val):
        mask = ~torch.isnan(labels)
    else:
        mask = labels.ne(null_val)
    if mask_val:
        mask &= labels.ge(mask_val)
    mask = mask.float()
    
    mask_mean = torch.mean(mask)
    if mask_mean > 0:
        mask /= mask_mean
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
    
    # Value weighting
    mean_y = torch.mean(labels[mask > 0]) if mask_mean > 0 else 1.0
    w_v = torch.pow(mean_y / torch.clamp(torch.abs(labels), min=delta), beta)
    
    # Topo weighting
    w_t = topo_weights.clone()
    if len(preds.shape) == 4:
        w_t = w_t.unsqueeze(0).unsqueeze(0).unsqueeze(-1)
    elif len(preds.shape) == 3:
        w_t = w_t.unsqueeze(0).unsqueeze(-1)
    w_t = w_t.to(preds.device)
    
    # Joint
    w_joint = w_t * w_v
    w_joint = torch.clamp(w_joint, 0.7, 1.3)
    
    if mask_mean > 0:
        w_joint = w_joint / torch.mean(w_joint[mask > 0])
        
    loss = torch.abs(torch.sub(preds, labels))
    loss = loss * mask * w_joint
    loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
    if reduce:
        return torch.mean(loss)
    else:
        return loss

def tail_weighted_mae_torch(preds, labels, running_mae, null_val=np.nan, reduce=True, mask_val=None, lam=0.5):
    labels[torch.abs(labels) < 1e-4] = 0
    if np.isnan(null_val):
        mask = ~torch.isnan(labels)
    else:
        mask = labels.ne(null_val)
    if mask_val:
        mask &= labels.ge(mask_val)
    mask = mask.float()
    
    mask_mean = torch.mean(mask)
    if mask_mean > 0:
        mask /= mask_mean
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
    
    # Tail weighting
    e_detach = torch.abs(preds - labels).detach()
    r = torch.clamp(e_detach / (running_mae + 1e-4), 0, 3)
    w_tail = 1.0 + lam * r
    
    if mask_mean > 0:
        w_tail = w_tail / torch.mean(w_tail[mask > 0])
        
    loss = torch.abs(torch.sub(preds, labels))
    loss = loss * mask * w_tail
    loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
    if reduce:
        return torch.mean(loss)
    else:
        return loss
