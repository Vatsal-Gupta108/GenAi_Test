"""Local metric helpers. The proxy is not the official competition evaluator."""
import numpy as np

def dice_binary(pred, truth, eps=1e-7):
    pred, truth = np.asarray(pred, bool), np.asarray(truth, bool)
    denom = pred.sum() + truth.sum()
    return 1.0 if denom == 0 else float((2*(pred & truth).sum()+eps)/(denom+eps))

def naive_mean_dice(pred, truth):
    return float(np.mean([
        dice_binary(pred[i,c], truth[i,c])
        for i in range(len(truth)) for c in range(truth.shape[1])
    ]))

def local_proxy_score(pred, truth):
    pred, truth = np.asarray(pred, bool), np.asarray(truth, bool)
    if pred.shape != truth.shape or pred.ndim != 4:
        raise ValueError("Expected matching [N,C,H,W] arrays.")
    gt_pos = truth.reshape(len(truth), truth.shape[1], -1).any(-1)
    pred_pos = pred.reshape(len(pred), pred.shape[1], -1).any(-1)
    scores = [dice_binary(pred[i,c], truth[i,c])
              for i in range(len(truth)) for c in range(truth.shape[1]) if gt_pos[i,c]]
    fg = float(np.mean(scores)) if scores else 0.0
    empty = ~gt_pos
    if empty.any():
        area = pred.reshape(len(pred), pred.shape[1], -1).mean(-1)
        fp_proxy = float(np.mean(1-area[empty]))
        empty_acc = float(np.mean(~pred_pos[empty]))
    else:
        fp_proxy = empty_acc = 1.0
    return {
        "local_proxy_score": .70*fg + .20*fp_proxy + .10*empty_acc,
        "foreground_dice": fg,
        "false_positive_score_proxy": fp_proxy,
        "empty_prediction_accuracy": empty_acc,
        "naive_mean_dice": naive_mean_dice(pred, truth),
    }
