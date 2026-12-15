import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import os.path as osp
import argparse
import logging
import torch
import numpy as np
import pandas as pd

from utils import set_random_seed
from model_utils import FinetuneModel
from utils_ss import StepDataset, ValidationSampler, StepLoader
from metrics_z import *


def get_args():
    parser = argparse.ArgumentParser(description="Evaluate trained FinetuneModel on test set")
    parser.add_argument('--model_path', type=str, required=True, help='Path to best_model.pt or last_model.pt')
    parser.add_argument('--data_names', type=str, nargs='+', default=["GSE207422_Tor_seurat_afterAnno"])
    parser.add_argument('--data_dir', type=str, default='data/sc_csv')
    parser.add_argument('--split', type=str, default='all')
    parser.add_argument('--mode', type=str, default='test', choices=['val', 'test'])
    parser.add_argument('--seed', type=int, default=4242)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--threshold', type=float, default=0.5, help='Classification threshold for sigmoid score')
    parser.add_argument('--save_preds', action='store_true', help='Save y_true, y_output, y_score, y_pred to CSV')
    parser.add_argument('--output_dir', type=str, default=None, help='Directory to save test logs and predictions')
    return parser.parse_args()


def setup_logger(output_dir):
    logger = logging.getLogger("test_logger")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.handlers.clear()

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    logger.addHandler(ch)

    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        fh = logging.FileHandler(osp.join(output_dir, "test_results.log"))
        fh.setLevel(logging.INFO)
        logger.addHandler(fh)

    return logger


def evaluate(model, loader, device, logger, threshold=0.5):
    model.eval()

    total_loss = 0.0
    label_list = []
    output_list = []
    score_list = []

    loss_fn = torch.nn.BCEWithLogitsLoss()

    with torch.no_grad():
        for data in loader:
            data = {k: v.to(device) for k, v in data.items()}
            outputs = model(data)

            loss = loss_fn(outputs["pred"], data["condition"].float().unsqueeze(1))
            total_loss += loss.item()

            label_list.append(data["condition"].cpu().detach().numpy().ravel())
            output_list.append(outputs["pred"].cpu().detach().numpy().ravel())
            score_list.append(torch.sigmoid(outputs["pred"]).cpu().detach().numpy().ravel())

    y_true = np.concatenate(label_list)
    y_output = np.concatenate(output_list)
    y_score = np.concatenate(score_list)
    y_pred = (y_score > threshold).astype(int)

    metrics = {
        "loss": total_loss / len(loader),
        "accuracy": get_accuracy(y_true, y_pred),
        "precision": get_precision(y_true, y_pred),
        "recall": get_recall(y_true, y_pred),
        "f1": get_f1(y_true, y_pred),
        "specificity": get_specificity(y_true, y_pred),
        "auroc": get_auroc(y_true, y_score),
        "auprc": get_auprc(y_true, y_score),
        "aps": get_aps(y_true, y_score),
        "mcc": get_mcc(y_true, y_pred),
    }

    logger.info("========== Test Metrics ==========")
    for k, v in metrics.items():
        logger.info(f"{k:12s}: {v:.6f}")
    logger.info("==================================")

    preds = {
        "y_true": y_true,
        "y_output": y_output,
        "y_score": y_score,
        "y_pred": y_pred,
    }
    return metrics, preds


def main():
    args = get_args()

    output_dir = args.output_dir if args.output_dir else osp.dirname(args.model_path)
    logger = setup_logger(output_dir)

    set_random_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    logger.info(f"Loading model from: {args.model_path}")

    test_dataset = StepDataset(
        data_names=args.data_names,
        data_dir=args.data_dir,
        split=args.split,
        mode=args.mode
    )
    test_loader = StepLoader(
        ds=test_dataset,
        sp=ValidationSampler(end_iter=len(test_dataset)),
        bs=None,
        nw=0,
        pm=False
    )
    logger.info(f"Loaded {args.mode} dataset with {len(test_dataset)} samples.")

    model = FinetuneModel().to(device)
    checkpoint = torch.load(args.model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])

    if 'step' in checkpoint:
        logger.info(f"Checkpoint saved at step: {checkpoint['step']}")
    if 'val_metrics' in checkpoint:
        logger.info(f"Checkpoint val AUPRC: {checkpoint['val_metrics'].get('auprc', 'N/A')}")

    metrics, preds = evaluate(model, test_loader, device, logger, threshold=args.threshold)

    if args.save_preds:
        pred_path = osp.join(output_dir, f"{args.mode}_predictions.csv")
        pd.DataFrame(preds).to_csv(pred_path, index=False)
        logger.info(f"Predictions saved to: {pred_path}")


if __name__ == '__main__':
    main()
