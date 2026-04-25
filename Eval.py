import os
import argparse
import sys
from types import SimpleNamespace
from typing import Iterable, List, Sequence, Tuple

import numpy as np
import tqdm

from PIL import Image
from tabulate import tabulate

filepath = os.path.split(os.path.abspath(__file__))[0]
repopath = os.path.split(filepath)[0]

if filepath not in sys.path:
    sys.path.append(filepath)
if repopath not in sys.path:
    sys.path.append(repopath)

from eval_functions import *


def _list_image_files(root: str, suffixes: Sequence[str]) -> List[str]:
    files = [f for f in os.listdir(root) if os.path.splitext(f)[1].lower() in suffixes]
    files.sort()
    return files


def _ensure_same_size(pred: np.ndarray, gt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if pred.shape == gt.shape:
        return pred, gt

    pred_pil = Image.fromarray(pred)
    pred_resized = pred_pil.resize((gt.shape[1], gt.shape[0]), resample=Image.NEAREST)
    return np.array(pred_resized), gt


def _load_mask(mask_path: str) -> np.ndarray:
    mask = Image.open(mask_path).convert("L")
    return np.array(mask)


def _resolve_gt_path(gt_root: str, name: str, extensions: Sequence[str]) -> str:
    for ext in extensions:
        candidate = os.path.join(gt_root, name + ext)
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(f"Ground truth mask not found for {name} in {gt_root}")


def _parse_args():
    parser = argparse.ArgumentParser(description="Evaluate segmentation predictions")
    parser.add_argument(
        "--pred-root",
        dest="pred_root",
        type=str,
        required=True,
        help="Directory containing prediction masks",
    )
    parser.add_argument(
        "--gt-root",
        dest="gt_root",
        type=str,
        required=True,
        help="Directory containing ground-truth masks",
    )
    parser.add_argument(
        "--dataset-name",
        dest="dataset_name",
        type=str,
        default="Kvasir-SEG2",
        help="Name used for reporting",
    )
    parser.add_argument(
        "--result-path",
        dest="result_path",
        type=str,
        default=os.path.join(filepath, "results"),
        help="Directory to store evaluation CSV and tables",
    )
    parser.add_argument(
        "--metrics",
        dest="metrics",
        type=str,
        default="meanDic,meanIoU,wFm,Sm,meanEm,mae,maxEm,maxDic,maxIoU,meanSen,maxSen,meanSpe,maxSpe",
        help="Comma-separated list of metrics to report",
    )
    parser.add_argument(
        "--mask-suffix",
        dest="mask_suffix",
        type=str,
        default="",
        help="Suffix appended to prediction filenames",
    )
    parser.add_argument(
        "--prediction-extensions",
        dest="pred_extensions",
        type=str,
        default=".png,.jpg,.jpeg",
        help="Comma-separated list of valid prediction file extensions",
    )
    parser.add_argument(
        "--gt-extensions",
        dest="gt_extensions",
        type=str,
        default=".png,.jpg,.jpeg",
        help="Comma-separated list of valid GT file extensions",
    )
    parser.add_argument(
        "--verbose",
        dest="verbose",
        action="store_true",
        help="Print per-dataset progress",
    )
    return parser.parse_args()


def _parse_extensions(raw_extensions: str) -> Tuple[str, ...]:
    extensions = []
    for ext in raw_extensions.split(","):
        cleaned = ext.strip().lower()
        if not cleaned:
            continue
        if not cleaned.startswith("."):
            cleaned = "." + cleaned
        extensions.append(cleaned)
    return tuple(extensions)


def _build_options(args: argparse.Namespace) -> SimpleNamespace:
    gt_extensions = _parse_extensions(args.gt_extensions)
    pred_extensions = _parse_extensions(args.pred_extensions)
    metrics = [metric.strip() for metric in args.metrics.split(",") if metric.strip()]

    eval_cfg = SimpleNamespace(
        pred_root=os.path.abspath(args.pred_root),
        pred_extensions=pred_extensions,
        gt_root=os.path.abspath(args.gt_root),
        datasets=[args.dataset_name],
        result_path=os.path.abspath(args.result_path),
        metrics=metrics,
        mask_suffix=args.mask_suffix,
        gt_extensions=gt_extensions,
    )

    return SimpleNamespace(Eval=eval_cfg)


def evaluate(opt, args):
    os.makedirs(opt.Eval.result_path, exist_ok=True)

    method = os.path.split(opt.Eval.pred_root)[-1]
    Thresholds = np.linspace(1, 0, 256)
    headers = opt.Eval.metrics
    results = []

    if args.verbose:
        print('#' * 20, 'Start Evaluation', '#' * 20)
        datasets = tqdm.tqdm(
            opt.Eval.datasets,
            desc='Expr - ' + method,
            total=len(opt.Eval.datasets),
            position=0,
            bar_format='{desc:<30}{percentage:3.0f}%|{bar:50}{r_bar}'
        )
    else:
        datasets = opt.Eval.datasets

    for dataset in datasets:
        pred_root = opt.Eval.pred_root
        gt_root = opt.Eval.gt_root

        pred_files = _list_image_files(pred_root, opt.Eval.pred_extensions)

        pairs = []
        for pred_file in pred_files:
            name, ext = os.path.splitext(pred_file)
            if opt.Eval.mask_suffix and not name.endswith(opt.Eval.mask_suffix):
                continue

            base_name = name[:-len(opt.Eval.mask_suffix)] if opt.Eval.mask_suffix else name
            pred_path = os.path.join(pred_root, pred_file)

            try:
                gt_path = _resolve_gt_path(gt_root, base_name, opt.Eval.gt_extensions)
            except FileNotFoundError as exc:
                if args.verbose:
                    print(f"[WARN] {exc}")
                continue

            pairs.append((base_name, pred_path, gt_path))

        if args.verbose:
            print(f"Loaded {len(pairs)} prediction/GT pairs from {pred_root}")

        if len(pairs) == 0:
            raise RuntimeError("No valid prediction and GT pairs found for evaluation.")

        threshold_Fmeasure = np.zeros((len(pairs), len(Thresholds)))
        threshold_Emeasure = np.zeros((len(pairs), len(Thresholds)))
        threshold_IoU = np.zeros((len(pairs), len(Thresholds)))
        threshold_Sensitivity = np.zeros((len(pairs), len(Thresholds)))
        threshold_Specificity = np.zeros((len(pairs), len(Thresholds)))
        threshold_Dice = np.zeros((len(pairs), len(Thresholds)))

        Smeasure = np.zeros(len(pairs))
        wFmeasure = np.zeros(len(pairs))
        MAE = np.zeros(len(pairs))

        iterator: Iterable[Tuple[int, Tuple[str, str, str]]]
        if args.verbose is True:
            iterator = tqdm.tqdm(
                enumerate(pairs),
                desc=dataset + ' - Evaluation',
                total=len(pairs),
                position=1,
                leave=False,
                bar_format='{desc:<30}{percentage:3.0f}%|{bar:50}{r_bar}'
            )
        else:
            iterator = enumerate(pairs)

        for i, (base_name, pred_path, gt_path) in iterator:
            pred_mask = _load_mask(pred_path)
            gt_mask = _load_mask(gt_path)

            pred_mask, gt_mask = _ensure_same_size(pred_mask, gt_mask)

            gt_mask = gt_mask.astype(np.float64) / 255
            gt_mask = (gt_mask > 0.5).astype(np.float64)

            pred_mask = pred_mask.astype(np.float64) / 255

            Smeasure[i] = StructureMeasure(pred_mask, gt_mask)
            wFmeasure[i] = original_WFb(pred_mask, gt_mask)
            MAE[i] = np.mean(np.abs(gt_mask - pred_mask))

            threshold_E = np.zeros(len(Thresholds))
            threshold_F = np.zeros(len(Thresholds))
            threshold_Pr = np.zeros(len(Thresholds))
            threshold_Rec = np.zeros(len(Thresholds))
            threshold_Iou = np.zeros(len(Thresholds))
            threshold_Spe = np.zeros(len(Thresholds))
            threshold_Dic = np.zeros(len(Thresholds))

            for j, threshold in enumerate(Thresholds):
                threshold_Pr[j], threshold_Rec[j], threshold_Spe[j], threshold_Dic[j], threshold_F[j], threshold_Iou[j] = Fmeasure_calu(pred_mask, gt_mask, threshold)

                Bi_pred = np.zeros_like(pred_mask)
                Bi_pred[pred_mask >= threshold] = 1
                threshold_E[j] = EnhancedMeasure(Bi_pred, gt_mask)

            threshold_Emeasure[i, :] = threshold_E
            threshold_Fmeasure[i, :] = threshold_F
            threshold_Sensitivity[i, :] = threshold_Rec
            threshold_Specificity[i, :] = threshold_Spe
            threshold_Dice[i, :] = threshold_Dic
            threshold_IoU[i, :] = threshold_Iou

        result: List[float] = []

        mae = np.mean(MAE)
        Sm = np.mean(Smeasure)
        wFm = np.mean(wFmeasure)

        column_E = np.mean(threshold_Emeasure, axis=0)
        meanEm = np.mean(column_E)
        maxEm = np.max(column_E)

        column_Sen = np.mean(threshold_Sensitivity, axis=0)
        meanSen = np.mean(column_Sen)
        maxSen = np.max(column_Sen)

        column_Spe = np.mean(threshold_Specificity, axis=0)
        meanSpe = np.mean(column_Spe)
        maxSpe = np.max(column_Spe)

        column_Dic = np.mean(threshold_Dice, axis=0)
        meanDic = np.mean(column_Dic)
        maxDic = np.max(column_Dic)

        column_IoU = np.mean(threshold_IoU, axis=0)
        meanIoU = np.mean(column_IoU)
        maxIoU = np.max(column_IoU)

        context = {
            "meanDic": meanDic,
            "meanIoU": meanIoU,
            "wFm": wFm,
            "Sm": Sm,
            "meanEm": meanEm,
            "mae": mae,
            "maxEm": maxEm,
            "maxDic": maxDic,
            "maxIoU": maxIoU,
            "meanSen": meanSen,
            "maxSen": maxSen,
            "meanSpe": meanSpe,
            "maxSpe": maxSpe,
        }

        metrics_selected: List[float] = []
        for metric in opt.Eval.metrics:
            if metric not in context:
                raise KeyError(f"Unsupported metric requested: {metric}")
            metrics_selected.append(context[metric])

        results.append([dataset, *metrics_selected])

        csv_path = os.path.join(opt.Eval.result_path, f'result_{dataset}.csv')
        write_headers = not os.path.isfile(csv_path)
        with open(csv_path, 'a' if not write_headers else 'w') as csv_file:
            if write_headers:
                csv_file.write(', '.join(['method', *headers]) + '\n')
            row = method + ',' + ','.join(f'{metric:.4f}' for metric in metrics_selected)
            csv_file.write(row + '\n')

    tab = tabulate(results, headers=['dataset', *headers], floatfmt=".3f")

    if args.verbose:
        print(tab)
        print("#"*20, "End Evaluation", "#"*20)

    return tab

if __name__ == "__main__":
    args = _parse_args()
    opt = _build_options(args)
    evaluate(opt, args)

