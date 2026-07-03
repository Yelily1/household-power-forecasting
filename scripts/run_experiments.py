from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import make_window_arrays, prepare_data
from src.train_eval import train_one


plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["text.color"] = "black"
plt.rcParams["axes.labelcolor"] = "black"
plt.rcParams["axes.edgecolor"] = "black"
plt.rcParams["xtick.color"] = "black"
plt.rcParams["ytick.color"] = "black"

MODELS = ["lstm", "transformer", "wide_transformer"]
MODEL_LABELS = {
    "lstm": "LSTM",
    "transformer": "Transformer",
    "lowdrop_transformer": "LowDropTransformer",
    "wide_transformer": "WideTransformer",
    "mid_transformer": "MidTransformer",
    "shallow_transformer": "ShallowTransformer",
    "compact_transformer": "CompactTransformer",
    "gated_transformer": "GatedTransformer",
    "revin_transformer": "RevINTransformer",
    "patchtst": "PatchTST",
    "itransformer": "iTransformer",
    "decomp_transformer": "DecompTransformer",
    "dlinear": "DLinear",
    "nlinear": "NLinear",
    "dglinear": "DGLinear",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--models",
        default=",".join(MODELS),
        help="Comma-separated model names. Available: lstm, transformer, lowdrop_transformer, wide_transformer, mid_transformer, shallow_transformer, compact_transformer, revin_transformer, gated_transformer, patchtst, itransformer, decomp_transformer, dlinear, nlinear, dglinear.",
    )
    parser.add_argument("--horizons", default="90,365", help="Comma-separated forecast horizons.")
    parser.add_argument("--fast", action="store_true", help="Run only one horizon/model for smoke tests.")
    parser.add_argument("--no-weather", action="store_true")
    return parser.parse_args()


def plot_metric_table(summary: pd.DataFrame, output: Path) -> None:
    table = summary.copy()
    table["model"] = table["model"].map(MODEL_LABELS)
    table["MSE"] = table.apply(lambda r: f"{r['mse_mean']:.2f} ± {r['mse_std']:.2f}", axis=1)
    table["MAE"] = table.apply(lambda r: f"{r['mae_mean']:.2f} ± {r['mae_std']:.2f}", axis=1)
    table = table[["horizon", "model", "MSE", "MAE"]]

    fig, ax = plt.subplots(figsize=(9, 2.8))
    ax.axis("off")
    table_artist = ax.table(
        cellText=table.values,
        colLabels=["Horizon", "Model", "MSE", "MAE"],
        loc="center",
        cellLoc="center",
    )
    table_artist.auto_set_font_size(False)
    table_artist.set_fontsize(10)
    table_artist.scale(1, 1.35)
    for (row, col), cell in table_artist.get_celld().items():
        if row == 0:
            cell.set_facecolor("#E8EEF5")
            cell.set_text_props(weight="bold")
        cell.set_edgecolor("#B9C2CC")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_curves(prediction_dir: Path, output_dir: Path, horizon: int, models: list[str]) -> None:
    fig_height = max(3.0, 2.45 * len(models))
    fig, axes = plt.subplots(len(models), 1, figsize=(10, fig_height), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, model in zip(axes, models, strict=True):
        files = sorted(prediction_dir.glob(f"{model}_h{horizon}_seed*.npz"))
        if not files:
            continue
        payload = np.load(files[0])
        y_true = payload["y_true"][0]
        y_pred = payload["y_pred"][0]
        ax.plot(y_true, label="Ground Truth", color="#1F2937", linewidth=1.8)
        ax.plot(y_pred, label="Prediction", color="#D97706", linewidth=1.5)
        ax.set_title(MODEL_LABELS[model], loc="left", fontsize=11)
        ax.set_ylabel("daily GAP")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel(f"Forecast day (horizon={horizon})")
    fig.tight_layout()
    fig.savefig(output_dir / f"curve_h{horizon}.png", dpi=180)
    plt.close(fig)


def plot_prediction_single(prediction_dir: Path, output_dir: Path, model: str, horizon: int) -> None:
    files = sorted(prediction_dir.glob(f"{model}_h{horizon}_seed*.npz"))
    if not files:
        return
    payload = np.load(files[0])
    y_true = payload["y_true"][0]
    y_pred = payload["y_pred"][0]
    dates = pd.to_datetime(payload["dates"])

    fig, ax = plt.subplots(figsize=(9.2, 3.2))
    ax.plot(dates, y_true, label="Ground Truth", color="#1F2937", linewidth=1.6)
    ax.plot(dates, y_pred, label="Prediction", color="#D97706", linewidth=1.5)
    ax.set_title(f"{MODEL_LABELS[model]} - {horizon}-day forecast")
    ax.set_xlabel("Date")
    ax.set_ylabel("Daily global active power")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)
    if horizon <= 120:
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    else:
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate(rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(output_dir / f"prediction_{model}_h{horizon}.png", dpi=180)
    plt.close(fig)


def plot_training_curve(history: pd.DataFrame, output_dir: Path, model: str, horizon: int) -> None:
    subset = history[(history["model"].eq(model)) & (history["horizon"].eq(horizon))]
    if subset.empty:
        return
    grouped = (
        subset.groupby("epoch", as_index=False)
        .agg(
            val_mse_mean=("val_mse", "mean"),
            val_mse_std=("val_mse", "std"),
            val_mae_mean=("val_mae", "mean"),
            val_mae_std=("val_mae", "std"),
            train_loss_mean=("train_loss_scaled", "mean"),
        )
        .sort_values("epoch")
    )
    epochs = grouped["epoch"].to_numpy()
    mse_mean = grouped["val_mse_mean"].to_numpy()
    mse_std = grouped["val_mse_std"].fillna(0).to_numpy()
    mae_mean = grouped["val_mae_mean"].to_numpy()
    mae_std = grouped["val_mae_std"].fillna(0).to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.1))
    axes[0].plot(epochs, mse_mean, color="#2563EB", linewidth=1.8)
    axes[0].fill_between(epochs, mse_mean - mse_std, mse_mean + mse_std, color="#2563EB", alpha=0.16)
    axes[0].set_title("Validation MSE")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE")
    axes[0].grid(alpha=0.25)

    axes[1].plot(epochs, mae_mean, color="#059669", linewidth=1.8)
    axes[1].fill_between(epochs, mae_mean - mae_std, mae_mean + mae_std, color="#059669", alpha=0.16)
    axes[1].set_title("Validation MAE")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MAE")
    axes[1].grid(alpha=0.25)

    fig.suptitle(f"{MODEL_LABELS[model]} - {horizon}-day training curves")
    fig.tight_layout()
    fig.savefig(output_dir / f"training_{model}_h{horizon}.png", dpi=180)
    plt.close(fig)


def plot_daily_series(daily: pd.DataFrame, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 3.2))
    daily["global_active_power"].plot(ax=ax, color="#2563EB", linewidth=0.9)
    ax.axvline(daily.index[int(len(daily) * 0.70)], color="#DC2626", linestyle="--", linewidth=1)
    ax.set_title("Daily global active power after aggregation")
    ax.set_xlabel("Date")
    ax.set_ylabel("daily sum")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    metrics_dir = ROOT / "outputs" / "metrics"
    figure_dir = ROOT / "outputs" / "figures"
    prediction_dir = ROOT / "outputs" / "predictions"
    for path in [metrics_dir, figure_dir, prediction_dir]:
        path.mkdir(parents=True, exist_ok=True)

    data = prepare_data(ROOT, include_weather=not args.no_weather)
    plot_daily_series(data.daily, figure_dir / "daily_power_series.png")

    horizons = [int(item.strip()) for item in args.horizons.split(",") if item.strip()]
    models = [item.strip() for item in args.models.split(",") if item.strip()]
    unknown = sorted(set(models) - set(MODEL_LABELS))
    if unknown:
        raise ValueError(f"Unknown models in --models: {unknown}")
    runs = args.runs
    epochs = args.epochs
    if args.fast:
        horizons = [90]
        models = ["lstm"]
        runs = min(runs, 1)
        epochs = min(epochs, 2)

    rows = []
    history_rows = []
    total = len(horizons) * len(models) * runs
    with tqdm(total=total, desc="Experiments") as bar:
        for horizon in horizons:
            train_ds, test_ds, _scaler, meta = make_window_arrays(data, horizon=horizon)
            output_dates = data.daily.index[data.split_index : data.split_index + horizon]
            logging.info(
                "horizon=%s, train_windows=%s, test_windows=%s, features=%s",
                horizon,
                meta["n_train"],
                meta["n_test"],
                meta["n_features"],
            )
            for model in models:
                for run_idx in range(runs):
                    seed = 2026 + run_idx
                    result = train_one(
                        model,
                        horizon,
                        seed,
                        train_ds,
                        test_ds,
                        target_mean=meta["target_mean"],
                        target_scale=meta["target_scale"],
                        epochs=epochs,
                        batch_size=args.batch_size,
                        device=args.device,
                    )
                    rows.append(
                        {
                            "horizon": horizon,
                            "model": model,
                            "seed": seed,
                            "mse": result.mse,
                            "mae": result.mae,
                            "best_val_loss": result.best_val_loss,
                            "epochs_run": result.epochs_run,
                            "n_train_windows": meta["n_train"],
                            "n_test_windows": meta["n_test"],
                        }
                    )
                    history = result.history.copy()
                    history.insert(0, "seed", seed)
                    history.insert(0, "model", model)
                    history.insert(0, "horizon", horizon)
                    history_rows.append(history)
                    history.to_csv(
                        metrics_dir / f"history_{model}_h{horizon}_seed{seed}.csv",
                        index=False,
                    )
                    if run_idx == 0:
                        np.savez_compressed(
                            prediction_dir / f"{model}_h{horizon}_seed{seed}.npz",
                            y_true=result.y_true,
                            y_pred=result.y_pred,
                            dates=np.asarray(output_dates.strftime("%Y-%m-%d"), dtype="U10"),
                        )
                    bar.update(1)

    all_runs = pd.DataFrame(rows)
    all_runs.to_csv(metrics_dir / "all_runs.csv", index=False)
    history_all = pd.concat(history_rows, ignore_index=True) if history_rows else pd.DataFrame()
    history_all.to_csv(metrics_dir / "history_all.csv", index=False)
    summary = (
        all_runs.groupby(["horizon", "model"], as_index=False)
        .agg(
            mse_mean=("mse", "mean"),
            mse_std=("mse", "std"),
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
            epochs_mean=("epochs_run", "mean"),
        )
        .sort_values(["horizon", "mae_mean"])
    )
    summary.to_csv(metrics_dir / "summary.csv", index=False)
    plot_metric_table(summary, figure_dir / "metrics_summary.png")
    for horizon in horizons:
        plot_curves(prediction_dir, figure_dir, horizon, models)
        for model in models:
            plot_prediction_single(prediction_dir, figure_dir, model, horizon)
            plot_training_curve(history_all, figure_dir, model, horizon)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
