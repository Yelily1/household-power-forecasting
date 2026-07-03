from __future__ import annotations

import gzip
import json
import logging
import math
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset


LOGGER = logging.getLogger(__name__)

UCI_POWER_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00235/"
    "household_power_consumption.zip"
)
WEATHER_92_URL = (
    "https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/MENS/"
    "MENSQ_92_previous-1950-2024.csv.gz"
)

TARGET = "global_active_power"
POWER_SUM_COLUMNS = [
    "global_active_power",
    "global_reactive_power",
    "sub_metering_1",
    "sub_metering_2",
    "sub_metering_3",
]
POWER_MEAN_COLUMNS = ["voltage", "global_intensity"]
WEATHER_COLUMNS = ["RR", "NBJRR1", "NBJRR5", "NBJRR10", "NBJBROU"]
SCEAUX_LAT = 48.7786
SCEAUX_LON = 2.2906
WEATHER_MIN_MONTH_COVERAGE = 0.90


@dataclass(frozen=True)
class PreparedData:
    daily: pd.DataFrame
    train: pd.DataFrame
    test: pd.DataFrame
    feature_columns: list[str]
    target_column: str
    split_index: int
    metadata: dict[str, str | int | float]


class WindowDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = x.astype(np.float32)
        self.y = y.astype(np.float32)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, index: int):
        return self.x[index], self.y[index]


def download_file(url: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return destination
    LOGGER.info("Downloading %s", url)
    urllib.request.urlretrieve(url, destination)
    return destination


def load_power_data(raw_dir: Path) -> pd.DataFrame:
    zip_path = download_file(UCI_POWER_URL, raw_dir / "household_power_consumption.zip")
    txt_path = raw_dir / "household_power_consumption.txt"
    if not txt_path.exists():
        with zipfile.ZipFile(zip_path) as zf:
            zf.extract("household_power_consumption.txt", raw_dir)

    usecols = [
        "Date",
        "Time",
        "Global_active_power",
        "Global_reactive_power",
        "Voltage",
        "Global_intensity",
        "Sub_metering_1",
        "Sub_metering_2",
        "Sub_metering_3",
    ]
    df = pd.read_csv(
        txt_path,
        sep=";",
        usecols=usecols,
        na_values=["?"],
        low_memory=False,
    )
    df.columns = [
        "date",
        "time",
        "global_active_power",
        "global_reactive_power",
        "voltage",
        "global_intensity",
        "sub_metering_1",
        "sub_metering_2",
        "sub_metering_3",
    ]
    dt = pd.to_datetime(df["date"] + " " + df["time"], format="%d/%m/%Y %H:%M:%S")
    df = df.drop(columns=["date", "time"])
    df.index = dt
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def aggregate_daily_power(power: pd.DataFrame) -> pd.DataFrame:
    daily_sum = power[POWER_SUM_COLUMNS].resample("D").sum(min_count=1)
    daily_mean = power[POWER_MEAN_COLUMNS].resample("D").mean()
    daily = pd.concat([daily_sum, daily_mean], axis=1)
    daily["sub_metering_remainder"] = (
        daily["global_active_power"] * 1000.0 / 60.0
        - daily["sub_metering_1"]
        - daily["sub_metering_2"]
        - daily["sub_metering_3"]
    )
    daily = daily.interpolate(method="time").ffill().bfill()
    return daily


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    return 2.0 * radius * math.asin(math.sqrt(a))


def load_weather_data(raw_dir: Path, date_index: pd.DatetimeIndex) -> pd.DataFrame:
    weather_path = download_file(WEATHER_92_URL, raw_dir / "weather_92.csv.gz")
    with gzip.open(weather_path, "rt", encoding="utf-8", errors="replace") as fh:
        weather = pd.read_csv(fh, sep=";", low_memory=False)

    required = ["NUM_POSTE", "NOM_USUEL", "AAAAMM", *WEATHER_COLUMNS]
    missing = [c for c in required if c not in weather.columns]
    if missing:
        raise ValueError(f"Weather file lacks columns: {missing}")

    months = pd.period_range(date_index.min(), date_index.max(), freq="M")
    month_values = {int(m.strftime("%Y%m")) for m in months}
    expected_months = len(month_values)
    candidate = weather[weather["AAAAMM"].isin(month_values)].copy()
    if candidate.empty:
        raise ValueError("No weather rows match the power-data period.")

    station_rows = []
    for (station_id, station_name), group in candidate.groupby(["NUM_POSTE", "NOM_USUEL"]):
        unique_months = group.drop_duplicates("AAAAMM")
        lat = float(unique_months["LAT"].iloc[0])
        lon = float(unique_months["LON"].iloc[0])
        month_count = int(unique_months["AAAAMM"].nunique())
        non_missing = int(unique_months[WEATHER_COLUMNS].notna().sum().sum())
        station_rows.append(
            {
                "station_id": station_id,
                "station_name": station_name,
                "lat": lat,
                "lon": lon,
                "month_count": month_count,
                "non_missing": non_missing,
                "distance_km": haversine_km(SCEAUX_LAT, SCEAUX_LON, lat, lon),
            }
        )
    stations = pd.DataFrame(station_rows)
    minimum_months = math.ceil(expected_months * WEATHER_MIN_MONTH_COVERAGE)
    eligible = stations[stations["month_count"].ge(minimum_months)].copy()
    if eligible.empty:
        eligible = stations.copy()
    eligible = eligible.sort_values(
        ["distance_km", "month_count", "non_missing"],
        ascending=[True, False, False],
    )
    selected = eligible.iloc[0]
    station_id = selected["station_id"]
    station_name = selected["station_name"]
    station = candidate[candidate["NUM_POSTE"].eq(station_id)].copy()
    station = station.sort_values("AAAAMM")
    LOGGER.info(
        "Using weather station %s (%s), %.2f km from Sceaux, %s/%s months",
        station_name,
        station_id,
        selected["distance_km"],
        int(selected["month_count"]),
        expected_months,
    )

    weather_daily = pd.DataFrame(index=date_index)
    weather_daily["AAAAMM"] = weather_daily.index.strftime("%Y%m").astype(int)
    station = station[["AAAAMM", *WEATHER_COLUMNS]].drop_duplicates("AAAAMM")
    for col in WEATHER_COLUMNS:
        station[col] = pd.to_numeric(station[col], errors="coerce")

    fallback = candidate[["AAAAMM", *WEATHER_COLUMNS]].copy()
    for col in WEATHER_COLUMNS:
        fallback[col] = pd.to_numeric(fallback[col], errors="coerce")
    fallback = fallback.groupby("AAAAMM")[WEATHER_COLUMNS].median()
    station = station.set_index("AAAAMM").reindex(sorted(month_values))
    station[WEATHER_COLUMNS] = station[WEATHER_COLUMNS].fillna(fallback)
    for col in WEATHER_COLUMNS:
        station[col] = station[col].fillna(fallback[col].median()).fillna(0.0)
    station = station.reset_index(names="AAAAMM")
    merged = weather_daily.merge(station, on="AAAAMM", how="left").set_index(date_index)
    merged = merged.drop(columns=["AAAAMM"])
    merged["RR"] = merged["RR"] / 10.0
    merged = merged.interpolate().ffill().bfill()
    merged["weather_station"] = f"{station_name} ({station_id})"
    merged["weather_station_distance_km"] = float(selected["distance_km"])
    merged["weather_station_month_count"] = int(selected["month_count"])
    return merged


def add_calendar_features(daily: pd.DataFrame) -> pd.DataFrame:
    enriched = daily.copy()
    dayofyear = enriched.index.dayofyear.to_numpy()
    weekday = enriched.index.weekday.to_numpy()
    month = enriched.index.month.to_numpy()
    enriched["dayofyear_sin"] = np.sin(2 * np.pi * dayofyear / 365.25)
    enriched["dayofyear_cos"] = np.cos(2 * np.pi * dayofyear / 365.25)
    enriched["weekday_sin"] = np.sin(2 * np.pi * weekday / 7)
    enriched["weekday_cos"] = np.cos(2 * np.pi * weekday / 7)
    enriched["month_sin"] = np.sin(2 * np.pi * month / 12)
    enriched["month_cos"] = np.cos(2 * np.pi * month / 12)
    return enriched


def prepare_data(
    root: Path,
    split_ratio: float = 0.70,
    include_weather: bool = True,
) -> PreparedData:
    raw_dir = root / "data" / "raw"
    processed_dir = root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    power = load_power_data(raw_dir)
    daily = aggregate_daily_power(power)

    if include_weather:
        try:
            weather = load_weather_data(raw_dir, daily.index)
            station_label = weather["weather_station"].iloc[0]
            station_distance = float(weather["weather_station_distance_km"].iloc[0])
            station_month_count = int(weather["weather_station_month_count"].iloc[0])
            weather = weather.drop(
                columns=[
                    "weather_station",
                    "weather_station_distance_km",
                    "weather_station_month_count",
                ]
            )
            daily = pd.concat([daily, weather], axis=1)
            LOGGER.info("Merged weather features from %s", station_label)
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Weather features skipped: %s", exc)
            station_label = "not used"
            station_distance = float("nan")
            station_month_count = 0
    else:
        station_label = "not used"
        station_distance = float("nan")
        station_month_count = 0

    daily = add_calendar_features(daily)
    daily.index.name = "date"
    daily = daily.interpolate().ffill().bfill()

    split_index = int(len(daily) * split_ratio)
    split_index = max(455, min(split_index, len(daily) - 455))

    train = daily.iloc[:split_index].copy()
    test = daily.iloc[split_index:].copy()

    daily.to_csv(processed_dir / "daily_power_weather.csv")
    train.to_csv(processed_dir / "train.csv")
    test.to_csv(processed_dir / "test.csv")
    test.to_csv(processed_dir / "tes.csv")

    metadata = {
        "power_source": "UCI Individual household electric power consumption",
        "power_location": "Sceaux, France",
        "weather_source": "Meteo-France MENSQ_92_previous-1950-2024.csv.gz",
        "weather_department": "Hauts-de-Seine (92)",
        "weather_station": station_label,
        "weather_station_distance_km": station_distance,
        "weather_station_month_count": station_month_count,
        "expected_weather_months": len(pd.period_range(daily.index.min(), daily.index.max(), freq="M")),
        "split_ratio": split_ratio,
    }
    (processed_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    feature_columns = [TARGET] + [c for c in daily.columns if c != TARGET]
    return PreparedData(
        daily=daily,
        train=train,
        test=test,
        feature_columns=feature_columns,
        target_column=TARGET,
        split_index=split_index,
        metadata=metadata,
    )


def make_window_arrays(
    data: PreparedData,
    horizon: int,
    input_len: int = 90,
) -> tuple[WindowDataset, WindowDataset, StandardScaler, dict[str, float]]:
    ordered = data.daily[data.feature_columns].copy()
    train_values = ordered.iloc[: data.split_index].values
    scaler = StandardScaler()
    scaler.fit(train_values)
    scaled = scaler.transform(ordered.values)
    target_idx = data.feature_columns.index(data.target_column)

    train_x, train_y = [], []
    last_train_start = data.split_index - input_len - horizon
    for start in range(last_train_start + 1):
        end = start + input_len
        out_end = end + horizon
        train_x.append(scaled[start:end])
        train_y.append(scaled[end:out_end, target_idx])

    test_x, test_y = [], []
    first_test_start = data.split_index - input_len
    last_test_start = len(ordered) - input_len - horizon
    for start in range(first_test_start, last_test_start + 1):
        end = start + input_len
        out_end = end + horizon
        test_x.append(scaled[start:end])
        test_y.append(scaled[end:out_end, target_idx])

    meta = {
        "target_mean": float(scaler.mean_[target_idx]),
        "target_scale": float(scaler.scale_[target_idx]),
        "n_features": len(data.feature_columns),
        "n_train": len(train_x),
        "n_test": len(test_x),
    }
    return (
        WindowDataset(np.asarray(train_x), np.asarray(train_y)),
        WindowDataset(np.asarray(test_x), np.asarray(test_y)),
        scaler,
        meta,
    )


def inverse_target(values: np.ndarray, target_mean: float, target_scale: float) -> np.ndarray:
    return values * target_scale + target_mean
