"""Generate synthetic safe CSV test datasets for AI Model Data Poisoning Detection."""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_clean_dataset(n_rows: int = 500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_normal = int(n_rows * 0.65)
    n_susp = n_rows - n_normal

    normal = pd.DataFrame(
        {
            "login_hour": np.clip(rng.normal(13.5, 3.0, n_normal), 6, 22).round(2),
            "failed_attempts": np.clip(rng.poisson(0.6, n_normal), 0, 3),
            "packet_rate": np.clip(rng.normal(120, 22, n_normal), 50, 210).round(2),
            "session_duration": np.clip(rng.normal(45, 12, n_normal), 10, 95).round(2),
            "bytes_sent": np.clip(rng.normal(2400, 500, n_normal), 800, 4200).round(2),
            "geo_distance_km": np.clip(rng.normal(18, 12, n_normal), 0, 65).round(2),
            "device_type": rng.choice(["desktop", "laptop", "mobile"], n_normal, p=[0.45, 0.35, 0.20]),
            "protocol": rng.choice(["HTTPS", "SSH", "VPN"], n_normal, p=[0.65, 0.20, 0.15]),
            "label": 0,
        }
    )

    susp = pd.DataFrame(
        {
            "login_hour": np.clip(rng.normal(2.8, 1.4, n_susp), 0, 6).round(2),
            "failed_attempts": np.clip(rng.poisson(6.5, n_susp), 4, 12),
            "packet_rate": np.clip(rng.normal(380, 45, n_susp), 250, 520).round(2),
            "session_duration": np.clip(rng.normal(12, 5, n_susp), 1, 28).round(2),
            "bytes_sent": np.clip(rng.normal(9200, 1200, n_susp), 5800, 13000).round(2),
            "geo_distance_km": np.clip(rng.normal(480, 90, n_susp), 240, 760).round(2),
            "device_type": rng.choice(["desktop", "laptop", "mobile"], n_susp, p=[0.30, 0.30, 0.40]),
            "protocol": rng.choice(["HTTPS", "SSH", "VPN"], n_susp, p=[0.30, 0.50, 0.20]),
            "label": 1,
        }
    )

    df = pd.concat([normal, susp], ignore_index=True)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def generate_modified_dataset(clean_df: pd.DataFrame, seed: int = 99) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = clean_df.copy()

    # 1. Inject statistical extreme outliers (18 records)
    outlier_idx = rng.choice(df.index, size=18, replace=False)
    for idx in outlier_idx[:9]:
        df.loc[idx, "packet_rate"] = round(float(rng.uniform(1600, 3200)), 2)
        df.loc[idx, "bytes_sent"] = round(float(rng.uniform(45000, 98000)), 2)
        df.loc[idx, "geo_distance_km"] = round(float(rng.uniform(4500, 12000)), 2)
    for idx in outlier_idx[9:]:
        df.loc[idx, "failed_attempts"] = int(rng.integers(45, 95))
        df.loc[idx, "session_duration"] = round(float(rng.uniform(400, 820)), 2)

    # 2. Inject label flips in clean dense clusters (38 records)
    remaining_idx = [i for i in df.index if i not in set(outlier_idx)]
    flip_idx = rng.choice(remaining_idx, size=38, replace=False)
    df.loc[flip_idx, "label"] = 1 - df.loc[flip_idx, "label"]

    # 3. Inject rare categorical anomalies (4 records)
    rare_idx = rng.choice([i for i in remaining_idx if i not in set(flip_idx)], size=4, replace=False)
    df.loc[rare_idx[:2], "protocol"] = "TELNET_LEGACY"
    df.loc[rare_idx[2:], "device_type"] = "unmanaged_iot"

    # 4. Inject missing values & invalid numeric token (6 records)
    miss_idx = rng.choice([i for i in remaining_idx if i not in set(flip_idx) and i not in set(rare_idx)], size=6, replace=False)
    df.loc[miss_idx[:3], "packet_rate"] = np.nan
    df.loc[miss_idx[:2], "bytes_sent"] = np.nan
    df.loc[miss_idx[3:], "geo_distance_km"] = np.nan

    # 5. Inject exact duplicate bursts (16 extra duplicate rows)
    dup_samples = df.iloc[[5, 12, 24, 33]].copy()
    dup_burst = pd.concat([dup_samples] * 4, ignore_index=True)

    # 6. Inject conflicting label duplicates (same features, opposite label)
    conflict_base = df.iloc[[40, 41, 42, 43, 44, 45, 46, 47]].copy()
    conflict_flipped = conflict_base.copy()
    conflict_flipped["label"] = 1 - conflict_flipped["label"]

    final_df = pd.concat([df, dup_burst, conflict_flipped], ignore_index=True)
    # Mix one invalid text value safely into object column copy for data-type validation showcase
    final_df["session_duration"] = final_df["session_duration"].astype(object)
    final_df.loc[15, "session_duration"] = "ERR_VAL"
    final_df.loc[16, "session_duration"] = "N/A_BAD"

    return final_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "dataset"
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_df = generate_clean_dataset()
    modified_df = generate_modified_dataset(clean_df)
    clean_df.to_csv(out_dir / "sample_clean.csv", index=False)
    modified_df.to_csv(out_dir / "sample_modified.csv", index=False)
    print(f"Generated sample_clean.csv ({len(clean_df)} rows) and sample_modified.csv ({len(modified_df)} rows).")


if __name__ == "__main__":
    main()
