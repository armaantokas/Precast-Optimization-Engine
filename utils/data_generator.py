import pandas as pd
import numpy as np

def generate_strength_data(n=2000):
    np.random.seed(42)

    data = {
        "cement_kg": np.random.uniform(300, 500, n),
        "water_kg": np.random.uniform(140, 220, n),
        "aggregate_kg": np.random.uniform(900, 1200, n),
        "temperature_C": np.random.uniform(20, 45, n),
        "humidity_percent": np.random.uniform(40, 90, n),
        "curing_method": np.random.choice([0, 1], n),  # 0 normal, 1 accelerated
        "age_hours": np.random.uniform(8, 120, n)
    }

    df = pd.DataFrame(data)

    df["strength_MPa"] = (
        (df["cement_kg"] / df["water_kg"]) * 6
        + 0.05 * df["age_hours"]
        + 0.2 * df["temperature_C"]
        + df["curing_method"] * 5
        + np.random.normal(0, 2, n)
    )

    return df

if __name__ == "__main__":
    df = generate_strength_data()
    df.to_csv("data/synthetic_strength_data.csv", index=False)