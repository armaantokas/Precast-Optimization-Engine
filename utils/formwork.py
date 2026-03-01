import pandas as pd
import numpy as np

def load_boq():
    df = pd.read_csv("data/boq_formwork.csv")
    df["mould_id"] = df[["length","width","height"]].astype(str).agg("-".join, axis=1)
    return df


# 1️⃣ Reuse Efficiency Score
def reuse_efficiency(df):
    total_elements = df["quantity"].sum()
    unique_moulds = df["mould_id"].nunique()
    score = total_elements / unique_moulds
    return round(score, 2)


# 2️⃣ Setup Reduction Percentage
def setup_reduction(df):
    original_setups = len(df) - 1
    
    optimized = df.sort_values("mould_id")
    optimized_setups = (
        optimized["mould_id"] != optimized["mould_id"].shift()
    ).sum() - 1

    reduction = (original_setups - optimized_setups) / original_setups * 100
    return round(reduction, 2)


# 3️⃣ Heatmap Data (Mould Usage)
def mould_usage_matrix(df):
    usage = df.groupby("mould_id")["quantity"].sum().reset_index()
    return usage


# 4️⃣ Kitting List Per Batch
def generate_kitting(df):
    optimized = df.sort_values("mould_id")
    batches = optimized.groupby("mould_id")
    kitting = []

    for mould, group in batches:
        total_qty = group["quantity"].sum()
        kitting.append({
            "mould_id": mould,
            "elements": list(group["element_id"]),
            "total_quantity": total_qty
        })

    return pd.DataFrame(kitting)


# 5️⃣ Inventory Reduction Estimation
def inventory_reduction(df):
    unique_moulds = df["mould_id"].nunique()
    total_elements = len(df)

    baseline_inventory = total_elements
    optimized_inventory = unique_moulds

    reduction = (baseline_inventory - optimized_inventory) / baseline_inventory * 100
    return round(reduction, 2)