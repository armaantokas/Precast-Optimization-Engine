import pickle
import numpy as np
from utils.ml_pipeline import feature_engineering


def load_model():
    return pickle.load(open("models/strength.pkl", "rb"))


def predict_strength(
    model,
    cement_grade,
    cement_content,
    w_c_ratio,
    admixture,
    batch_variability,
    temp,
    humidity,
    curing,
    seasonal_factor,
    thickness,
    surface_area,
    mould_type,
    age
):
    features = feature_engineering(
        cement_grade,
        cement_content,
        w_c_ratio,
        admixture,
        batch_variability,
        temp,
        humidity,
        curing,
        seasonal_factor,
        thickness,
        surface_area,
        mould_type,
        age
    )

    return model.predict([features])[0]


def predict_curing_time(
    model,
    cement_grade,
    cement_content,
    w_c_ratio,
    admixture,
    batch_variability,
    temp,
    humidity,
    curing,
    seasonal_factor,
    thickness,
    surface_area,
    mould_type,
    target_strength
):
    for age in range(8, 150):
        strength = predict_strength(
            model,
            cement_grade,
            cement_content,
            w_c_ratio,
            admixture,
            batch_variability,
            temp,
            humidity,
            curing,
            seasonal_factor,
            thickness,
            surface_area,
            mould_type,
            age
        )

        if strength >= target_strength:
            return age

    return 150