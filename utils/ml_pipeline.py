import numpy as np

def encode_cement_grade(grade):
    return {"OPC 43": 1, "OPC 53": 2, "PPC": 3}[grade]

def encode_mould_type(mould):
    return {"Steel": 1, "Aluminium": 2, "Timber": 3}[mould]

def encode_curing(curing):
    return 1 if curing == "Accelerated" else 0

def feature_engineering(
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
    grade_encoded = encode_cement_grade(cement_grade)
    mould_encoded = encode_mould_type(mould_type)
    curing_flag = encode_curing(curing)

    maturity = age * (temp / 30)
    geometry_effect = thickness / 300
    env_norm = (temp/30) * (humidity/70)

    return [
        grade_encoded,
        cement_content,
        w_c_ratio,
        admixture,
        batch_variability,
        temp,
        humidity,
        curing_flag,
        seasonal_factor,
        thickness,
        surface_area,
        mould_encoded,
        geometry_effect,
        maturity,
        age
    ]