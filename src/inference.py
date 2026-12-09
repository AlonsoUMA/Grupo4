
from pathlib import Path
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "modelos" / "mejor_modelo.joblib"

FEATURES = [
    "linea_produccion",
    "turno",
    "temperatura_c",
    "presion_bar",
    "velocidad_unidades_h",
    "humedad_pct",
    "vibracion_mm_s",
    "horas_operacion_maquina",
    "dias_desde_mantenimiento",
    "experiencia_operador",
]


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo: {MODEL_PATH}"
        )

    bundle = joblib.load(MODEL_PATH)

    if not isinstance(bundle, dict) or "pipeline" not in bundle:
        raise ValueError(
            "El archivo no contiene el pipeline esperado."
        )

    return bundle


def prepare_input(records):
    if not records:
        raise ValueError("Debe proporcionar al menos un registro.")

    data = pd.DataFrame(records)

    missing = [col for col in FEATURES if col not in data.columns]
    extra = [col for col in data.columns if col not in FEATURES]

    if missing or extra:
        raise ValueError(
            f"Columnas faltantes: {missing}. "
            f"Columnas adicionales: {extra}."
        )

    return data[FEATURES]


def predict_records(bundle, records):
    data = prepare_input(records)

    pipeline = bundle["pipeline"]

    predictions = pipeline.predict(data)

    probabilities = None

    if hasattr(pipeline, "predict_proba"):
        probabilities = pipeline.predict_proba(data)[:, 1]

    results = []

    for i, prediction in enumerate(predictions):
        result = {
            "prediccion": int(prediction),
            "clasificacion": (
                "Defectuoso"
                if int(prediction) == 1
                else "Conforme"
            )
        }

        if probabilities is not None:
            result["probabilidad_defecto"] = float(probabilities[i])

        results.append(result)

    return results
