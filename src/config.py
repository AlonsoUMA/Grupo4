"""Configuración central, rutas y constantes del proyecto."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "DataSet4.xlsx"
SHEET_NAME = "Produccion"

RESULTS_DIR = BASE_DIR / "resultados"
PLOTS_DIR = RESULTS_DIR / "graficos"
MODELS_DIR = BASE_DIR / "modelos"

TARGET = "producto_defectuoso"
POSITIVE_LABEL = 1
RANDOM_STATE = 42
TEST_SIZE = 0.20

CATEGORICAL_COLS = [
    "linea_produccion",
    "turno",
    "experiencia_operador",
]

NUMERIC_COLS = [
    "temperatura_c",
    "presion_bar",
    "velocidad_unidades_h",
    "humedad_pct",
    "vibracion_mm_s",
    "horas_operacion_maquina",
    "dias_desde_mantenimiento",
]

FEATURES = CATEGORICAL_COLS + NUMERIC_COLS

MODEL_NAMES = [
    "KNN",
    "Logistic Regression",
    "Decision Tree",
    "Random Forest",
    "SVM",
]

TREATMENTS = ["Ninguno", "SMOTENC"]

METRICAS = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-Score",
    "ROC-AUC",
    "PR-AUC",
]


def crear_directorios() -> None:
    """Crea las carpetas de salida si no existen."""
    for ruta in (RESULTS_DIR, PLOTS_DIR, MODELS_DIR):
        ruta.mkdir(parents=True, exist_ok=True)
