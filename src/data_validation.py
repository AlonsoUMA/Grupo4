
import math

CATEGORICAL_COLS = [
    "linea_produccion",
    "turno",
    "experiencia_operador"
]

NUMERIC_COLS = [
    "temperatura_c",
    "presion_bar",
    "velocidad_unidades_h",
    "humedad_pct",
    "vibracion_mm_s",
    "horas_operacion_maquina",
    "dias_desde_mantenimiento"
]


def validate_record(record):

    required = CATEGORICAL_COLS + NUMERIC_COLS

    missing = [col for col in required if col not in record]
    extra = [col for col in record if col not in required]

    if missing or extra:
        raise ValueError(
            f"Datos incorrectos. Faltantes: {missing}; "
            f"Adicionales: {extra}"
        )

    clean = {}

    for col in CATEGORICAL_COLS:
        value = record[col]

        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"{col} debe contener texto válido."
            )

        clean[col] = value

    for col in NUMERIC_COLS:
        value = record[col]

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                f"{col} debe ser numérico."
            )

        if not math.isfinite(float(value)):
            raise ValueError(
                f"{col} debe ser un número finito."
            )

        clean[col] = float(value)

    return clean
