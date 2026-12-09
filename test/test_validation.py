
import pytest

from src.data_validation import validate_record


REGISTRO = {
    "linea_produccion": "L1",
    "turno": "Manana",
    "temperatura_c": 75.0,
    "presion_bar": 5.2,
    "velocidad_unidades_h": 130.0,
    "humedad_pct": 50.0,
    "vibracion_mm_s": 1.8,
    "horas_operacion_maquina": 1200,
    "dias_desde_mantenimiento": 30,
    "experiencia_operador": "Intermedio"
}


def test_validacion_correcta():

    resultado = validate_record(REGISTRO)

    assert resultado["linea_produccion"] == "L1"


def test_columnas_faltantes():

    datos = dict(REGISTRO)
    datos.pop("presion_bar")

    with pytest.raises(ValueError):
        validate_record(datos)


def test_dato_no_numerico():

    datos = dict(REGISTRO)
    datos["temperatura_c"] = "caliente"

    with pytest.raises(ValueError):
        validate_record(datos)
