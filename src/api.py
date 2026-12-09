
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .inference import load_model, predict_records
from .data_validation import validate_record
from .monitor import log_prediction


class ProductInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    linea_produccion: str
    turno: str
    temperatura_c: float
    presion_bar: float
    velocidad_unidades_h: float
    humedad_pct: float
    vibracion_mm_s: float
    horas_operacion_maquina: float
    dias_desde_mantenimiento: float
    experiencia_operador: str


class BatchInput(BaseModel):
    registros: list[ProductInput] = Field(
        min_length=1,
        max_length=500
    )


@asynccontextmanager
async def lifespan(app: FastAPI):

    try:
        app.state.bundle = load_model()
        app.state.model_error = None

    except Exception as exc:
        app.state.bundle = None
        app.state.model_error = str(exc)

    yield


app = FastAPI(
    title="Grupo 4 - Producción",
    description="API de predicción de productos defectuosos",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/")
def home():

    return {
        "proyecto": "Grupo 4 - Producción",
        "objetivo": "Predicción de productos defectuosos",
        "documentacion": "/docs"
    }


@app.get("/health")
def health():

    if app.state.bundle is None:
        raise HTTPException(
            status_code=503,
            detail=app.state.model_error
        )

    return {
        "estado": "Funcionando",
        "modelo": app.state.bundle.get("modelo"),
        "tratamiento": app.state.bundle.get("tratamiento")
    }


def ejecutar_predicciones(records):

    if app.state.bundle is None:
        raise HTTPException(
            status_code=503,
            detail="El modelo no está disponible."
        )

    try:
        clean_records = [
            validate_record(record)
            for record in records
        ]

        results = predict_records(
            app.state.bundle,
            clean_records
        )

        for inputs, result in zip(clean_records, results):
            log_prediction(inputs, result)

        return results

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc)
        )


@app.post("/predict")
def predict(payload: ProductInput):

    result = ejecutar_predicciones([
        payload.model_dump()
    ])

    return result[0]


@app.post("/predict/batch")
def predict_batch(payload: BatchInput):

    results = ejecutar_predicciones([
        item.model_dump()
        for item in payload.registros
    ])

    return {
        "total": len(results),
        "predicciones": results
    }
