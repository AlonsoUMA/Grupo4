
import json
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

LOG_PATH = (
    BASE_DIR
    / "reports"
    / "monitoring"
    / "predicciones.jsonl"
)


def log_prediction(inputs, result):

    LOG_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    event = {
        "fecha": datetime.now(timezone.utc).isoformat(),
        "entrada": inputs,
        "resultado": result
    }

    with open(LOG_PATH, "a", encoding="utf-8") as file:
        file.write(
            json.dumps(event, ensure_ascii=False) + "\n"
        )
