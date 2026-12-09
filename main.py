"""Punto de entrada del proyecto final de Machine Learning - Grupo 4."""

from src import eda, evaluation, preprocessing, training, visualization
from src.config import RESULTS_DIR, crear_directorios


def main() -> None:
    crear_directorios()

    print("=" * 80)
    print("PROYECTO FINAL MACHINE LEARNING - GRUPO 4")
    print("Predicción de productos defectuosos")
    print("=" * 80)

    df = eda.cargar_datos()
    resumen_eda = eda.run_eda(df)
    (RESULTS_DIR / "eda_resumen.txt").write_text(resumen_eda, encoding="utf-8")

    X, y = preprocessing.separar_xy(df)
    X_train, X_test, y_train, y_test = preprocessing.dividir_datos(X, y)

    resumen_split = preprocessing.resumen_split(y_train, y_test)
    print("\n" + "=" * 80)
    print("DIVISIÓN DE DATOS")
    print("=" * 80)
    print(resumen_split)
    (RESULTS_DIR / "resumen_split.txt").write_text(resumen_split, encoding="utf-8")

    y_train_smotenc = preprocessing.obtener_distribucion_smotenc(X_train, y_train)
    conteo_smotenc = y_train_smotenc.value_counts().sort_index()
    print(
        "\nDistribución del conjunto de entrenamiento después de SMOTENC: "
        f"clase 0={int(conteo_smotenc.get(0, 0)):,}, "
        f"clase 1={int(conteo_smotenc.get(1, 0)):,}"
    )
    visualization.plot_distribucion_clases_smotenc(y_train, y_train_smotenc)

    print("\n" + "=" * 80)
    print("ENTRENAMIENTO Y EVALUACIÓN DE LOS 10 EXPERIMENTOS")
    print("=" * 80)
    resultados = training.ejecutar_experimentos(
        X_train,
        y_train,
        X_test,
        y_test,
    )

    comparacion, metricas_long = evaluation.consolidar_resultados(resultados)
    delta = evaluation.guardar_resultados(comparacion, metricas_long, resultados)

    mejores = evaluation.obtener_mejores(comparacion)
    mejor_principal = evaluation.seleccionar_mejor_modelo(comparacion)
    ruta_modelo = evaluation.guardar_mejor_modelo(resultados, mejor_principal)

    visualization.generar_graficos_comparativos(
        comparacion,
        resultados,
        y_test,
        delta,
    )
    ruta_conclusiones = evaluation.generar_conclusiones(
        comparacion,
        delta,
        mejores,
        mejor_principal,
    )

    print("\n" + "=" * 80)
    print("TABLA COMPARATIVA DE LOS 10 EXPERIMENTOS")
    print("=" * 80)
    print(comparacion.to_string(index=False))

    print("\n" + "=" * 80)
    print("ARCHIVOS GENERADOS")
    print("=" * 80)
    print(f"Comparación de modelos: {RESULTS_DIR / 'comparacion_modelos.csv'}")
    print(f"Métricas detalladas:    {RESULTS_DIR / 'metricas_modelos.csv'}")
    print(f"Reportes:               {RESULTS_DIR / 'reportes_clasificacion.txt'}")
    print(f"Conclusiones:           {ruta_conclusiones}")
    print(f"Modelo seleccionado:    {ruta_modelo}")
    print(f"Gráficos:               {RESULTS_DIR / 'graficos'}")


if __name__ == "__main__":
    main()
