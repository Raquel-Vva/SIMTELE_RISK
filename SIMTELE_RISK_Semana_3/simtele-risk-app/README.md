# SIMTELE-RISK — Semana 3

Prototipo académico de simulación numérica para cuatro casos hipotéticos inspirados en un sistema de transporte por cable. Todos los parámetros y escenarios son sintéticos; el proyecto no se conecta a equipos reales ni describe fallas verificadas de Mi Teleférico.

## Estructura

- `frontend/index.html`: aplicación web local.
- `backend/frontend_template.html`: plantilla del frontend.
- `backend/build_frontend.py`: genera `frontend/index.html`.
- `backend/run_experiments.py`: ejecuta los cuatro módulos, el caso transversal de sistemas lineales y genera `backend/results.json`.
- `backend/metodos_numericos.py`: raíces, EDO, integración e interpolación.
- `backend/sistemas_lineales.py`: Jacobi, Gauss-Seidel, LU y gradiente conjugado.
- `backend/errores.py`: métricas de error, residuo, condición y sensibilidad.
- `database/schema.sql`: esquema SQLite.
- `database/simtele_risk.db`: base de datos de ejemplo con resultados persistidos.
- `figuras/`: gráficos y DER.
- `docs/`: informe de semana 3 y guion explicativo.

## Requisitos

- Python 3.10 o superior.
- Dependencias: NumPy.

Instalación:

```bash
python -m pip install -r backend/requirements.txt
```

## Ejecución

Desde la carpeta raíz del proyecto:

```bash
python backend/run_experiments.py
python backend/build_frontend.py
python verificar.py
```

Abrir `frontend/index.html` en un navegador. Para volver a ejecutar experimentos, `run_experiments.py` añade nuevas simulaciones al historial SQLite; si se desea una ejecución desde cero, realizar antes una copia de seguridad y eliminar `database/simtele_risk.db`. El script de experimentos recrea las tablas al inicializar si la base no existe.

## Validación de semana 3

La verificación local confirmó los cuatro módulos con escenarios NORMAL, ESTRÉS y MAL CONDICIONADO, más el caso transversal de sistemas lineales. La prueba de persistencia recupera una simulación desde SQLite sin recalcularla.

## Observaciones técnicas

1. En el módulo de deterioro, el código ajusta un modelo cúbico de cuatro coeficientes como extensión; la consigna oficial presenta un modelo cuadrático como referencia. La diferencia se declara en el informe y debe mantenerse explícita.
2. Los escenarios mal condicionados incluyen casos de no convergencia o error elevado. Son resultados válidos para analizar estabilidad, no deben ocultarse.
3. Los resultados son educativos y no constituyen recomendaciones operativas reales.
4. La consigna oficial indica un video de máximo 3 minutos; confirmar con la docente la discrepancia con notas grupales que mencionan 5 minutos.

## Entregables

- `docs/Entregable_Semana_3_SIMTELE_RISK.pdf`
- `docs/Entregable_Semana_3_SIMTELE_RISK.docx`
