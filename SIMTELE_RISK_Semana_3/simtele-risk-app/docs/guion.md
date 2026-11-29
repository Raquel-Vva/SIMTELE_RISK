---
title: "SIMTELE-RISK · Guion explicativo (Semana 1)"
lang: es
---

**Duración estimada:** 10 a 12 minutos. **Material de apoyo:** la página `frontend/index.html` abierta en el navegador y el informe. Entre corchetes, lo que se muestra en pantalla.

# 1. Apertura (1 min)

[Pantalla: encabezado de SIMTELE-RISK con el teleférico animado.]

"Buenos días. Les presentamos SIMTELE-RISK, un simulador de riesgo para un sistema de transporte por cable de alta montaña, como Mi Teleférico. La pregunta que guía el proyecto es esta: *¿cuándo podemos confiar en un resultado numérico?* Para responderla construimos cuatro modelos físicos, una teoría de errores común a todos y tres escenarios: normal, estrés y mal condicionado."

"Todo lo que van a ver sale de ejecutar el código del repositorio con semilla fija, así que se puede reproducir."

# 2. Los cuatro módulos (3 min)

[Pantalla: las cuatro tarjetas del Inicio. Abrir cada una brevemente.]

**Módulo 1 · Detención de emergencia.** "Modelamos la cabina con dos ecuaciones: la posición cambia con la velocidad, y la velocidad cae por un freno constante más un término viscoso. Tiene solución exacta, y con eso medimos el error de RK2 y RK4. El resultado clave: si la velocidad inicial pasa de 5 a 12 metros por segundo, la distancia total de detención sube de 11.95 a 53.15 metros, 4.4 veces más."

**Módulo 2 · Deterioro y mantenimiento.** "El desgaste de poleas crece con el tiempo según un polinomio. Calibramos sus cuatro coeficientes resolviendo un sistema A·x = b de 4×4, y luego buscamos cuándo el desgaste llega al umbral de inspección del 12 %. Con los datos sintéticos obtenemos unas 3 650 horas, con un error de pocas horas."

**Módulo 3 · Oscilaciones por viento.** "La cabina es un oscilador forzado y amortiguado. Con viento de 20 km/h oscila unos 5 centímetros. Con 80 km/h en resonancia llega a 2.45 metros. La amortiguación es lo único que limita esa amplitud."

**Módulo 4 · Reconstrucción de señales.** "Si un sensor pierde datos, ¿cómo los recuperamos? Quitamos puntos de una señal conocida y comparamos polinomio de Lagrange, polinomio de Newton y splines cúbicos."

# 3. Teoría de errores (1.5 min)

[Pantalla: sección «Cinco métricas».]

"Medimos todo con cinco métricas: error absoluto, relativo y porcentual; el residual, que dice cuánto se cumplen las ecuaciones; y el número de condición, que dice cuánto amplifica el sistema los errores en los datos. La relación que importa es esta: el error relativo puede ser hasta κ veces el residual relativo. Si κ es chico, el residual es confiable; si es grande, no."

# 4. Sistemas lineales: el resultado central (3 min)

[Pantalla: panel «Sistemas lineales», pestaña Normal.]

"Resolvimos el mismo sistema SPD de 4×4 con cuatro métodos. En el caso normal, Jacobi necesita 18 iteraciones, Gauss-Seidel 7, el Gradiente Conjugado 4, y LU resuelve en un paso. El Gradiente Conjugado converge en cuatro porque, en teoría, termina en a lo sumo n pasos para una matriz n×n."

[Pantalla: pestaña Estrés.]

"Si endurecemos la tolerancia de 10⁻⁵ a 10⁻⁹, Jacobi pasa a 28 iteraciones y Gauss-Seidel a 11. Sigue siendo estable, solo cuesta más."

[Pantalla: pestaña Mal condicionado.]

"Aquí está lo más importante. Con la matriz de Hilbert, κ vale 28 mil. Jacobi diverge. Gauss-Seidel *cumple* la tolerancia del residual, pero su error real es 0.084: ocho mil veces mayor que el residual. Es decir, el residual dice que todo está bien y la respuesta está equivocada. LU y el Gradiente Conjugado siguen precisos."

"La lección: nunca reportar solo el residual. Hay que acompañarlo del número de condición."

# 5. Qué pasa en los otros módulos con mal condicionamiento (1 min)

"El mismo fenómeno aparece en los cuatro módulos, con distinta forma. En el frenado, con paso muy grande, RK2 diverge y RK4 es estable pero inexacto. En el viento, con casi nada de amortiguación y paso grande, RK2 duplica la amplitud real. En el desgaste, usar las horas sin escalar empeora el sistema: κ pasa de 83 a 114 mil. Y en reconstrucción, el polinomio de grado 27 amplifica un ruido de una milésima hasta un error de 87, mientras el spline se queda en 0.07."

# 6. Base de datos y repositorio (1 min)

[Pantalla: figura del DER y estructura del repositorio.]

"Para que cada experimento se pueda guardar, reiniciar, recuperar y reproducir, diseñamos seis tablas: caso de estudio, escenario, simulación, ejecución de método, iteración y resumen de resultado. El script SQL está en `database/schema.sql` y lo probamos guardando y recuperando los resultados. El repositorio se organiza en frontend, backend y database, con un README de ejecución."

# 7. Cierre (30 s)

"En resumen: el Gradiente Conjugado es el más eficiente para matrices SPD bien condicionadas; el residual por sí solo no basta cuando κ es grande; y en la operación real, la velocidad domina la distancia de seguridad y la amortiguación controla el riesgo por viento. Aclaramos que los parámetros son sintéticos: validan el comportamiento de los métodos, no la operación real de Mi Teleférico. Muchas gracias."

# Preguntas probables y respuestas cortas

| Pregunta | Respuesta |
|---|---|
| ¿Por qué el Gradiente Conjugado y no solo LU? | LU es exacto para 4×4, pero su costo crece como n³; CG solo usa productos matriz-vector y es la opción para matrices grandes y dispersas. |
| ¿Por qué Jacobi diverge? | Converge si el radio espectral de su matriz de iteración es menor que 1; la matriz de Hilbert no es diagonalmente dominante y ese radio supera 1. |
| ¿El residual pequeño no garantiza un error pequeño? | Solo cuando κ(A) es pequeño: el error relativo puede llegar a κ(A) veces el residual relativo. |
| ¿Por qué RK4 y no solo RK2? | RK4 tiene error de orden h⁴ frente a h² de RK2: en el frenado normal 3·10⁻⁷ % contra 10⁻² %. |
| ¿Los datos son reales? | No: son sintéticos y se declara así; sirven para validar los métodos con solución conocida. |
| ¿Cómo se reproduce todo? | `python backend/run_experiments.py`, con semilla 2026. |
