# Aprendizaje por refuerzo con restricciones de seguridad para el control de dispositivos de rehabilitación robótica

#### Alumno: Gonzalo Rosas Ortiz

#### Descripción

En el presente repositorio se presenta el código generado durante la elaboración del Trabajo de Fin de Máster. El trabajo realizado se centra en la comparación de los algoritmos PPO con penalización fija y PPO-Lagrangiano frente a un controlador PID en el seguimiento de una trayectoria de marcha sin superar límites de par, velocidad y rango articular.

## Qué incluye

El trabajo realizado en este TFM parte de una línea de investigación previa, por lo cual, los archivos que se exponen en este repositorio son los que se generaron en este trabajo. El código base relacionado al modelo de planta procede del TFM de J. P. Catota y no se redistribuye.

La carpeta debe conservar el nombre `exoeskeleton_2dof`, porque la planta se importa con él.
Antes de ejecutar, copie en `exoeskeleton_2dof/` estos módulos de la planta: `__init__.py`,
`controllers.py`, `dynamics.py`, `fractional.py`, `fuzzy.py`, `metrics.py`, `optimizers.py`,
`pybullet_plant.py`, `simulators.py` y `trajectory.py`.
`barrido_tc.py` usa además `outputs/trajectories/trajectory_fisiologica3.txt` de la planta.

## Instalación

Python 3.11.

    pip install -r requirements.txt

Los entrenamientos se ejecutaron en CPU.

## Archivos (`exoeskeleton_2dof/`)

| Tema                      | Archivos                                                                                                                                          |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| Entorno, límites y costo  | `entorno_exoesqueleto.py`, `exoesqueleto_omnisafe.py`, `limites.py`, `violaciones.py`, `check_exoesqueleto_env.py`                                |
| Trayectoria de referencia | `fourier.py`, `referencia.py`, `ajuste_coeficientes.py`, `coeficientes_fourier.json`, `zancada.py`, `dinamica_inversa.py`                         |
| PID                       | `barrido_tc.py`, `cualquiera_sin_rangos_tobillo.py`, `pid_600.py`, `metricas_extra.py`                                                            |
| Entrenamiento             | `entrenar_noche.py`, `entrenar_pen.py`, `entrenar_d15.py`, `viabilidad_term.py`, `viabilidad_lag.py`, `ev_log.py`                                 |
| Evaluación y tablas       | `evaluar.py`, `tablas_evaluacion.py`, `tabla_barrido_d.py`, `entren_barrido_d.py`, `tabla_lambda.py`, `extraer_rollouts.py`                       |
| Figuras                   | `figura1_presupuesto.py`, `figura_barrido_w.py`, `fig_entrenamiento_final_v2.py`, `fig_rmse_articulacion.py`, `fig_frontera_d.py`, `fig_sigma.py` |

## Detalle de cada archivo

- coeficientes_fourier.json archivo json con los primeros 6 armónicos para la trayectoria de marcha suave con series de Fourier.
- fourier.py ajusta los coeficientes, evalúa la serie y calcula sus derivadas bajo demanda.
- referencia.py archivo utilizado para generar la señal de referencia con duración de ciclo bajo demanda del usuario.
- limites.py archivo que contiene los límites de seguridad y topes que se utilizan en el ambiente virtual.
- entorno_exoesqueleto.py entorno personalizado del exoesqueleto en gymnasium.
- check_exoesqueleto_env.py evalúa el ambiente personalizado para el exoesqueleto.
- exoesqueleto_omnisafe.py toma el entorno del exoesqueleto y lo trata como un CMDP mediante la librería OmniSafe.
- evaluar.py script utilizado para evaluar la política aprendida tras el entrenamiento, en este script se usan 30 episodios fijos para la evaluación y se miden los 3 ciclos completos (600 pasos).
- ajuste_coeficientes.py Archivo usado para la generación de los coeficientes utilizados en la señal de Fourier, genera el archivo coeficientes_fourier.json
- barrido_tc.py archivo utilizado para la comparación entre el PID con la referencia base de Catota con la nueva señal de referencia con T_c = [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]
- dinamica_inversa.py analiza la señal de marcha suave para obtener los valores máximos y mínimos del rango, par y variación de par articulares.
- zancada.py archivo generado para comprobar la frecuencia media en el conjunto de datos de Fukuchi.
- violaciones.py archivo utilizado para registrar las violaciones generadas en una simulación.
- requirements.txt archivo de dependencia para el entorno virtual del TFM.
- pid_600.py evalúa el PID durante 30 episodios de 600 pasos.
- metricas_extra.py calcula ISE, esfuerzo de control (J2), par pico y porcentaje de episodios sin violación.
- cualquiera_sin_rangos_tobillo.py cuenta los pasos con alguna violación sin considerar los límites de rango del tobillo.
- entrenar_noche.py entrena PPO-Lagrangiano con la semilla, los pasos y el límite d indicados (entrenamiento final y barrido de d).
- entrenar_pen.py entrena PPO con penalización fija con el peso w, la semilla y los pasos indicados (barrido de w y entrenamiento final).
- entrenar_d15.py entrena PPO-Lagrangiano con d = 15 y 10^6 pasos (barrido de presupuesto).
- viabilidad_term.py prueba de viabilidad de PPO penalizando solo la terminación del episodio.
- viabilidad_lag.py prueba de viabilidad de PPO-Lagrangiano con d = 15.
- ev_log.py registra la varianza explicada del crítico de recompensa.
- tablas_evaluacion.py genera las tablas de la evaluación final.
- tabla_barrido_d.py genera la tabla de evaluación del barrido de d, por valor de d y semilla.
- entren_barrido_d.py resume el entrenamiento del barrido de d (cumplimiento del límite, multiplicador de Lagrange y retorno).
- tabla_lambda.py genera la tabla de evolución del multiplicador de Lagrange en épocas elegidas.
- figura1_presupuesto.py grafica las curvas de entrenamiento para los distintos presupuestos de pasos.
- figura_barrido_w.py grafica el costo y el retorno finales en función de w.
- fig_entrenamiento_final_v2.py grafica el retorno, el costo y el multiplicador de Lagrange del entrenamiento final.
- fig_rmse_articulacion.py grafica el RMSE por articulación de ambos algoritmos frente al PID.
- fig_frontera_d.py grafica el RMSE por valor de d y la frontera entre RMSE y costo, con el PID y los algoritmos finales como referencia.
- extraer_rollouts.py analiza el seguimiento del tobillo (PID y políticas finales) y genera su tabla y figura.
- fig_sigma.py grafica la desviación estándar de la exploración durante el entrenamiento.

## Uso básico

Ejecutar desde `exoeskeleton_2dof/`:

    python check_exoesqueleto_env.py
    python entrenar_noche.py SEMILLA PASOS [d]     # PPO-Lagrangiano, p. ej. 30 3000000 15
    python entrenar_pen.py W SEMILLA PASOS         # PPO con penalización fija, p. ej. 3.16 30 3000000
    python evaluar.py CARPETA_DE_LA_CORRIDA
    python pid_600.py

Semillas: 30–34 (entrenamiento final), 20–22 (barrido de d, con d = 15, 30 y 60),
10 y 11 (barrido de w).

No se incluyen las corridas ni los modelos entrenados.

## Datos

Fukuchi, Fukuchi y Duarte (2018), _A public dataset of overground and treadmill walking kinematics
and kinetics in healthy individuals_, PeerJ 6:e4640. Datos: https://doi.org/10.6084/m9.figshare.5722711
Para rehacer el ajuste, colocar los archivos en `51subjs/` (en la raíz).
