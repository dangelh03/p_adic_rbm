"""graficar_reconstruccion.py

Script standalone cuyo ÚNICO propósito es graficar la reconstrucción de
imágenes de test para UN valor de ``rad_supp`` elegido por ti -- sin tener
que correr el barrido completo (`entrenar_prbm_barrido`) de
`evaluate_metrics.py`, que entrena los 6 radios uno por uno.

Reutiliza la clase ``EvaluadorPRBM`` (de evaluate_metrics.py) para no
duplicar lógica: solo entrena EL modelo que pediste, y llama a
``graficar_reconstrucciones``.

MODO MULTI-RADIO (NUEVO)
------------------------
Con el flag ``--multi_rad`` (definido en option.py) se entrenan VARIOS rad_supp en una sola
corrida y se muestran sus reconstrucciones en paralelo, una columna por radio, junto a la
original y a la RBM densa, además de las 4 gráficas de métricas vs radio:

    python graficar_reconstruccion.py --multi_rad                    # radios rad_min..rad_max (1..2l por defecto)
    python graficar_reconstruccion.py --multi_rad --rad_lista 1 3 5  # solo esos radios

Sin ``--multi_rad`` se mantiene el comportamiento anterior (un solo RAD_SUPP, constante de abajo).

Uso
---
Edita las constantes en la sección "CONFIGURACIÓN" de más abajo y corre:

    python graficar_reconstruccion.py

Requiere en la misma carpeta: evaluate_metrics.py, PRBM_optimizado.py (o
PRBM.py), RBM_corregido.py, TreeGen.py, option.py.
"""

from option import args
from evaluate_metrics_g import EvaluadorPRBM

# ============================================================
# CONFIGURACIÓN -- edita estos valores según lo que quieras ver
# ============================================================
RAD_SUPP = 2                # <-- el radio de soporte p-ádico que quieres graficar
N_TRAIN = 100                 # muestras de entrenamiento (MNIST train=True)
N_TEST = 100                  # muestras de test (MNIST train=False, no vistas en entrenamiento)
N_ITER = 1000                  # épocas de entrenamiento
BATCH_SIZE = 50
LEARNING_RATE = 0.01

N_EJEMPLOS = 8                # cuántas imágenes de test mostrar en la cuadrícula
N_GIBBS = 1                   # pasos de Gibbs sampling para reconstruir

INCLUIR_RBM_CONVENCIONAL = True   # columna extra de comparación (RBM densa); False = solo Original | PRBM
GUARDAR_EN = f'./saved_models/reconstruccion_rad_supp_{RAD_SUPP}.png'  # None para no guardar a disco
# ============================================================


def main_multi_rad():
    """NUEVO: modo --multi_rad. Entrena un PRBM por cada radio de la lista (y la RBM densa si
    INCLUIR_RBM_CONVENCIONAL) y grafica las reconstrucciones de todos EN PARALELO, más las gráficas
    de métricas (parámetros, MSE de test, tiempo, memoria) en función del radio."""
    import os
    radios = list(args.rad_lista) if args.rad_lista else list(range(args.rad_min, args.rad_max + 1))
    print(f"[multi_rad] radios a entrenar: {radios} (p={args.p}, l={args.l}, orden={args.orden})")

    ev = EvaluadorPRBM(args, random_state=0)
    ev.preparar_datos(n_train=N_TRAIN, n_test=N_TEST)
    if INCLUIR_RBM_CONVENCIONAL:
        ev.entrenar_rbm_convencional(n_iter=N_ITER, learning_rate=LEARNING_RATE,
                                      batch_size=BATCH_SIZE, verbose=True)
    # entrenar_prbm_barrido guarda en ev.barrido[k]['modelo'] cada modelo, sin reentrenar después
    ev.entrenar_prbm_barrido(radios, n_iter=N_ITER, learning_rate=LEARNING_RATE,
                              batch_size=BATCH_SIZE, verbose=True)

    carpeta = args.dir_modelos.rstrip('/')
    os.makedirs(carpeta, exist_ok=True)
    tag = f"{args.orden}_p{args.p}_l{args.l}"
    ev.graficar_reconstrucciones_multi_radio(radios, n_ejemplos=N_EJEMPLOS, n_gibbs=N_GIBBS,
                                              guardar_en=f"{carpeta}/reconstruccion_multi_rad_{tag}.png")
    ev.graficar_metricas_vs_radio(guardar_en=f"{carpeta}/metricas_vs_radio_{tag}.png")


def main():
    # NUEVO: el flag --multi_rad (option.py) elige el modo multi-radio; si no se pasa, todo igual que antes.
    if args.multi_rad:
        return main_multi_rad()
    # NUEVO: validación (antes RAD_SUPP > 2l no se detectaba y daba un modelo inconsistente)
    if not (0 <= RAD_SUPP <= 2 * args.l):
        raise SystemExit(f"RAD_SUPP={RAD_SUPP} fuera de rango: debe estar entre 0 y 2l={2 * args.l}.")
    ev = EvaluadorPRBM(args, random_state=0)
    ev.preparar_datos(n_train=N_TRAIN, n_test=N_TEST)

    if INCLUIR_RBM_CONVENCIONAL:
        ev.entrenar_rbm_convencional(n_iter=N_ITER, learning_rate=LEARNING_RATE,
                                      batch_size=BATCH_SIZE, verbose=True)

    # Se entrena SOLO el rad_supp pedido (no los 6 del barrido completo)
    ev.entrenar_prbm(rad_supp=RAD_SUPP, n_iter=N_ITER, learning_rate=LEARNING_RATE,
                      batch_size=BATCH_SIZE, verbose=True)

    # Contexto numérico rápido (MSE/BCE) antes de la gráfica
    error = ev.error_reconstruccion(ev.prbm, n_gibbs=N_GIBBS)
    print(f"\n[rad_supp={RAD_SUPP}] MSE={error['mse']:.4f}  BCE={error['bce']:.4f}  "
          f"({N_GIBBS} paso(s) de Gibbs, {N_TEST} imágenes de test)")

    # self.prbm ya es el modelo con RAD_SUPP recién entrenado -> no hace
    # falta pasar rad_supp= aquí (ese parámetro es para cuando vienes de
    # entrenar_prbm_barrido y quieres elegir entre varios ya guardados)
    ev.graficar_reconstrucciones(n_ejemplos=N_EJEMPLOS, n_gibbs=N_GIBBS,
                                  guardar_en=GUARDAR_EN)


if __name__ == "__main__":
    main()
