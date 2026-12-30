"""entrenar_todo.py  (ARCHIVO NUEVO)

Reentrena automáticamente, para cada orden de píxeles pedido y cada
rad_supp en [rad_min, rad_max], el PRBM y lo guarda con modelos_io.py.

Esto reemplaza a main_PRBM_mnist_iter6.py (que entrenaba k=1..5, guardaba
sin indicar el orden y graficaba k=1..6 -> KeyError).

Ejemplos
--------
  # Reentrenar con el orden del árbol, todos los rad_supp 1..2l, con MNIST:
  python entrenar_todo.py --orden tree

  # Entrenar ambos órdenes y comparar curvas de convergencia:
  python entrenar_todo.py --ordenes classic tree --n_iterations 1000

  # Prueba rápida sin MNIST (sklearn digits), p=3, l=2:
  python entrenar_todo.py --dataset digits --l 2 --n_iterations 5

Un modelo ya entrenado con la misma configuración se salta (usa --forzar
para reentrenarlo).
"""
import copy
import time

import numpy as np
import matplotlib.pyplot as plt

from option import args
from TreeGen import Image2V
from modelos_io import (dir_modelo, existe_modelo, guardar_modelo, leer_meta,
                        dir_modelo_denso, existe_modelo_denso, guardar_modelo_denso, leer_meta_denso)   # NUEVO: RBM densa
# ORIGINAL: from PRBM_optimizado import Padic_BernoulliRBM   (siempre la optimizada)
# CAMBIO: la implementación se elige con --usar_prbm_original (por defecto, la optimizada;
#         ver option.py y prbm_selector.py). El resto del script no cambia: ambas clases
#         tienen la misma interfaz.
from prbm_selector import obtener_prbm, nombre_prbm   # NUEVO: elige PRBM.py u optimizada según --usar_prbm_original
Padic_BernoulliRBM = obtener_prbm(args)


def cargar_imagenes(dataset, n):
    """Primeras n imágenes de entrenamiento (como en main_PRBM_mnist_iter6.py)."""
    if dataset == 'mnist':
        from torchvision.datasets import MNIST   # import tardío: solo si se usa
        return MNIST(root='./data', train=True, download=True).data.numpy()[:n]
    from sklearn.datasets import load_digits     # solo para pruebas rápidas
    return load_digits().images[:n]


def a_den_pesos(orden):
    return f"{args.h_features * args.n_features:,}"


def main():
    ordenes = args.ordenes if args.ordenes else [args.orden]
    radios = list(range(args.rad_min, args.rad_max + 1))
    imgs = cargar_imagenes(args.dataset, args.n_train)
    print(f"Imágenes: {len(imgs)} | p={args.p} l={args.l} -> {args.N}x{args.N} "
          f"| visibles={args.n_features} ocultas={args.h_features} "
          f"| órdenes={ordenes} | rad_supp={radios}")

    historias = {}   # (orden, k) -> pl_history, para graficar al final
    historias_denso = {}   # NUEVO: orden -> pl_history de la RBM densa
    for orden in ordenes:
        # Copia de args con el orden de esta vuelta; así Image2V, la etiqueta
        # de carpeta y los metadatos usan el orden correcto sin tocar `args`.
        a = copy.copy(args)
        a.orden = orden

        t0 = time.time()
        V = np.array(Image2V(a).img_tree_array(imgs))    # reescala a NxN y reordena
        print(f"[{orden}] V generado: {V.shape} en {time.time() - t0:.2f}s")

        for k in radios:
            if existe_modelo(a, k) and not a.forzar:
                print(f"[{orden}] rad_supp={k}: ya existe en {dir_modelo(a, k)} -> se omite "
                      f"(usa --forzar para reentrenar)")
                historias[(orden, k)] = leer_meta(a, k)["pl_history"]
                continue

            print(f"\n--- [{orden}] entrenando rad_supp={k} (p^k={a.p ** k} pesos libres) ---")
            t1 = time.time()
            rbm = Padic_BernoulliRBM(
                random_state=a.seed, verbose=True,   # verbose=True es lo que llena pl_history
                learning_rate=a.lr, n_iter=a.n_iterations,
                n_components=a.n_features, h_components=a.h_features,
                batch_size=a.batch_size, rad_supp=k, args=a,
                # Los .csv por época y updates/free_energy van a la carpeta del
                # modelo (no a ./saved_models/ ni ./results/ compartidas):
                save_dir=dir_modelo(a, k), results_dir=dir_modelo(a, k),
                save_every=0)                        # 0 = sin archivos por época
            rbm.fit(V)
            dur = time.time() - t1
            d = guardar_modelo(rbm, a, k, extra={"n_train": len(imgs), "dataset": a.dataset,
                                                 "seed": a.seed, "segundos": round(dur, 2),
                                                 "prbm": nombre_prbm(a)})   # NUEVO: queda en meta.json qué implementación se usó
            historias[(orden, k)] = list(rbm.pl_history)
            # NUEVO: informa cuántas épocas se hicieron y si hubo parada temprana
            print(f"[{orden}] rad_supp={k} listo en {dur:.1f}s -> {d} "
                  f"(épocas: {rbm.n_iter_realizadas_}/{a.n_iterations}"
                  f"{', parada temprana' if rbm.parada_temprana_ else ''})")

        # ------------------------------------------------------------------
        # NUEVO: RBM densa (baseline) con las MISMAS imágenes V y el mismo nº de unidades
        # ocultas (h_features). La necesita PRBM_Error.py para dibujar su error junto al de la
        # PRBM. Se omite con --sin_rbm_densa; si ya existe se salta (usa --forzar para reentrenar).
        # La RBM densa no tiene parada temprana: hace las n_iterations completas.
        # ------------------------------------------------------------------
        if not a.sin_rbm_densa:
            if existe_modelo_denso(a) and not a.forzar:
                print(f"[{orden}] RBM densa: ya existe en {dir_modelo_denso(a)} -> se omite "
                      f"(usa --forzar para reentrenar)")
                historias_denso[orden] = leer_meta_denso(a).get("pl_history", [])
            else:
                from RBM_corregido import construir_desde_args   # import tardío
                print(f"\n--- [{orden}] entrenando RBM densa ({a.h_features}x{a.n_features} pesos; "
                      f"{a.rbm_algoritmo.upper()}{'-' + str(a.k) if a.rbm_algoritmo == 'cd' else ''}, "
                      f"init std pesos={a.rbm_init_std}, sesgos={a.rbm_init_bias_std}) ---")
                t2 = time.time()
                # NUEVO: mismo protocolo que la PRBM (CD-k e inicialización de option.py) y con la
                # pseudo-verosimilitud registrada en cada época (registrar_pl=True) para poder compararlas.
                rbm_d = construir_desde_args(a, n_iter=a.n_iterations, learning_rate=a.lr,
                                             batch_size=a.batch_size, verbose=False,
                                             random_state=a.seed, registrar_pl=True)
                rbm_d.fit(V)
                dur_d = time.time() - t2
                d_d = guardar_modelo_denso(rbm_d, a, extra={"n_train": len(imgs), "dataset": a.dataset,
                                                            "seed": a.seed, "segundos": round(dur_d, 2)})
                historias_denso[orden] = list(rbm_d.pl_history)
                print(f"[{orden}] RBM densa lista en {dur_d:.1f}s -> {d_d}")

    # Curvas de convergencia (una figura por orden, todos los rad_supp)
    for orden in ordenes:
        plt.figure(figsize=(10, 5))
        for k in radios:
            h = historias.get((orden, k), [])
            if h:
                plt.plot(range(1, len(h) + 1), h, label=f"rad_supp={k} (p^k={args.p ** k} pesos)")
        hd = historias_denso.get(orden, [])
        if hd:   # NUEVO: curva de la RBM densa (mismo score_samples que la PRBM)
            plt.plot(range(1, len(hd) + 1), hd, color='black', linestyle='--', linewidth=2,
                     label=f"RBM densa ({a_den_pesos(orden)} pesos)")
        plt.xlabel('Iteración'); plt.ylabel('Pseudo-likelihood')
        plt.title(f'Convergencia (orden={orden}, p={args.p}, l={args.l})')
        plt.legend(); plt.grid(True); plt.tight_layout()
        ruta = f"{args.dir_modelos.rstrip('/')}/convergencia_{orden}_p{args.p}_l{args.l}.png"
        plt.savefig(ruta); plt.close()
        print("Figura guardada en", ruta)


if __name__ == "__main__":
    main()
