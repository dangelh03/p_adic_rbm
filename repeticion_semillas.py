"""repeticion_semillas.py  (ARCHIVO NUEVO)

Repite el entrenamiento completo (PRBM de cada radio y RBM densa) con varias semillas y evalúa cada
repetición sobre las MISMAS imágenes de test.

Qué hace
--------
Para cada semilla s en --semillas:
  1. entrena una PRBM por cada radio y la RBM densa (semilla s: inicialización y sorteos de CD distintos;
     con --variar_datos también un subconjunto de entrenamiento distinto);
  2. mide el error de reconstrucción ('rec') y de completado ('inp') por imagen de test;
  3. calcula los baselines 'ceros' y 'media'.
Resume, por modelo y tarea, la media sobre semillas, la desviación entre semillas y un intervalo t del 95 %,
y guarda todos los errores por imagen en un .npz que lee comparacion_pareada.py.

Por qué funciona
----------------
El error estándar de las barras habituales solo refleja QUÉ imágenes se evaluaron. Pero un modelo depende
también de la semilla (inicialización, ruido de CD) y, si se quiere, de qué imágenes de entrenamiento se
usaron. Repetir el entrenamiento convierte esas fuentes de variación en una dispersión observable: la
desviación entre semillas estima cuánto cambiaría el resultado en otro entrenamiento. Con S semillas el
intervalo t tiene S-1 grados de libertad, así que con pocas semillas es ancho: eso es información honesta, no
un defecto (Bouthillier et al. 2021).

Uso
---
  python repeticion_semillas.py --orden tree --dataset mnist --n_train 400 --n_iterations 250 \\
         --n_eval 200 --semillas 0 1 2 3 4 --rad_min 1 --rad_max 6
  python repeticion_semillas.py --dataset digits --p 2 --l 3 --orden tree --n_train 300 --n_iterations 40 \\
         --n_eval 100 --semillas 0 1 2        # prueba rápida sin descargar MNIST

Opciones nuevas: --semillas, --variar_datos, --salida, --prefijo, --sin_figura.
Opciones existentes que usa: --p --l --orden --dataset --n_train --n_iterations --lr --batch_size
--rad_min --rad_max --rad_lista --n_eval --eval_aleatorio --seed --eval_semillas --n_gibbs --mask_lado
--sin_rbm_densa --rbm_algoritmo --rbm_init_std --rbm_init_bias_std --init_std --init_bias_std --k
--usar_prbm_original.
"""
import csv
import os
import sys
import time

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
if AQUI not in sys.path:
    sys.path.insert(0, AQUI)
import utilidades_prbm as U  # noqa: E402


def correr_semillas(args, fn_V_train, V_test, mask, rads, semillas, incluir_densa=True, verbose=True,
                    n_iter=None, lr=None, batch=None, init_std=None):
    """Entrena y evalúa en cada semilla. fn_V_train(semilla) -> matriz de vectores de entrenamiento.
    Devuelve res[id] = {'rec': (S, n_img), 'inp': (S, n_img)} con ids prbm_r<k>, densa, ceros, media."""
    import metricas_generalizacion as mg
    n_iter = args.n_iterations if n_iter is None else n_iter
    lr = args.lr if lr is None else lr
    batch = args.batch_size if batch is None else batch
    acum = {}

    def guardar(i, r, p):
        acum.setdefault(i, {"rec": [], "inp": []})
        acum[i]["rec"].append(r)
        acum[i]["inp"].append(p)

    for s in semillas:
        Vtr = fn_V_train(s)
        t0 = time.time()
        for k in rads:
            m = U.entrenar_prbm(args, Vtr, k, s, n_iter, lr, batch, init_std=init_std)
            r, p = mg.errores_por_imagen(m, V_test, mask, args.n_gibbs, args.eval_semillas)
            guardar(f"prbm_r{k}", r, p)
        if incluir_densa:
            d = U.entrenar_densa(args, Vtr, s, n_iter, lr, batch)
            r, p = mg.errores_por_imagen(d, V_test, mask, args.n_gibbs, args.eval_semillas)
            guardar("densa", r, p)
        b = mg.baselines(V_test, Vtr, mask)
        for nombre in ("ceros", "media"):
            guardar(nombre, b[nombre]["rec"], b[nombre]["inp"])
        if verbose:
            print(f"[semilla {s}] listo en {time.time() - t0:.1f}s")
    return {i: {t: np.array(v) for t, v in d.items()} for i, d in acum.items()}


def resumir(res):
    """Filas (dict): media sobre semillas del error medio por imagen, sd entre semillas, IC t 95 %."""
    filas = []
    for i, d in res.items():
        for t, arr in d.items():
            por_semilla = arr.mean(axis=1)                       # error medio de cada entrenamiento
            m, sd, lo, hi = U.ic_t(por_semilla)
            sem_img = float(np.mean(arr.std(axis=1, ddof=1) / np.sqrt(arr.shape[1]))) if arr.shape[1] > 1 else 0.0
            filas.append({"id": i, "tarea": t, "n_semillas": arr.shape[0], "media": m, "sd_semillas": sd,
                          "ic_inf": lo, "ic_sup": hi, "sem_imagenes": sem_img})
    return filas


def imprimir_resumen(filas):
    print(f"\n{'modelo':>10} {'tarea':<5} {'S':>3} {'media':>9} {'sd entre semillas':>18} {'IC95% (t)':>20} {'SEM imágenes':>13}")
    for f in filas:
        print(f"{f['id']:>10} {f['tarea']:<5} {f['n_semillas']:>3} {f['media']:9.4f} {f['sd_semillas']:18.4f} "
              f"[{f['ic_inf']:.4f},{f['ic_sup']:.4f}] {f['sem_imagenes']:13.4f}")
    print("\nLectura: 'sd entre semillas' mide la variación por entrenamiento (inicialización, ruido de CD, "
          "datos si --variar_datos); 'SEM imágenes' mide la variación por qué imágenes se evaluaron. "
          "Con pocas semillas el IC es ancho.")


def guardar_resumen_csv(filas, ruta):
    os.makedirs(os.path.dirname(os.path.abspath(ruta)), exist_ok=True)
    with open(ruta, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0].keys()))
        w.writeheader()
        w.writerows(filas)
    return ruta


def grafica(filas, rads, ruta, p):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, tarea, titulo in ((axes[0], "rec", "Reconstrucción (imagen completa)"),
                              (axes[1], "inp", "Completado (cuadrado tapado)")):
        por = {f["id"]: f for f in filas if f["tarea"] == tarea}
        xs = [k for k in rads if f"prbm_r{k}" in por]
        med = np.array([por[f"prbm_r{k}"]["media"] for k in xs])
        lo = np.array([por[f"prbm_r{k}"]["ic_inf"] for k in xs])
        hi = np.array([por[f"prbm_r{k}"]["ic_sup"] for k in xs])
        ax.errorbar(xs, med, yerr=[med - lo, hi - med], fmt="o-", color="tab:blue", capsize=3,
                    label="PRBM (media ± IC95% entre semillas)")
        if "densa" in por:
            f = por["densa"]
            ax.axhline(f["media"], color="tab:red", linestyle="--", label="RBM densa")
            ax.axhspan(f["ic_inf"], f["ic_sup"], color="tab:red", alpha=0.12)
        if "ceros" in por:
            ax.axhline(por["ceros"]["media"], color="gray", linestyle=":", label="baseline: todo ceros")
        if "media" in por:
            ax.axhline(por["media"]["media"], color="gray", linestyle="-.", label="baseline: imagen media")
        ax.set_xlabel(f"rad_supp (log_{p} de los pesos libres)")
        ax.set_ylabel("error por píxel")
        ax.set_title(titulo)
        ax.grid(True)
        ax.legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(ruta)), exist_ok=True)
    fig.savefig(ruta, dpi=130)
    plt.close(fig)
    return ruta


def main():
    ap = U.nuevo_parser(__doc__)
    ap.add_argument("--semillas", type=int, nargs="+", default=[0, 1, 2, 3, 4],
                    help="semillas de entrenamiento (defecto 0 1 2 3 4)")
    ap.add_argument("--variar_datos", action="store_true",
                    help="cada semilla usa además un subconjunto de entrenamiento distinto")
    ap.add_argument("--salida", default="./resultados_evaluacion/", help="carpeta de salida")
    ap.add_argument("--prefijo", default="semillas", help="prefijo de los archivos de salida")
    ap.add_argument("--sin_figura", action="store_true")
    args, ex = U.preparar_argumentos(ap, __doc__)
    import metricas_generalizacion as mg

    Xtr, Xte = U.cargar_pool(args.dataset)
    if args.n_train > len(Xtr):
        raise SystemExit(f"--n_train={args.n_train} > imágenes de entrenamiento disponibles ({len(Xtr)})")
    idx_te = mg.indices_subconjunto(len(Xte), args.n_eval, args.eval_aleatorio, args.seed)
    V_test, i2v = U.a_vectores(args, Xte[idx_te])
    mask = mg.mascara_en_V(i2v, args.mask_lado)
    rads = U.lista_radios(args)

    def fn_V_train(s):
        idx = U.indices_train(len(Xtr), args.n_train, s, ex.variar_datos)
        return U.a_vectores(args, Xtr[idx])[0]

    print(f"orden={args.orden} p={args.p} l={args.l} | train={args.n_train} test={len(V_test)} | "
          f"semillas={ex.semillas} | radios={rads} | densa={'no' if args.sin_rbm_densa else 'sí'}")
    res = correr_semillas(args, fn_V_train, V_test, mask, rads, ex.semillas,
                          incluir_densa=not args.sin_rbm_densa)
    filas = resumir(res)
    imprimir_resumen(filas)
    tag = f"{args.orden}_p{args.p}_l{args.l}"
    base = os.path.join(ex.salida, f"{ex.prefijo}_{tag}")
    print("NPZ:", U.guardar_npz(base + ".npz", res, meta={"orden": args.orden, "p": args.p, "l": args.l,
                                                          "semillas": ex.semillas, "n_train": args.n_train}))
    print("CSV:", guardar_resumen_csv(filas, base + ".csv"))
    if not ex.sin_figura:
        print("Figura:", grafica(filas, rads, base + ".png", args.p))
    print("\nSiguiente paso sugerido: python comparacion_pareada.py --archivo", base + ".npz",
          "--pares prbm_r4:densa prbm_r4:media")


if __name__ == "__main__":
    main()
