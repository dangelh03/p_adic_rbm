"""modelos_io.py  (ARCHIVO NUEVO)

Guardar/cargar modelos PRBM de forma que NO se puedan mezclar órdenes de
píxeles ni dimensiones distintas.

Problema que resuelve: `components_` (pesos por diferencia de índice) e
`intercept_visible_` (sesgo por posición en V) solo tienen sentido para el
ordenamiento con el que se entrenaron. Antes los .csv se llamaban
`model_epoch1000_w_k_3.csv`, sin indicar el orden, y cargarlos con otro
orden daba resultados silenciosamente erróneos.

Estructura en disco:

    <dir_modelos>/<orden>_p<p>_l<l>/k<k>/
        w.csv            <- components_
        a_visible.csv    <- intercept_visible_
        b_hidden.csv     <- intercept_hidden_
        meta.json        <- orden, p, l, k, tamaños, hiperparámetros, pl_history

`cargar_modelo` compara meta.json con los `args` actuales y lanza
ValueError si no coinciden.
"""
import json
import os
import time

import numpy as np


# NUEVO: versión del formato de los modelos PRBM. Los modelos entrenados con el soporte {0..p^r-1} y la
# pasada visible desplazada (formato anterior, sin esta clave) NO son compatibles con el modelo corregido
# (soporte = bola p-ádica, reflexión k -> -k, energía libre sin 0.5||v||^2, #ocultas = #visibles): hay que
# reentrenarlos. (v2 = correcciones a,b,e; v3 = v2 + corrección d.)
FORMATO_PRBM = "padic_v3"


def etiqueta(args):
    """Identifica la configuración que determina el significado de los pesos."""
    return f"{args.orden}_p{args.p}_l{args.l}"


def dir_modelo(args, k):
    return os.path.join(args.dir_modelos, etiqueta(args), f"k{k}")


def _archivos_presentes(args, k):
    d = dir_modelo(args, k)
    return all(os.path.exists(os.path.join(d, f))
               for f in ("w.csv", "a_visible.csv", "b_hidden.csv", "meta.json"))


def _config_prbm(args):
    """Parte del protocolo de entrenamiento que, si cambia, hace que un modelo guardado ya no sea comparable."""
    return {"init_std": args.init_std, "init_bias_std": args.init_bias_std, "cd_k": args.k}


# valores con los que se entrenaron los modelos guardados antes de registrar estas claves en meta.json
_DEFECTO_PRBM = {"init_std": 2.0, "init_bias_std": 2.0, "cd_k": 1}


def existe_modelo(args, k):
    """True solo si están los archivos, el modelo es del formato vigente (padic_v3) Y se entrenó con el
    protocolo actual (init_std, init_bias_std, k). Así entrenar_todo.py reentrena automáticamente los
    modelos antiguos o con otro protocolo en vez de saltarlos."""
    if not _archivos_presentes(args, k):
        return False
    meta = leer_meta(args, k)
    if meta.get("formato") != FORMATO_PRBM:
        return False
    return all(meta.get(c, _DEFECTO_PRBM[c]) == v for c, v in _config_prbm(args).items())


def leer_meta(args, k):
    with open(os.path.join(dir_modelo(args, k), "meta.json")) as fh:
        return json.load(fh)


def guardar_modelo(rbm, args, k, extra=None):
    """Guarda pesos, sesgos y metadatos del `rbm` ya entrenado."""
    d = dir_modelo(args, k)
    os.makedirs(d, exist_ok=True)
    np.savetxt(os.path.join(d, "w.csv"), rbm.components_, delimiter=",")
    np.savetxt(os.path.join(d, "a_visible.csv"), rbm.intercept_visible_, delimiter=",")
    np.savetxt(os.path.join(d, "b_hidden.csv"), rbm.intercept_hidden_, delimiter=",")
    meta = {
        "orden": args.orden, "p": args.p, "l": args.l, "rad_supp": k,
        "n_features": args.n_features, "h_features": args.h_features,
        "n_iter": rbm.n_iter, "learning_rate": rbm.learning_rate,
        "batch_size": rbm.batch_size,
        "pl_history": [float(x) for x in getattr(rbm, "pl_history", [])],
        # NUEVO: cuántas épocas se ejecutaron de verdad y si hubo parada temprana
        "iteraciones_realizadas": int(getattr(rbm, "n_iter_realizadas_", rbm.n_iter)),
        "parada_temprana": bool(getattr(rbm, "parada_temprana_", False)),
        "early_stopping": {"activo": bool(getattr(rbm, "early_stopping", False)),
                           "patience": getattr(rbm, "es_patience", None),
                           "window": getattr(rbm, "es_window", None),
                           "min_delta": getattr(rbm, "es_min_delta", None),
                           "tol_var": getattr(rbm, "es_tol_var", None)},
        "formato": FORMATO_PRBM,
        "init_std": getattr(args, "init_std", 2.0), "init_bias_std": getattr(args, "init_bias_std", 2.0),
        "cd_k": getattr(args, "k", 1),
        "fecha": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if extra:
        meta.update(extra)
    with open(os.path.join(d, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    return d


def cargar_modelo(rbm, args, k):
    """Carga en `rbm` el modelo con rad_supp=k, verificando consistencia.

    Lanza FileNotFoundError si no existe (hay que entrenarlo con
    entrenar_todo.py) y ValueError si el modelo guardado fue entrenado con
    otra configuración que la de `args`.
    """
    if _archivos_presentes(args, k) and leer_meta(args, k).get("formato") != FORMATO_PRBM:
        raise ValueError(
            f"El modelo en {dir_modelo(args, k)} es del formato anterior (soporte {{0..p^r-1}} y pasada "
            f"visible desplazada) y no es compatible con el PRBM corregido. Reentrénalo con: "
            f"python entrenar_todo.py --orden {args.orden} --p {args.p} --l {args.l} "
            f"--rad_min {k} --rad_max {k} --forzar")
    if not _archivos_presentes(args, k):
        raise FileNotFoundError(
            f"No hay modelo guardado en {dir_modelo(args, k)}. "
            f"Entrénalo con: python entrenar_todo.py --orden {args.orden} "
            f"--p {args.p} --l {args.l} --rad_min {k} --rad_max {k}")
    meta = leer_meta(args, k)
    esperado = {"orden": args.orden, "p": args.p, "l": args.l,
                "n_features": args.n_features, "h_features": args.h_features,
                "rad_supp": k}
    for clave, valor in esperado.items():
        if meta.get(clave) != valor:
            raise ValueError(
                f"Modelo incompatible: {clave}={meta.get(clave)} guardado, "
                f"pero la configuración actual pide {valor}.")
    d = dir_modelo(args, k)
    rbm.components_ = np.loadtxt(os.path.join(d, "w.csv"), delimiter=",")
    rbm.intercept_visible_ = np.loadtxt(os.path.join(d, "a_visible.csv"), delimiter=",")
    rbm.intercept_hidden_ = np.loadtxt(os.path.join(d, "b_hidden.csv"), delimiter=",")
    return meta


# =====================================================================
# NUEVO: RBM densa (baseline) -- misma idea que arriba pero con sus propios archivos.
# Pesos: matriz (h_features x n_features) => demasiado grande para CSV; se guarda en .npz.
#     <dir_modelos>/<orden>_p<p>_l<l>/denso/{pesos.npz, meta.json}
# =====================================================================
def dir_modelo_denso(args):
    return os.path.join(args.dir_modelos, etiqueta(args), "denso")


FORMATO_DENSO = "denso_v2"   # v2 = registra algoritmo/inicialización y pl_history


def _config_denso(args):
    return {"algoritmo": getattr(args, "rbm_algoritmo", "cd"), "cd_k": args.k,
            "init_std": args.rbm_init_std, "init_bias_std": args.rbm_init_bias_std}


def leer_meta_denso(args):
    with open(os.path.join(dir_modelo_denso(args), "meta.json")) as fh:
        return json.load(fh)


def existe_modelo_denso(args):
    """True si hay RBM densa guardada CON las dimensiones actuales Y el protocolo actual (algoritmo, k,
    inicialización). Si no coincide, cuenta como inexistente y entrenar_todo.py la reentrena."""
    d = dir_modelo_denso(args)
    if not all(os.path.exists(os.path.join(d, f)) for f in ("pesos.npz", "meta.json")):
        return False
    meta = leer_meta_denso(args)
    if not (meta.get("h_features") == args.h_features and meta.get("n_features") == args.n_features):
        return False
    if meta.get("formato") != FORMATO_DENSO:
        return False
    cfg = _config_denso(args)
    if cfg["algoritmo"] == "pcd":
        cfg.pop("cd_k")           # PCD no usa k
    return all(meta.get(c) == v for c, v in cfg.items())


def guardar_modelo_denso(rbm, args, extra=None):
    """Guarda la RBM densa (Conventional_BernoulliRBM) ya entrenada."""
    d = dir_modelo_denso(args)
    os.makedirs(d, exist_ok=True)
    np.savez_compressed(os.path.join(d, "pesos.npz"), components=rbm.components_,
                        a_visible=rbm.intercept_visible_, b_hidden=rbm.intercept_hidden_)
    meta = {"tipo": "rbm_densa", "formato": FORMATO_DENSO,
            "orden": args.orden, "p": args.p, "l": args.l,
            "n_features": args.n_features, "h_features": args.h_features,
            "n_iter": rbm.n_iter, "learning_rate": rbm.learning_rate, "batch_size": rbm.batch_size,
            "algoritmo": rbm.algoritmo, "cd_k": rbm.cd_k,
            "init_std": rbm.init_std, "init_bias_std": rbm.init_bias_std,
            "pl_history": [float(x) for x in getattr(rbm, "pl_history", [])],
            "n_parametros_pesos": int(rbm.components_.size),
            "fecha": time.strftime("%Y-%m-%d %H:%M:%S")}
    if extra:
        meta.update(extra)
    with open(os.path.join(d, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    return d


def cargar_modelo_denso(args):
    """Devuelve (rbm_densa, meta) verificando orden/p/l/tamaños, igual que cargar_modelo."""
    d = dir_modelo_denso(args)
    if not all(os.path.exists(os.path.join(d, f)) for f in ("pesos.npz", "meta.json")):
        raise FileNotFoundError(
            f"No hay RBM densa guardada en {d}. "
            f"Se entrena con: python entrenar_todo.py --orden {args.orden} --p {args.p} --l {args.l}")
    meta = leer_meta_denso(args)
    esperado = {"orden": args.orden, "p": args.p, "l": args.l,
                "n_features": args.n_features, "h_features": args.h_features}
    for clave, valor in esperado.items():
        if meta.get(clave) != valor:
            raise ValueError(f"RBM densa incompatible: {clave}={meta.get(clave)} guardado, "
                             f"pero la configuración actual pide {valor}.")
    if meta.get("formato") != FORMATO_DENSO:
        raise ValueError(f"La RBM densa en {d} es del formato anterior (sin algoritmo/inicialización registrados). "
                         f"Reentrénala con: python entrenar_todo.py --orden {args.orden} --p {args.p} "
                         f"--l {args.l} --forzar")
    from RBM_corregido import Conventional_BernoulliRBM   # import tardío: solo si se usa la densa
    rbm = Conventional_BernoulliRBM(n_components=args.h_features, random_state=0)
    z = np.load(os.path.join(d, "pesos.npz"))
    rbm.components_ = z["components"]
    rbm.intercept_visible_ = z["a_visible"]
    rbm.intercept_hidden_ = z["b_hidden"]
    rbm.pl_history = list(meta.get("pl_history", []))
    return rbm, meta
