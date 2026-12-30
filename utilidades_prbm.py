"""utilidades_prbm.py  (ARCHIVO NUEVO)

Funciones compartidas por las herramientas nuevas de evaluación:

    validacion_seleccion.py        selección de hiperparámetros con conjunto de validación
    repeticion_semillas.py         repetición del entrenamiento con varias semillas
    comparacion_pareada.py         comparación pareada con intervalos y pruebas
    ais_verosimilitud.py           log-verosimilitud estimada con AIS
    controles_estructura.py        controles de la estructura (tree / classic / permutación / rad_supp=0)
    evaluar_imagen_tamano_libre.py evaluación sobre imágenes de cualquier tamaño

No modifica ningún archivo existente: importa option.py, prbm_selector.py, RBM_corregido.py,
TreeGen.py y metricas_generalizacion.py tal como están.

Cómo se reutilizan los argumentos existentes (option.py)
--------------------------------------------------------
option.py lee sys.argv al importarse y falla si ve un flag desconocido. Cada herramienta nueva define
sus propios flags en un parser extra (con allow_abbrev=False), los separa con parse_known_args y le pasa
el resto a option.py. Así TODOS los flags existentes (--p, --l, --orden, --n_train, --lr, --rad_min, ...)
siguen funcionando, más los nuevos.
"""
import argparse
import contextlib
import copy
import importlib
import io
import json
import os
import shutil
import sys
import tempfile

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
if AQUI not in sys.path:
    sys.path.insert(0, AQUI)


# =====================================================================
# Argumentos
# =====================================================================
def args_desde_lista(lista):
    """Devuelve el Namespace de option.py como si el programa se hubiera lanzado con `lista` de flags."""
    viejo = sys.argv
    sys.argv = [viejo[0] if viejo else "x"] + [str(x) for x in lista]
    try:
        if "option" in sys.modules:
            mod = importlib.reload(sys.modules["option"])
        else:
            mod = importlib.import_module("option")
    finally:
        sys.argv = viejo
    return mod.args


def preparar_argumentos(parser_extra, descripcion=""):
    """Separa los flags nuevos (parser_extra) de los de option.py. Devuelve (args_option, extra)."""
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(descripcion)
        parser_extra.print_help()
        print("\n--- Flags comunes de option.py (--p, --l, --orden, --n_train, --lr, ...) ---")
        args_desde_lista(["-h"])      # option.py imprime su ayuda y termina
    extra, resto = parser_extra.parse_known_args()
    return args_desde_lista(resto), extra


def nuevo_parser(descripcion):
    return argparse.ArgumentParser(description=descripcion, add_help=False, allow_abbrev=False)


def lista_radios(args):
    """Radios a evaluar: --rad_lista si se dio, si no rad_min..rad_max (como en el resto del proyecto)."""
    if getattr(args, "rad_lista", None):
        return list(args.rad_lista)
    return list(range(args.rad_min, args.rad_max + 1))


# =====================================================================
# Datos
# =====================================================================
def cargar_pool(dataset):
    """(imágenes de entrenamiento, imágenes de test). 'mnist' usa los splits oficiales de torchvision;
    'digits' (sklearn, 8x8, sin descarga) usa las primeras 1200 imágenes como entrenamiento y el resto
    como test; sirve para pruebas rápidas con --p 2 --l 3."""
    if dataset == "mnist":
        from torchvision.datasets import MNIST
        tr = MNIST(root="./data", train=True, download=True).data.numpy()
        te = MNIST(root="./data", train=False, download=True).data.numpy()
        return tr, te
    from sklearn.datasets import load_digits
    im = load_digits().images
    return im[:1200], im[1200:]


def indices_train(n_pool, n_train, semilla, aleatorio):
    """Primeras n_train imágenes del pool, o un subconjunto aleatorio (según la semilla)."""
    n = min(int(n_train), int(n_pool))
    if aleatorio:
        return np.sort(np.random.RandomState(semilla).choice(n_pool, n, replace=False))
    return np.arange(n)


def a_vectores(args, imgs, orden=None):
    """Imágenes -> matriz de vectores visibles binarios (Image2V de TreeGen.py). Devuelve (V, image2v)."""
    from TreeGen import Image2V
    a = copy.copy(args)
    if orden is not None:
        a.orden = orden
    i2v = Image2V(a)
    V = np.array(i2v.img_tree_array(list(imgs)), dtype=float)
    return V, i2v


class Permutacion:
    """Permutación fija de las posiciones del vector visible. Se usa como CONTROL: conserva el número de
    píxeles y de parámetros pero destruye la relación entre diferencia de índices y cercanía en la imagen.
        V_perm[:, j] = V[:, perm[j]]      (el índice nuevo j corresponde al píxel viejo perm[j])
    """

    def __init__(self, n, semilla):
        self.perm = np.random.RandomState(semilla).permutation(n)
        self.inv = np.argsort(self.perm)

    def aplicar(self, V):
        return np.asarray(V)[:, self.perm]

    def mascara(self, mask):
        return np.asarray(mask)[self.perm]

    def revertir(self, V):
        return np.asarray(V)[:, self.inv]


# =====================================================================
# Entrenamiento sin efectos secundarios en disco
# =====================================================================
def entrenar_prbm(args, V, rad, semilla, n_iter, lr, batch, init_std=None, init_bias_std=None,
                  verbose=False):
    """Entrena una PRBM en memoria. A diferencia de EvaluadorPRBM.entrenar_prbm NO escribe archivos por
    época (save_every=0 y carpetas temporales que se borran al terminar)."""
    from prbm_selector import obtener_prbm
    Clase = obtener_prbm(args)
    a = copy.copy(args)
    if init_std is not None:
        a.init_std = init_std
    if init_bias_std is not None:
        a.init_bias_std = init_bias_std
    tmp = tempfile.mkdtemp(prefix="prbm_")
    try:
        m = Clase(random_state=semilla, verbose=verbose, learning_rate=lr, n_iter=n_iter,
                  n_components=a.n_features, h_components=a.h_features, batch_size=batch,
                  rad_supp=rad, args=a, save_dir=tmp, results_dir=tmp, save_every=0)
        if verbose:
            m.fit(np.asarray(V, dtype=float))
        else:
            # PRBM.fit imprime una línea por época aunque verbose=False; se silencia aquí
            with contextlib.redirect_stdout(io.StringIO()):
                m.fit(np.asarray(V, dtype=float))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return m


def entrenar_densa(args, V, semilla, n_iter, lr, batch, algoritmo=None, init_std=None,
                   init_bias_std=None):
    """Entrena la RBM densa con el protocolo de option.py (CD-k e inicialización), salvo lo que se pase."""
    from RBM_corregido import Conventional_BernoulliRBM
    m = Conventional_BernoulliRBM(
        n_components=args.h_features, learning_rate=lr, batch_size=batch, n_iter=n_iter,
        verbose=False, random_state=semilla,
        algoritmo=algoritmo or getattr(args, "rbm_algoritmo", "cd"), cd_k=getattr(args, "k", 1),
        init_std=getattr(args, "rbm_init_std", 2.0) if init_std is None else init_std,
        init_bias_std=getattr(args, "rbm_init_bias_std", 2.0) if init_bias_std is None else init_bias_std,
        registrar_pl=False)
    m.fit(np.asarray(V, dtype=float))
    return m


# =====================================================================
# Parámetros y energía libre de cualquiera de los dos modelos
# =====================================================================
def parametros_modelo(modelo):
    """(W, a, b) densos equivalentes: W de forma (n_h, n_v).
    PRBM: la oculta j usa w desplazado, W[j, m] = w[(m - j) mod n_v] (verificado en test_rbm_densa.py).
    RBM densa: components_ ya es W."""
    C = np.asarray(modelo.components_, dtype=float)
    a = np.asarray(modelo.intercept_visible_, dtype=float)
    b = np.asarray(modelo.intercept_hidden_, dtype=float)
    if C.ndim == 2:
        return C, a, b
    n_v, n_h = C.size, b.size
    j = (np.arange(n_h) % n_v)[:, None]
    m = np.arange(n_v)[None, :]
    return C[(m - j) % n_v], a, b


def energia_libre(W, a, b, V):
    """F(v) = -a.v - sum_j softplus((W v + b)_j), por fila de V."""
    V = np.asarray(V, dtype=float)
    return -(V @ a) - np.logaddexp(0.0, V @ W.T + b).sum(axis=1)


# =====================================================================
# Estadística y archivos de resultados
# =====================================================================
def ic_t(x, nivel=0.95):
    """(media, desviación, límite inferior, límite superior) con intervalo t sobre las réplicas x."""
    from scipy import stats
    x = np.asarray(x, dtype=float)
    n = len(x)
    m = float(x.mean())
    if n < 2:
        return m, 0.0, m, m
    sd = float(x.std(ddof=1))
    h = float(stats.t.ppf(0.5 + nivel / 2, n - 1) * sd / np.sqrt(n))
    return m, sd, m - h, m + h


def guardar_npz(ruta, res, meta=None):
    """res: {id: {'rec': (S, n_img), 'inp': (S, n_img)}}. Formato leído por comparacion_pareada.py."""
    os.makedirs(os.path.dirname(os.path.abspath(ruta)), exist_ok=True)
    datos = {"ids": np.array(list(res.keys()), dtype=str)}
    for i, d in res.items():
        for tarea, arr in d.items():
            datos[f"{i}__{tarea}"] = np.atleast_2d(np.asarray(arr, dtype=float))
    datos["meta"] = np.array(json.dumps(meta or {}))
    np.savez(ruta, **datos)
    return ruta


def cargar_npz(ruta):
    z = np.load(ruta, allow_pickle=False)
    ids = [str(i) for i in z["ids"]]
    res = {i: {t: z[f"{i}__{t}"] for t in ("rec", "inp") if f"{i}__{t}" in z.files} for i in ids}
    meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
    return res, meta


def asegurar_carpeta(ruta):
    os.makedirs(ruta, exist_ok=True)
    return ruta
