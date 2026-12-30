"""Restricted Boltzmann Machine (RBM convencional, densa)

Este archivo es una VERSIÓN CORREGIDA de RBM.py. Cambios respecto al original:

1. Imports reales en lugar de las líneas comentadas (``# from ..base import
   BaseEstimator``, etc.). El original fue copiado directamente del código
   interno de scikit-learn (por eso los imports relativos ``..base``,
   ``..utils``), y quien lo adaptó comentó esas líneas sin reemplazarlas por
   sus equivalentes públicos. Tal como estaba, el archivo lanza
   ``NameError`` en cuanto se importa la clase (BaseEstimator, TransformerMixin,
   check_random_state, gen_even_slices, safe_sparse_dot, log_logistic y
   check_is_fitted no existían en el namespace).

2. ``self._validate_data(...)`` -> ``validate_data(self, ...)``. El método
   ``BaseEstimator._validate_data`` fue removido en versiones recientes de
   scikit-learn a favor de la función ``sklearn.utils.validation.validate_data``.
   Este es exactamente el mismo ajuste que ya hicieron en PRBM.py (línea
   ``from sklearn.utils.validation import validate_data``), así que aquí se
   aplica la misma migración para que ambos modelos corran con la misma
   versión de sklearn.

3. La clase se renombra de ``Padic_BernoulliRBM`` a
   ``Conventional_BernoulliRBM``. En el archivo original tenía el mismo
   nombre que la clase p-ádica (probablemente un artefacto de copiar/pegar
   PRBM.py como plantilla) y esto es confuso al importar ambas clases en el
   mismo script de evaluación.

4. Se eliminan ``TransformerMixin`` y ``_ClassNamePrefixFeaturesOutMixin`` de
   la herencia. El segundo es una API *privada* de sklearn (con el guion bajo
   inicial) que puede desaparecer o cambiar de firma entre versiones; como
   PRBM.py ya evitó depender de mixins privados (solo hereda de
   ``BaseEstimator``), se replica ese mismo patrón aquí por consistencia y
   robustez.

5. Se agrega el método ``gibbs_sampling(self, k, x)``, que en el archivo
   original NO existía (solo estaba ``gibbs(self, v)``, un único paso). La
   clase p-ádica (PRBM.py) sí lo tiene. Sin este método no es posible
   evaluar ambos modelos con la misma interfaz en el script de métricas, así
   que se adaptó copiando la misma lógica de PRBM.py.

Todo lo demás (arquitectura del modelo, matemáticas de _free_energy,
_fit con divergencia contrastiva persistente, score_samples) se deja
IDÉNTICO al original: no se tocó ninguna decisión de modelado, solo
lo necesario para que el archivo sea importable y compatible con la
interfaz de evaluación.
"""

import time

import numpy as np
import scipy.sparse as sp
from scipy.special import expit  # función logística
from scipy.special import log_expit as log_logistic  # log de la logística (reemplaza el log_logistic removido de sklearn)

from sklearn.base import BaseEstimator
from sklearn.utils import check_random_state, gen_even_slices
from sklearn.utils.extmath import safe_sparse_dot
from sklearn.utils.validation import check_is_fitted, validate_data


class Conventional_BernoulliRBM(BaseEstimator):
    """Bernoulli Restricted Boltzmann Machine (RBM) convencional/densa.

    Sirve como "baseline" de comparación frente a la Padic_BernoulliRBM
    (PRBM.py): aquí la matriz de pesos ``components_`` es COMPLETA
    (n_components x n_features, todos los pesos libres e independientes),
    a diferencia de la PRBM donde los pesos están atados mediante
    convolución circular p-ádica y solo p**rad_supp de ellos son libres.

    Parameters
    ----------
    n_components : int, default=256
        Número de unidades ocultas (binarias).
    learning_rate : float, default=0.1
        Tasa de aprendizaje para la actualización de pesos.
    batch_size : int, default=10
        Tamaño del minibatch.
    n_iter : int, default=10
        Número de épocas (barridos completos sobre el dataset de entrenamiento).
    verbose : int, default=0
        Nivel de verbosidad.
    random_state : int, RandomState o None, default=None
        Semilla / generador de números aleatorios.

    Attributes
    ----------
    intercept_hidden_ : ndarray de forma (n_components,)
        Sesgos (bias) de las unidades ocultas.
    intercept_visible_ : ndarray de forma (n_features,)
        Sesgos (bias) de las unidades visibles.
    components_ : ndarray de forma (n_components, n_features)
        Matriz de pesos densa (TODOS los pesos son parámetros libres).
    h_samples_ : ndarray de forma (batch_size, n_components)
        Estado persistente de la cadena de Gibbs (PCD).

    References
    ----------
    [1] Hinton, G. E., Osindero, S. y Teh, Y. A fast learning algorithm for
        deep belief nets. Neural Computation 18, pp 1527-1554.
    [2] Tieleman, T. Training Restricted Boltzmann Machines using
        Approximations to the Likelihood Gradient. ICML 2008.
    """

    def __init__(
        self,
        n_components=256,
        *,
        learning_rate=0.1,
        batch_size=10,
        n_iter=10,
        verbose=0,
        random_state=None,
        # --- NUEVOS (comparabilidad con la PRBM). Los valores por defecto reproducen EXACTAMENTE el
        # --- comportamiento anterior de esta clase (PCD, pesos N(0,0.01^2), sesgos en 0):
        algoritmo="pcd",        # 'pcd' (cadena persistente, el original) o 'cd' (CD-k desde el dato, como la PRBM y el paper)
        cd_k=1,                 # pasos de Gibbs de CD-k (solo si algoritmo='cd'); equivale a --k de option.py
        init_std=0.01,          # desviación estándar de la inicialización de los pesos
        init_bias_std=0.0,      # desviación estándar de la inicialización de los sesgos (0 -> sesgos en cero, sin consumir RNG)
        registrar_pl=False,     # guardar la pseudo-verosimilitud de cada época en self.pl_history (aunque verbose=0)
    ):
        if algoritmo not in ("pcd", "cd"):
            raise ValueError(f"algoritmo desconocido: {algoritmo!r}; usa 'pcd' o 'cd'")
        self.algoritmo = algoritmo
        self.cd_k = cd_k
        self.init_std = init_std
        self.init_bias_std = init_bias_std
        self.registrar_pl = registrar_pl
        self.n_components = n_components
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.n_iter = n_iter
        self.verbose = verbose
        self.random_state = random_state

    def transform(self, X):
        """Calcula P(h=1|v=X), las probabilidades de activación de la capa oculta."""
        check_is_fitted(self)
        X = validate_data(self, X, accept_sparse="csr", reset=False,
                           dtype=(np.float64, np.float32))
        return self._mean_hiddens(X)

    def _mean_hiddens(self, v):
        """Calcula {P(h_i=1|v)}, el valor medio (probabilidad) de la capa oculta."""
        p = safe_sparse_dot(v, self.components_.T)
        p += self.intercept_hidden_
        return expit(p, out=p)

    def _sample_hiddens(self, v, rng):
        """Muestrea de la distribución P(h|v)."""
        p = self._mean_hiddens(v)
        return rng.uniform(size=p.shape) < p

    def _sample_visibles(self, h, rng):
        """Muestrea de la distribución P(v|h)."""
        p = np.dot(h, self.components_)
        p += self.intercept_visible_
        expit(p, out=p)
        return rng.uniform(size=p.shape) < p

    def _free_energy(self, v):
        """Calcula la energía libre F(v) = -log sum_h exp(-E(v,h))."""
        return -safe_sparse_dot(v, self.intercept_visible_) - np.logaddexp(
            0, safe_sparse_dot(v, self.components_.T) + self.intercept_hidden_
        ).sum(axis=1)

    def gibbs(self, v):
        """Un paso de muestreo de Gibbs (v -> h -> v')."""
        check_is_fitted(self)
        if not hasattr(self, "random_state_"):
            self.random_state_ = check_random_state(self.random_state)
        h_ = self._sample_hiddens(v, self.random_state_)
        v_ = self._sample_visibles(h_, self.random_state_)
        return v_

    def gibbs_sampling(self, k, x):
        """k pasos de muestreo de Gibbs, binarizando el resultado en cada paso.

        MÉTODO AGREGADO (no estaba en el RBM.py original). Se adapta
        directamente de ``Padic_BernoulliRBM.gibbs_sampling`` en PRBM.py,
        para que ambos modelos (p-ádico y convencional) se puedan evaluar
        con la misma interfaz desde el script de métricas.
        """
        if not hasattr(self, "random_state_"):
            self.random_state_ = check_random_state(self.random_state)
        counter = 0
        while counter < k:
            gibbs_x = self.gibbs(x)
            x = np.zeros_like(x)
            x[gibbs_x] = 1  # las unidades "activadas" pasan a 1, el resto a 0
            counter += 1
        return x

    def partial_fit(self, X, y=None):
        """Ajusta el modelo a un segmento parcial de los datos X."""
        first_pass = not hasattr(self, "components_")
        X = validate_data(self, X, accept_sparse="csr", dtype=np.float64,
                           reset=first_pass)
        if not hasattr(self, "random_state_"):
            self.random_state_ = check_random_state(self.random_state)
        if not hasattr(self, "components_"):
            self.components_ = np.asarray(
                self.random_state_.normal(0, 0.01, (self.n_components, X.shape[1])),
                order="F",
            )
            self._n_features_out = self.components_.shape[0]
        if not hasattr(self, "intercept_hidden_"):
            self.intercept_hidden_ = np.zeros(self.n_components)
        if not hasattr(self, "intercept_visible_"):
            self.intercept_visible_ = np.zeros(X.shape[1])
        if not hasattr(self, "h_samples_"):
            self.h_samples_ = np.zeros((self.batch_size, self.n_components))

        self._fit(X, self.random_state_)

    def _fit(self, v_pos, rng):
        """Ajuste interno para un minibatch (Divergencia Contrastiva Persistente/SML)."""
        h_pos = self._mean_hiddens(v_pos)
        if self.algoritmo == "cd":
            # NUEVO: CD-k desde el dato (idéntico a Padic_BernoulliRBM._fit y a (C9) del paper):
            # v(0)=dato; h ~ P(h|v), v ~ P(v|h) repetido cd_k veces; fase negativa con P(h=1|v(k)).
            v_neg = v_pos
            for _ in range(int(self.cd_k)):
                h_s = self._sample_hiddens(v_neg, rng)
                v_neg = self._sample_visibles(h_s, rng)
        else:
            # PCD (original): la cadena negativa continúa desde el estado persistente h_samples_.
            v_neg = self._sample_visibles(self.h_samples_, rng)
        h_neg = self._mean_hiddens(v_neg)

        lr = float(self.learning_rate) / v_pos.shape[0]
        update = safe_sparse_dot(v_pos.T, h_pos, dense_output=True).T
        update -= np.dot(h_neg.T, v_neg)
        self.components_ += lr * update
        self.intercept_hidden_ += lr * (h_pos.sum(axis=0) - h_neg.sum(axis=0))
        self.intercept_visible_ += lr * (
            np.asarray(v_pos.sum(axis=0)).squeeze() - v_neg.sum(axis=0)
        )

        # Muestreo Bernoulli "manual": donde uniform < prob se fija en 1.0;
        # el resto de entradas (que son probabilidades < 1) se llevan a 0
        # con floor(). Es funcionalmente equivalente a un muestreo Bernoulli
        # estándar, aunque escrito de forma poco habitual. No se modifica.
        if self.algoritmo == "pcd":   # solo PCD necesita guardar el estado persistente
            h_neg[rng.uniform(size=h_neg.shape) < h_neg] = 1.0
            self.h_samples_ = np.floor(h_neg, h_neg)

    def score_samples(self, X):
        """Calcula la pseudo-verosimilitud de X (proxy de la verosimilitud real)."""
        check_is_fitted(self)
        v = validate_data(self, X, accept_sparse="csr", reset=False)
        rng = check_random_state(self.random_state)

        ind = (np.arange(v.shape[0]), rng.randint(0, v.shape[1], v.shape[0]))
        if sp.issparse(v):
            data = -2 * v[ind] + 1
            v_ = v + sp.csr_matrix((data.A.ravel(), ind), shape=v.shape)
        else:
            v_ = v.copy()
            v_[ind] = 1 - v_[ind]

        fe = self._free_energy(v)
        fe_ = self._free_energy(v_)
        return v.shape[1] * log_logistic(fe_ - fe)

    def fit(self, X, y=None):
        """Ajusta el modelo a los datos completos X."""
        X = validate_data(self, X, accept_sparse="csr", dtype=(np.float64, np.float32))
        n_samples = X.shape[0]
        rng = check_random_state(self.random_state)

        # ORIGINAL: rng.normal(0, 0.01, ...) fijo y sesgos en cero. Ahora la desviación es configurable
        # (init_std / init_bias_std); con los valores por defecto el resultado es idéntico al original.
        self.components_ = np.asarray(
            rng.normal(0, self.init_std, (self.n_components, X.shape[1])),
            order="F",
            dtype=X.dtype,
        )
        self._n_features_out = self.components_.shape[0]
        if self.init_bias_std > 0:
            self.intercept_hidden_ = np.asarray(rng.normal(0, self.init_bias_std, (self.n_components,)), dtype=X.dtype)
            self.intercept_visible_ = np.asarray(rng.normal(0, self.init_bias_std, (X.shape[1],)), dtype=X.dtype)
        else:
            self.intercept_hidden_ = np.zeros(self.n_components, dtype=X.dtype)
            self.intercept_visible_ = np.zeros(X.shape[1], dtype=X.dtype)
        self.h_samples_ = np.zeros((self.batch_size, self.n_components), dtype=X.dtype)

        n_batches = int(np.ceil(float(n_samples) / self.batch_size))
        batch_slices = list(
            gen_even_slices(n_batches * self.batch_size, n_batches, n_samples=n_samples)
        )

        verbose = self.verbose
        self.pl_history = []   # NUEVO: pseudo-verosimilitud por época (si verbose o registrar_pl)
        begin = time.time()
        for iteration in range(1, self.n_iter + 1):
            for batch_slice in batch_slices:
                self._fit(X[batch_slice], rng)

            # CAMBIO: antes solo se imprimía (y se recalculaba) con verbose; ahora se guarda en pl_history
            # para poder graficarla junto a la de la PRBM (mismo score_samples, misma semilla de corrupción).
            if verbose or self.registrar_pl:
                end = time.time()
                pl = float(self.score_samples(X).mean())
                self.pl_history.append(pl)
                if verbose:
                    print(
                        "[%s] Iteration %d, pseudo-likelihood = %.2f, time = %.2fs"
                        % (type(self).__name__, iteration, pl, end - begin)
                    )
                begin = end

        return self


def construir_desde_args(args, n_iter, learning_rate, batch_size, verbose=False, random_state=0, registrar_pl=True):
    """NUEVO: crea la RBM densa con el MISMO protocolo que la PRBM, leyendo option.py:

        --rbm_algoritmo  cd | pcd        (por defecto cd: mismo algoritmo que la PRBM)
        --k                              (pasos de Gibbs de CD-k, el mismo que usa la PRBM)
        --rbm_init_std / --rbm_init_bias_std   (por defecto = --init_std / --init_bias_std de la PRBM)
    """
    return Conventional_BernoulliRBM(
        n_components=args.h_features, learning_rate=learning_rate, batch_size=batch_size,
        n_iter=n_iter, verbose=verbose, random_state=random_state,
        algoritmo=getattr(args, "rbm_algoritmo", "cd"), cd_k=getattr(args, "k", 1),
        init_std=getattr(args, "rbm_init_std", 2.0), init_bias_std=getattr(args, "rbm_init_bias_std", 2.0),
        registrar_pl=registrar_pl)
