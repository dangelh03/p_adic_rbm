"""P-adic based Restricted Boltzmann Machine
"""

# from msilib.schema import Component
# from re import A
import time
from sklearn.base import BaseEstimator
import numpy as np
import scipy.sparse as sp
from scipy.special import expit  # logistic function

from sklearn.utils.extmath import safe_sparse_dot

from sklearn.utils import check_random_state
from sklearn.utils import gen_even_slices
from sklearn.utils.validation import check_is_fitted
from scipy.special import log_expit as log_logistic #log logistic
from numpy import linalg as LA
import os
import math

from sklearn.utils.validation import validate_data #compatibilidad


class Padic_BernoulliRBM(BaseEstimator):
    """Bernoulli Restricted Boltzmann Machine (RBM).

    A p-adic based Restricted Boltzmann Machine with binary visible units and
    binary hidden units. Parameters are estimated using Stochastic Maximum
    Likelihood (SML), also known as Persistent Contrastive Divergence (PCD).

    The time complexity of this implementation is ``O(d ** 2)`` assuming
    d ~ n_features ~ n_components. TODO: change the time complexity

    Read more in the :ref:`User Guide <rbm>`.

    Parameters
    ----------
    n_components : int, default=256
        Number of binary hidden units.

    learning_rate : float, default=0.1
        The learning rate for weight updates. It is *highly* recommended
        to tune this hyper-parameter. Reasonable values are in the
        10**[0., -3.] range.

    batch_size : int, default=10
        Number of examples per minibatch.

    n_iter : int, default=10
        Number of iterations/sweeps over the training dataset to perform
        during training.

    verbose : int, default=0
        The verbosity level. The default, zero, means silent mode. Range
        of values is [0, inf].

    random_state : int, RandomState instance or None, default=None
        Determines random number generation for:

        - Gibbs sampling from visible and hidden layers.

        - Initializing components, sampling from layers during fit.

        - Corrupting the data when scoring samples.

        Pass an int for reproducible results across multiple function calls.
        See :term:`Glossary <random_state>`.

    Attributes
    ----------
    intercept_hidden_ : array-like of shape (n_components,)
        Biases of the hidden units.

    intercept_visible_ : array-like of shape (n_features,)
        Biases of the visible units.

    components_ : array-like of shape (n_components, n_features)
        Weight matrix, where `n_features` is the number of
        visible units and `n_components` is the number of hidden units.

    h_samples_ : array-like of shape (batch_size, n_components)
        Hidden Activation sampled from the model distribution,
        where `batch_size` is the number of examples per minibatch and
        `n_components` is the number of hidden units.

    n_features_in_ : int
        Number of features seen during :term:`fit`.

        .. versionadded:: 0.24

    feature_names_in_ : ndarray of shape (`n_features_in_`,)
        Names of features seen during :term:`fit`. Defined only when `X`
        has feature names that are all strings.

        .. versionadded:: 1.0

    See Also
    --------
    sklearn.neural_network.MLPRegressor : Multi-layer Perceptron regressor.
    sklearn.neural_network.MLPClassifier : Multi-layer Perceptron classifier.
    sklearn.decomposition.PCA : An unsupervised linear dimensionality
        reduction model.

    References
    ----------

    [1] Hinton, G. E., Osindero, S. and Teh, Y. A fast learning algorithm for
        deep belief nets. Neural Computation 18, pp 1527-1554.
        https://www.cs.toronto.edu/~hinton/absps/fastnc.pdf

    [2] Tieleman, T. Training Restricted Boltzmann Machines using
        Approximations to the Likelihood Gradient. International Conference
        on Machine Learning (ICML) 2008

    Examples
    --------

    >>> import numpy as np
    >>> from sklearn.neural_network import BernoulliRBM
    >>> X = np.array([[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 1]])
    >>> model = BernoulliRBM(n_components=2)
    >>> model.fit(X)
    BernoulliRBM(n_components=2)
    """

    def __init__(
        self,
        n_components=4096,  # number of hidden units``
        h_components=4096,
        *,
        learning_rate=0.1,
        batch_size=16,
        n_iter=10,
        verbose=0,
        random_state=None,
        rad_supp=0,
        # --- NUEVOS parámetros (no estaban en el original); sus valores por
        # --- defecto reproducen el comportamiento anterior:
        save_dir='./saved_models/',   # carpeta de los .csv por época (antes fija en save())
        results_dir='./results/',     # carpeta de updates.txt / free_energy.txt (antes fija)
        save_every=1,                 # guardar cada `save_every` épocas; 0 = no guardar por época
        # --- NUEVOS (parada temprana). Con None se toman de `args` (option.py: --early_stopping,
        # --- --es_patience, --es_window, --es_min_delta, --es_tol_var), así que todos los scripts
        # --- que entrenan obedecen los mismos flags sin tocar cada llamada al constructor.
        early_stopping=None,          # True/False; None -> args.early_stopping (False por defecto)
        es_patience=None,             # épocas seguidas SIN mejora para considerar parar
        es_window=None,               # nº de últimas épocas sobre las que se mide la varianza
        es_min_delta=None,            # mejora relativa mínima de la pseudo-verosimilitud
        es_tol_var=None,              # umbral de la varianza relativa de la ventana
        args,
    ):
        self.n_components = n_components
        self.h_components = h_components
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.n_iter = n_iter
        self.verbose = verbose
        self.random_state = random_state
        self.updates = []
        self.is_best = False
        self.args = args
        self.energy = []
        self.rad_supp = rad_supp
        self.save_dir = save_dir
        self.results_dir = results_dir
        self.save_every = save_every
        # Parada temprana: valor explícito si se pasó; si no, el de `args`; si `args` no lo trae
        # (option.py antiguo), los valores por defecto de abajo (parada temprana DESACTIVADA).
        _d = lambda v, nombre, defecto: getattr(args, nombre, defecto) if v is None else v
        self.early_stopping = _d(early_stopping, 'early_stopping', False)
        self.es_patience = _d(es_patience, 'es_patience', 50)
        self.es_window = _d(es_window, 'es_window', 20)
        self.es_min_delta = _d(es_min_delta, 'es_min_delta', 1e-4)
        self.es_tol_var = _d(es_tol_var, 'es_tol_var', 1e-6)
        # ORIGINAL: self.G_l = int(math.log(n_components, args.p))
        # ORIGINAL: self.G_s = int(math.log(h_components, args.p))
        # CORRECCIÓN: math.log(3**5, 3) = 4.999999999999999 y int() trunca a 4.
        # Se redondea al entero más cercano. (G_l y G_s no se usan en el resto
        # de este archivo, así que el error original era inofensivo.)
        self.G_l = int(round(math.log(n_components, args.p)))
        self.G_s = int(round(math.log(h_components, args.p)))

    def transform(self, X):
        """Compute the hidden layer activation probabilities, P(h=1|v=X).

        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, n_features)
            The data to be transformed.

        Returns
        -------
        h : ndarray of shape (n_samples, n_components)
            Latent representations of the data.
        """
    #     check_is_fitted(self)

    #     X = validate_data(self, 
    #         X, accept_sparse="csr", reset=False, dtype=(np.float64, np.float32)
    #     )
        return self._mean_hiddens(X)

    # ------------------------------------------------------------------
    # OPTIMIZACIÓN (no estaba en PRBM.py original):
    #
    # El bucle original `for j in range(h_comp): np.dot(v, roll(components_, j))`
    # recalcula un roll() y lanza UN producto matriz-vector por cada una de
    # las h_comp (~2187) unidades ocultas, en Python puro. Cada llamada es
    # demasiado pequeña para que BLAS use varios núcleos, y el overhead del
    # intérprete de Python domina -- por eso este método usa un solo core al
    # 100% y aun así es lento (el "cuello de botella" no es el hardware, es
    # que el trabajo se manda en miles de paquetes chiquitos en vez de uno
    # grande).
    #
    # Como roll(components_, j % n_comp) es PERIÓDICO con periodo n_comp
    # (j%n_comp se repite cada n_comp pasos), las h_comp filas son en
    # realidad solo n_comp filas distintas, repetidas L = h_comp/n_comp
    # veces. Construimos esas n_comp filas UNA sola vez como una matriz
    # circulante (sin bucle de Python, por indexado avanzado de NumPy) y
    # hacemos UNA sola multiplicación matricial para las h_comp salidas.
    # Esto no cambia el resultado (verificado numéricamente, ver
    # verificar_equivalencia.py), solo cómo se calcula: v @ W.T en vez de
    # h_comp llamadas a np.dot.
    # ------------------------------------------------------------------
    def _circulant(self, w):
        """Matriz circulante C tal que C[j, :] = self.roll(w, j) para todo
        j = 0..N-1 (N = len(w)), construida sin bucle de Python.
        """
        N = w.shape[0]
        if not hasattr(self, '_circ_idx') or self._circ_idx.shape[0] != N:
            self._circ_idx = (np.arange(N)[None, :] - np.arange(N)[:, None]) % N
        return w[self._circ_idx]

    def _pre_activation_hidden(self, v):
        """Pre-activación de la capa oculta (antes de expit), compartida
        entre _mean_hiddens y _free_energy para no duplicar la construcción
        de la matriz de pesos.
        """
        h_comp = self.h_components
        n_comp = self.n_components
        C = self._circulant(self.components_)     # (n_comp, n_comp)
        # ORIGINAL (esta misma versión optimizada, antes de este cambio):
        #     L = h_comp // n_comp
        #     W_hidden = np.tile(C, (L, 1))
        #   Eso daba L*n_comp filas, que solo coincide con h_comp si h_comp es MÚLTIPLO de
        #   n_comp; si no, fallaba con ValueError (formas (n,L*n_comp) y (h_comp,)).
        # CASO LÍMITE (nuevo): PRBM.py usa, para la unidad oculta j (j = 0..h_comp-1), la fila
        #   roll(components_, j % n_comp). Esa misma regla se aplica aquí indexando las filas de la
        #   circulante con (j % n_comp): para h_comp múltiplo de n_comp es EXACTAMENTE igual a
        #   np.tile(C, (L, 1)), y para h_comp no múltiplo (o h_comp < n_comp) da lo mismo que
        #   PRBM.py (verificado numéricamente contra PRBM.py, ver respuesta).
        W_hidden = C[np.arange(h_comp) % n_comp]   # (h_comp, n_comp)
        return v @ W_hidden.T + self.intercept_hidden_   # (n_samples, h_comp) -- UNA multiplicación matricial

    def _mean_hiddens(self, v):
        """Computes the probabilities {P(h_i=1|v)}_{i=1}^N.

        Parameters
        ----------
        v : ndarray of shape (n_samples, n_features)
            Values of the visible layer.

        Returns
        -------
        h : ndarray of shape (n_samples, n_components)
            Corresponding mean field values for the hidden layer.
        """
        return expit(self._pre_activation_hidden(v))

    def _sample_hiddens(self, v, rng):
        """Sample from the distribution P(h|v).

        Parameters
        ----------
        v : ndarray of shape (n_samples, n_features)
            Values of the visible layer to sample from.

        rng : RandomState instance
            Random number generator to use.

        Returns
        -------
        h : ndarray of shape (n_samples, n_components)
            Values of the hidden layer.
        """
        p = self._mean_hiddens(v)
        return rng.uniform(size=p.shape) < p

    def _sample_visibles(self, h, rng):
        """Sample from the distribution P(v|h).

        Parameters
        ----------
        h : ndarray of shape (n_samples, n_components)
            Values of the hidden layer to sample from.

        rng : RandomState instance
            Random number generator to use.

        Returns
        -------
        v : ndarray of shape (n_samples, n_features)
            Values of the visible layer.
        """

        # ------------------------------------------------------------------
        # OPTIMIZACIÓN (no estaba en el original): el bucle `for t in
        # range(n_comp)` + bucle interno `for l in range(h_comp/n_comp)`
        # tiene la misma causa raíz que en _mean_hiddens: miles de productos
        # punto pequeños en Python en vez de una multiplicación matricial.
        #
        # Como ext_w_t repite w_t en cada uno de los L = h_comp/n_comp
        # bloques de h, el producto safe_sparse_dot(h, ext_w_t) es
        # matemáticamente idéntico a sumar h por bloques primero
        # (h_summed[s,i] = sum_l h[s, l*n_comp+i]) y luego multiplicar por
        # w_t una sola vez -- se verifica algebraicamente reordenando la
        # doble suma sum_l sum_i h[s,l*n_comp+i]*w_t[i] = sum_i w_t[i] *
        # (sum_l h[s,l*n_comp+i]). Esto reduce todo el bucle a una suma por
        # bloques (vectorizada) más UNA multiplicación matricial para las
        # n_comp salidas.
        # ------------------------------------------------------------------
        h_comp = self.h_components
        n_comp = self.n_components
        L = h_comp // n_comp   # nº de bloques COMPLETOS de n_comp unidades ocultas

        # ORIGINAL (esta misma versión optimizada, antes de este cambio):
        #     h_summed = h.reshape(h.shape[0], L, n_comp).sum(axis=1)
        #   reshape falla si h_comp no es múltiplo de n_comp (L*n_comp != h_comp).
        # CASO LÍMITE (nuevo): PRBM.py construye ext_w_t con int(h_comp/n_comp) = L bloques y deja
        #   en 0 las h_comp - L*n_comp unidades ocultas sobrantes, así que NO aportan a la capa
        #   visible. Aquí se replica quedándose con las primeras L*n_comp columnas de h antes de
        #   sumar por bloques. Si h_comp es múltiplo de n_comp el recorte no quita nada (idéntico
        #   al código anterior); si h_comp < n_comp, L = 0 y la suma es 0 (solo queda el sesgo).
        h_summed = h[:, :L * n_comp].reshape(h.shape[0], L, n_comp).sum(axis=1)  # (n_samples, n_comp)
        Cf = self._circulant(self._w_reflejado())   # CORREGIDO (b): antes np.flip(...) sin el roll de 1          # (n_comp, n_comp), fila t = roll(flip(components_), t)
        p = h_summed @ Cf.T + self.intercept_visible_             # (n_samples, n_comp) -- UNA multiplicación matricial
        p = expit(p)
        return rng.uniform(size=p.shape) < p

    def _free_energy(self, v):
        """Computes the free energy F(v) = - log sum_h exp(-E(v,h)).

        Parameters
        ----------
        v : ndarray of shape (n_samples, n_features)
            Values of the visible layer.

        Returns
        -------
        free_energy : ndarray of shape (n_samples,)
            The value of the free energy.
        """

        # OPTIMIZACIÓN (no estaba en el original): el bucle
        # `for j in range(h_components)` recomputaba exactamente la misma
        # pre-activación que _mean_hiddens, con el mismo cuello de botella
        # (miles de np.dot pequeños). Se reutiliza _pre_activation_hidden,
        # que calcula lo mismo con una sola multiplicación matricial.
        # s: array like (n_samples,) 1D
        # CORREGIDO (e): se elimina +0.5*||v||^2. El paper omite el término cuadrático para v binario
        # (v^2 = v se absorbe en a); aquí solo aparecía en la energía libre y no en el muestreo ni en el
        # gradiente, de modo que la pseudo-verosimilitud medía un modelo distinto del entrenado.
        s = -safe_sparse_dot(v, self.intercept_visible_)
        a = self._pre_activation_hidden(v)   # (n_samples, h_components) -- antes (h_components, n_samples) por bucle
        s -= np.sum(np.logaddexp(0, a), axis=1)   # eje 1 en vez de eje 0: misma cantidad, nueva orientación de "a"
        # for j in range(v.shape[1]):
        #     a = safe_sparse_dot(v, self.roll(self.components_,j))+self.intercept_hidden_[j]-0.5 ##s: array like (n_samples, 1) 2D
        #     s -= np.logaddexp(0,a).squeeze()
        self.energy.append(s)
        return s
        # x2 =
        # array([[0, 1, 2, 3, 4],
        #     [5, 6, 7, 8, 9]])

        # self.roll(x2, 1, axis=1)
        # array([[4, 0, 1, 2, 3],
        #     [9, 5, 6, 7, 8]])

        # np.roll(x2, -1, axis=1)
        # array([[1, 2, 3, 4, 0],
        #     [6, 7, 8, 9, 5]])

        # c = np.array([[ 1, 2, 3],
        # ...               [-1, 1, 4]])
        # >>> LA.norm(c, axis=0)
        # array([ 1.41421356,  2.23606798,  5.        ])
        # >>> LA.norm(c, axis=1)
        # array([ 3.74165739,  4.24264069])
        # >>> LA.norm(c, ord=1, axis=1)
        # array([ 6.,  6.])
        #
        # self.intercept_visible_)
        # - np.logaddexp(0, safe_sparse_dot(v, self.components_.T) + self.intercept_hidden_).sum(axis=1)
        # np.logaddexp(x1,x2) = log(exp(x1) + exp(x2))

    def gibbs(self, v):
        """Perform one Gibbs sampling step.
        Parameters
        ----------
        v : ndarray of shape (n_samples, n_features)
            Values of the visible layer to start from.

        Returns
        -------
        v_new : ndarray of shape (n_samples, n_features)
            Values of the visible layer after one Gibbs step.
        """
        # check_is_fitted(self)
        h_ = self._sample_hiddens(v, self.random_state_)
        v_ = self._sample_visibles(h_, self.random_state_)
        return v_

    def gibbs_sampling(self, k, x):
        if not hasattr(self, "random_state_"):
            self.random_state_ = check_random_state(self.random_state)
        counter = 0
        while counter < k:
            # return T/F which original pixels are activated
            gibbs_x = self.gibbs(x)
            x = np.zeros_like(x)
            x[gibbs_x] = 1  # make the "turned on" pixels to be 1, others to be 0
            counter += 1
        return x

    # def partial_fit(self, X, y=None):
    #     """Fit the model to the partial segment of the data X.

    #     Parameters
    #     ----------
    #     X : ndarray of shape (n_samples, n_features)
    #         Training data.

    #     y : array-like of shape (n_samples,) or (n_samples, n_outputs), default=None
    #         Target values (None for unsupervised transformations).

    #     Returns
    #     -------
    #     self : BernoulliRBM
    #         The fitted model.
    #     """
    #     first_pass = not hasattr(self, "components_")
    #     X = validate_data(self, 
    #         X, accept_sparse="csr", dtype=np.float64, reset=first_pass
    #     )
    #     if not hasattr(self, "random_state_"):
    #         self.random_state_ = check_random_state(self.random_state)
    #     if not hasattr(self, "components_"):
    #         self.components_ = np.asarray(
    #             self.random_state_.normal(0, 0.01, (self.n_components, X.shape[1])),
    #             order="F",
    #         )
    #         self._n_features_out = self.components_.shape[0]
    #     if not hasattr(self, "intercept_hidden_"):
    #         self.intercept_hidden_ = np.zeros(
    #             self.n_components,
    #         )
    #     if not hasattr(self, "intercept_visible_"):
    #         self.intercept_visible_ = np.zeros(
    #             X.shape[1],
    #         )
    #     if not hasattr(self, "h_samples_"):
    #         self.h_samples_ = np.zeros((self.batch_size, self.n_components))

    #     self._fit(X, self.random_state_)

    def _fit(self, v_pos, rng):
        """Inner fit for one mini-batch.

        Adjust the parameters to maximize the likelihood of v using
        Stochastic Maximum Likelihood (SML).

        Parameters
        ----------
        v_pos : ndarray of shape (n_samples=batch_size, n_features)
            The data to use for training.

        rng : RandomState instance
            Random number generator to use for sampling.
        """
        start = time.time()

        h_pos = self._mean_hiddens(v_pos)
        v_neg = v_pos
        for i in range(self.args.k):
            self.h_samples_ = self._sample_hiddens(v_neg, rng)
            v_neg = self._sample_visibles(self.h_samples_, rng)

        h_neg = self._mean_hiddens(v_neg)
        self.h_samples_ = self._sample_hiddens(v_neg, rng)

        lr = float(self.learning_rate) / v_pos.shape[0]
        # print('time spend on update{}'.format(time.time()-start))

        # print('lr=',lr)
        # update =  np.zeros((self.n_components,1))

        # for k in range(self.n_components):
        #     update[k] = np.vdot(v_pos, np.roll(h_pos,-k,axis=1))
        #     update[k] -= np.vdot(v_neg, np.roll(h_neg,-k,axis=1))
        # start = time.time()
        p = self.args.p

        h_comp = self.h_components
        n_comp = self.n_components

        update = []
        soporte = self._soporte()   # CORREGIDO (a): k en la bola p-ádica, no en {0..p^r-1}
        for k in soporte:
            k = int(k)
            v_pos_k = self.roll(v_pos, -k, axis=1)
            v_neg_k = self.roll(v_neg, -k, axis=1)
            ext_v_pos_k = np.zeros(h_pos.shape)
            ext_v_neg_k = np.zeros(h_neg.shape)
            for l in range(int(h_comp/n_comp)):
                ext_v_pos_k[:, n_comp*l: n_comp*(l+1)] = v_pos_k
                ext_v_neg_k[:, n_comp*l: n_comp*(l+1)] = v_neg_k

            update.append(np.vdot(h_pos, ext_v_pos_k)
                          - np.vdot(h_neg, ext_v_neg_k))
        # print('time spend on update{}'.format(time.time()-start))
        update_s = np.array(update)
        update = np.zeros(self.n_components)
        update[soporte] = update_s   # fuera del soporte w_k permanece exactamente 0
        # print(update[:10], "update")
        # import matplotlib.pyplot as plt
        # A = update.copy()
        # A.resize((27, 27))
        # plt.imshow(A)
        # plt.title("Update")
        # plt.show()

        # print('update[k]',update[k])
        self.updates.append(LA.norm(update)/np.sqrt(v_pos.shape[0]))
        self.components_ += lr * update
        # print('update shape',update.squeeze().shape, self.components_.shape)

        self.intercept_hidden_ += lr * (h_pos.sum(axis=0) - h_neg.sum(axis=0))
        self.intercept_visible_ += lr * (
            np.asarray(v_pos.sum(axis=0)).squeeze() - v_neg.sum(axis=0)
        )

        # h_neg[rng.uniform(size=h_neg.shape) < h_neg] = 1.0  # update negative state
        # h_neg = rng.uniform(size=h_neg.shape) < h_neg
        # self.h_samples_ = np.floor(h_neg, h_neg) #the second h_neg is used to store the results TODO

    def score_samples(self, X):
        """Compute the pseudo-likelihood of X.

        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, n_features)
            Values of the visible layer. Must be all-boolean (not checked).

        Returns
        -------
        pseudo_likelihood : ndarray of shape (n_samples,)
            Value of the pseudo-likelihood (proxy for likelihood).

        Notes
        -----
        This method is not deterministic: it computes a quantity called the
        free energy on X, then on a randomly corrupted version of X, and
        returns the log of the logistic function of the difference.
        """
        check_is_fitted(self)

        v = validate_data(self, X, accept_sparse="csr", reset=False)
        rng = check_random_state(self.random_state)

        # Randomly corrupt one feature in each sample in v.
        ind = (np.arange(v.shape[0]), rng.randint(0, v.shape[1], v.shape[0]))
        #random.RandomState.randint(low, high=None, size=None, dtype=int)
        # np.arange(3) # array([0, 1, 2])
        if sp.issparse(v):
            data = -2 * v[ind] + 1
            v_ = v + sp.csr_matrix((data.A.ravel(), ind), shape=v.shape)
        else:
            v_ = v.copy()
            v_[ind] = 1 - v_[ind]

        fe = self._free_energy(v)
        fe_ = self._free_energy(v_)
        return v.shape[1] * log_logistic(fe_ - fe)  # what is this?
        # log_logistic Compute the log of the logistic function, ``log(1 / (1 + e ** -x))``.

    def fit(self, X, y=None):
        """Fit the model to the data X.
        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, n_features)
            Training data. list type

        y : array-like of shape (n_samples,) or (n_samples, n_outputs), default=None
            Target values (None for unsupervised transformations).

        Returns
        -------
        self : BernoulliRBM
            The fitted model.
        """
        X = validate_data(self, X, accept_sparse="csr",
                                dtype=(np.float64, np.float32))
        # """Validate input data and set or check the `n_features_in_` attribute.
        n_samples = X.shape[0]
        if X.shape[1] != pow(self.args.p, 2*self.args.l):
            print('the visible states has wrong size. quit.')
            quit()
        rng = check_random_state(self.random_state)
        """
        def check_random_state(seed):
        Turn seed into a np.random.RandomState instance.
        Parameters
        ----------
        seed : None, int or instance of RandomState
            If seed is None, return the RandomState singleton used by np.random.
            If seed is an int, return a new RandomState instance seeded with seed.
            If seed is already a RandomState instance, return it.
            Otherwise raise ValueError.
        Returns
        -------
        """
        p = self.args.p
        # CORREGIDO (a): los p^rad_supp pesos libres se colocan en la bola p-ádica (misma cantidad y
        # mismos números aleatorios que antes); el resto de components_ es 0.
        w_libres = np.asarray(rng.normal(0, getattr(self.args, 'init_std', 2.0), (p**(self.rad_supp), )), dtype=X.dtype)
        self.components_ = np.zeros(self.n_components, dtype=X.dtype)
        self.components_[self._soporte()] = w_libres
        # components_ is used to store the weights for w_k
        #random.RandomState.normal(mean=0.0, sd=1.0, output_size=None)
        # np.asarray: Convert the input to an array.  ‘F’ column-major (Fortran-style) memory representation.
        # _n_features_out = # of hidden units
        self._n_features_out = self.components_.shape[0]
        # self.intercept_hidden_ = np.zeros(self.n_components, dtype=X.dtype)  #generate a zero array
        # self.intercept_visible_ = np.zeros(X.shape[1], dtype=X.dtype)

        self.intercept_hidden_ = np.asarray(
            rng.normal(0, getattr(self.args, 'init_bias_std', 2.0), (self.h_components, )),
            order="F",
            dtype=X.dtype,
        )
        self.intercept_visible_ = np.asarray(
            rng.normal(0, getattr(self.args, 'init_bias_std', 2.0), (self.n_components, )),
            order="F",
            dtype=X.dtype,
        )

        # why set to zero at first?
        self.h_samples_ = np.zeros(
            (self.batch_size, self.h_components), dtype=X.dtype)

        n_batches = int(np.ceil(float(n_samples) / self.batch_size))
        batch_slices = list(
            gen_even_slices(n_batches * self.batch_size,
                            n_batches, n_samples=n_samples)
        )

        """
        def gen_even_slices(n, n_packs, *, n_samples=None):
        Generator to create n_packs slices going up to n.
        Parameters
        ----------
        n : int
        n_packs : int
            Number of slices to generate.
        n_samples : int, default=None
            Number of samples. Pass n_samples when the slices are to be used for
            sparse matrix indexing; slicing off-the-end raises an exception, while
            it works for NumPy arrays.
        Yields
        ------
        slice
        See Also
        --------
        gen_batches: Generator to create slices containing batch_size elements
            from 0 to n.
        Examples
        --------
        >>> from sklearn.utils import gen_even_slices
        >>> list(gen_even_slices(10, 1))
        [slice(0, 10, None)]
        >>> list(gen_even_slices(10, 10))
        [slice(0, 1, None), slice(1, 2, None), ..., slice(9, 10, None)]
        >>> list(gen_even_slices(10, 5))
        [slice(0, 2, None), slice(2, 4, None), ..., slice(8, 10, None)]
        >>> list(gen_even_slices(10, 3))
        [slice(0, 4, None), slice(4, 7, None), slice(7, 10, None)]

        a = ("a", "b", "c", "d", "e", "f", "g", "h")
        x = slice(3, 5)
        print(a[x])
        >>> ('d', 'e')
        """
        verbose = self.verbose
        # import matplotlib.pyplot as plt
        # A = self.components_.copy()
        # A.resize((27, 27))
        # plt.imshow(A)
        # plt.title("Initial")
        # plt.show()
        self.pl_history = []  # Lista para guardar pseudo-likelihood por iteracion
        # NUEVO (parada temprana): estado del seguimiento de la mejora
        mejor_pl = None                  # mejor pseudo-verosimilitud vista hasta ahora
        sin_mejora = 0                   # épocas consecutivas sin mejora relevante
        self.parada_temprana_ = False    # se pone en True si el entrenamiento se detuvo antes de n_iter
        self.n_iter_realizadas_ = 0      # épocas realmente ejecutadas
        for iteration in range(1, self.n_iter + 1):
            begin = time.time()
            for batch_slice in batch_slices:
                self._fit(X[batch_slice], rng)
                # ORIGINAL: A = self.components_.copy()
                # ORIGINAL: A.resize((27, 27))
                # CORRECCIÓN: 27 estaba fijo (solo valía para p=3, l=3) y A no se
                # usa (los plt.imshow que la usaban están comentados). Se elimina:
                # además hacía una copia de components_ por cada minibatch.
                # plt.imshow(A)
                # plt.title("iteration =")
                # plt.show()
            end = time.time()
            print("at iteration:%d, time:%.2fs " % (iteration, end - begin))

            if len(self.updates) > 50:
                a = self.updates[-50:]
            else:
                a = np.array(self.updates)
            norm_a = LA.norm(a)

            # ORIGINAL: self.save(iteration, is_best=self.is_best)
            # CAMBIO: solo guarda si save_every != 0 y toca por época
            # (save_every=1, el valor por defecto, equivale al original).
            if self.save_every and iteration % self.save_every == 0:
                self.save(iteration, is_best=self.is_best)

            # if norm_a < 1e-7:
            #     self.is_best = True
            #     self.terminate(norm_a)
            #     break

            # ORIGINAL:  if verbose:
            #                pl = self.score_samples(X).mean()
            #                self.pl_history.append(pl)
            #                print(...)
            # CAMBIO: la pseudo-verosimilitud se calcula si verbose O early_stopping (la parada
            # temprana la necesita aunque no se imprima). La impresión sigue dependiendo de verbose.
            if verbose or self.early_stopping:
                pl = self.score_samples(X).mean()  # Calculamos una sola vez para no repetir el computo
                self.pl_history.append(pl)  # Guardamos en la lista para graficar despues
            if verbose:
                print(
                    "[%s] Iteration %d, pseudo-likelihood = %.2f, time = %.2fs"
                    % (
                        type(self).__name__,
                        iteration,
                        pl,
                        end - begin,
                    )
                )
                # begin = end

            self.n_iter_realizadas_ = iteration

            # ---------------- NUEVO: PARADA TEMPRANA ----------------
            # Se detiene el entrenamiento solo si se cumplen LAS DOS condiciones a la vez:
            #  (a) no hay mejora: la pseudo-verosimilitud no supera a la mejor vista por más de
            #      es_min_delta (relativo) durante es_patience épocas seguidas, y
            #  (b) la varianza de la pseudo-verosimilitud de las últimas es_window épocas es
            #      prácticamente nula, medida como varianza RELATIVA  var(ventana)/media(ventana)^2
            #      (adimensional: no depende de cuántas unidades visibles hay) y menor que es_tol_var.
            # Requiere pseudo-verosimilitud en cada época (se calcula arriba si early_stopping=True).
            if self.early_stopping:
                if mejor_pl is None or pl > mejor_pl + self.es_min_delta * abs(mejor_pl):
                    mejor_pl = pl            # mejora relevante: se reinicia la cuenta
                    sin_mejora = 0
                else:
                    sin_mejora += 1
                if sin_mejora >= self.es_patience and len(self.pl_history) >= self.es_window:
                    ventana = np.asarray(self.pl_history[-self.es_window:], dtype=float)
                    var_rel = float(np.var(ventana) / (np.mean(ventana) ** 2 + 1e-12))
                    if var_rel < self.es_tol_var:
                        self.parada_temprana_ = True
                        print("[%s] Parada temprana en la iteración %d de %d: %d épocas sin mejora "
                              "y varianza relativa de las últimas %d = %.2e < %.2e"
                              % (type(self).__name__, iteration, self.n_iter, sin_mejora,
                                 self.es_window, var_rel, self.es_tol_var))
                        break

            # self.terminate()
        self.save_final()
        return self

    def sample_completion(self, v, m):
        rng = check_random_state(self.random_state)
        n_samples = len(v)
        v0 = np.asarray(v)
        for i in range(m):
            h0 = self._sample_hiddens(v0, rng)
            v0 = self._sample_visibles(h0, rng)
        return v0

    # TODO add the terminate function based on updates
    def save_final(self):
        # ORIGINAL: np.savetxt('./results/updates.txt', ...) / ('./results/free_energy.txt', ...)
        # CAMBIO: carpeta configurable (results_dir) y se crea si no existe.
        os.makedirs(self.results_dir, exist_ok=True)
        np.savetxt(os.path.join(self.results_dir, 'updates.txt'), self.updates, delimiter=',')
        np.savetxt(os.path.join(self.results_dir, 'free_energy.txt'), self.energy, delimiter=',')

    def save(self, epoch, is_best=False):
        # ORIGINAL: apath = './saved_models/'
        apath = self.save_dir   # CAMBIO: carpeta configurable (por defecto la misma de antes)
        save_dirs = [apath]
        if is_best:
            save_dirs.append(os.path.join(apath, 'model_best'))
        for s in save_dirs:  # torch.save(model.state_dict(), PATH)
            os.makedirs(s, exist_ok=True)   # CAMBIO: crear la carpeta si no existe (también model_best)
            np.savetxt(os.path.join(s, 'model_epoch{}_w.csv'.format(
                epoch)), self.components_, delimiter=',')
            np.savetxt(os.path.join(s, 'model_epoch{}_a_visible.csv'.format(
                epoch)), self.intercept_visible_, delimiter=',')
            np.savetxt(os.path.join(s, 'model_epoch{}_b_hidden.csv'.format(
                epoch)), self.intercept_hidden_, delimiter=',')

            #print('model saving success')

    # ------------------------------------------------------------------
    # CORRECCIONES DE FIDELIDAD AL PAPER (Zúñiga-Galindo et al., PTEP 2023)
    # (a) soporte de w = bola p-ádica; (b) reflexión k -> -k (mod n) correcta.
    # ------------------------------------------------------------------
    def _soporte(self):
        """Índices k in {0..n-1} donde w_k es libre: la bola p-ádica  p^N Z_p  en G_L = Z/p^L,
        con L = log_p(n_components) y N = L - rad_supp, es decir
            k = s * p^(L-rad_supp),   s = 0, ..., p^rad_supp - 1.
        Tiene p^rad_supp elementos (el mismo nº de pesos libres de antes), pero ahora es un
        SUBGRUPO de Z/p^L (cerrado bajo + y -) y, con --orden tree, local en el árbol:
        |k|_p <= p^(-N) = los N primeros dígitos de k son 0.
        ORIGINAL: k in {0, ..., p^rad_supp - 1} (conjunto de representantes, NO una bola)."""
        p = self.args.p
        L = self.G_l
        if not (0 <= self.rad_supp <= L):
            raise ValueError(f"rad_supp={self.rad_supp} fuera de [0, {L}]")
        return np.arange(p ** self.rad_supp, dtype=np.int64) * (p ** (L - self.rad_supp))

    def _w_reflejado(self):
        """Devuelve u con u[m] = w[(-m) mod n]  (reflexión en Z/n).
        ORIGINAL: np.flip(w) daba w[n-1-m] = w[(-m-1) mod n], es decir con un desplazamiento
        de una posición de más, y la pasada visible no usaba la transpuesta de la matriz de
        la pasada oculta. Con roll(u, t)[m] = u[m-t] = w[(t-m) mod n], se obtiene el peso
        w_{t-m} de la condicional P(v_t=1|h) del paper (C10)."""
        return np.roll(np.flip(self.components_), 1)

    def roll(self, V, k, axis=1):
        # this roll function  fullfiles the following functionality:
        #V_new[i+k] = v[i]
        if V.ndim == 1:
            N = V.shape[0]
            if k < 0 and k > -N:
                k = N + k
            return np.concatenate((V[N-k:], V[:N-k]))
        elif V.ndim == 2:
            if axis == 0:
                V = np.array(V).transpose()

            N = V.shape[1]
            if k < 0 and k > -N:
                k = N + k
            if axis == 0:
                return np.concatenate((V[:, N-k:], V[:, :N-k]), axis=1).transpose()
            else:
                return np.concatenate((V[:, N-k:], V[:, :N-k]), axis=1)
        else:
            print('this code does not handle hdim>=3 array yet.')
            quit()
