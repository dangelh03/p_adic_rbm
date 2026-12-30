"""test_rbm_densa.py  (ARCHIVO NUEVO)

Comprueba la RBM densa (RBM_corregido.py) tras añadir CD-k, inicialización configurable y pl_history:

  1. Para algoritmo='cd' y 'pcd': la actualización de pesos y sesgos == -dF(v+)/dtheta + dF(v-)/dtheta
     (diferencias finitas sobre _free_energy): el gradiente es el correcto en ambos algoritmos.
  2. CD-k hace cd_k pasos de Gibbs desde el dato (se cuentan las llamadas al muestreo).
  3. pl_history tiene una entrada por época con registrar_pl=True (y está vacío si no se pide).
  4. La PRBM es un CASO PARTICULAR de la RBM densa (sec. 6 del paper): con W[j,m] = w[(m-j) mod n] la
     densa da la misma energía libre y las mismas condicionales que la PRBM.
  5. La inicialización respeta init_std / init_bias_std (y con 0 deja los sesgos en cero).
  6. option.py: por defecto la densa usa CD-k e inicialización iguales a las de la PRBM.
Uso:  python test_rbm_densa.py
"""
import os
import sys
import tempfile
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from RBM_corregido import Conventional_BernoulliRBM
import PRBM_optimizado as PO

fallos = []


def check(c, msg):
    print(("  [OK]    " if c else "  [FALLA] ") + msg)
    if not c:
        fallos.append(msg)


n, h = 4, 4
rs = np.random.RandomState(0)

# ---------- 1. gradiente (cd y pcd) ----------
print("1. gradiente == -dF(v+) + dF(v-) por diferencias finitas")
for algoritmo in ("cd", "pcd"):
    m = Conventional_BernoulliRBM(n_components=h, learning_rate=0.05, batch_size=5, algoritmo=algoritmo, random_state=0)
    m.components_ = rs.randn(h, n); m.intercept_hidden_ = rs.randn(h); m.intercept_visible_ = rs.randn(n)
    m.h_samples_ = (rs.rand(5, h) < .5).astype(float)
    vpos = (rs.rand(5, n) < .4).astype(float)
    vneg = rs.rand(5, n) < .4
    m._sample_visibles = lambda hs, rng, vneg=vneg: vneg.copy()
    W0, a0, b0 = m.components_.copy(), m.intercept_visible_.copy(), m.intercept_hidden_.copy()
    m._fit(vpos, np.random.RandomState(1))
    lr = m.learning_rate / vpos.shape[0]
    dW, da, db = (m.components_ - W0) / lr, (m.intercept_visible_ - a0) / lr, (m.intercept_hidden_ - b0) / lr
    m.components_, m.intercept_visible_, m.intercept_hidden_ = W0.copy(), a0.copy(), b0.copy()

    def S(v): return m._free_energy(np.asarray(v, dtype=float)).sum()

    def fd(arr, idx):
        e = 1e-6; x = arr[idx]
        arr[idx] = x + e; fp = -S(vpos) + S(vneg)
        arr[idx] = x - e; fm = -S(vpos) + S(vneg)
        arr[idx] = x
        return (fp - fm) / (2 * e)

    gW = np.array([[fd(m.components_, (j, i)) for i in range(n)] for j in range(h)])
    ga = np.array([fd(m.intercept_visible_, i) for i in range(n)])
    gb = np.array([fd(m.intercept_hidden_, j) for j in range(h)])
    check(np.allclose(dW, gW, atol=1e-5) and np.allclose(da, ga, atol=1e-5) and np.allclose(db, gb, atol=1e-5),
          f"algoritmo={algoritmo}: W, a, b (max|dif| W={np.max(np.abs(dW - gW)):.1e})")

# ---------- 2. CD-k: nº de pasos de Gibbs ----------
print("2. CD-k hace cd_k pasos desde el dato")
for k in (1, 3):
    m = Conventional_BernoulliRBM(n_components=h, learning_rate=0.05, batch_size=5, algoritmo="cd", cd_k=k, random_state=0)
    m.components_ = rs.randn(h, n); m.intercept_hidden_ = np.zeros(h); m.intercept_visible_ = np.zeros(n)
    m.h_samples_ = np.zeros((5, h))
    cuenta = {"n": 0}
    orig = m._sample_visibles
    def contar(hs, rng, orig=orig, cuenta=cuenta):
        cuenta["n"] += 1
        return orig(hs, rng)
    m._sample_visibles = contar
    m._fit((rs.rand(5, n) < .4).astype(float), np.random.RandomState(2))
    check(cuenta["n"] == k, f"cd_k={k}: {cuenta['n']} muestreos de v")

# ---------- 3. pl_history ----------
print("3. pl_history")
X = (rs.rand(20, n) < .4).astype(float)
m1 = Conventional_BernoulliRBM(n_components=h, n_iter=4, batch_size=5, registrar_pl=True, random_state=0).fit(X)
m2 = Conventional_BernoulliRBM(n_components=h, n_iter=4, batch_size=5, random_state=0).fit(X)
check(len(m1.pl_history) == 4 and np.isclose(m1.pl_history[-1], m1.score_samples(X).mean()),
      "registrar_pl=True: una entrada por época y la última coincide con score_samples")
check(m2.pl_history == [], "registrar_pl=False y verbose=0: pl_history vacío")
check(np.allclose(m1.components_, m2.components_), "registrar el PL no altera el entrenamiento (mismos pesos)")

# ---------- 4. PRBM como caso particular de la RBM densa ----------
print("4. PRBM == RBM densa con W[j,m] = w[(m-j) mod n]  (sec. 6 del paper)")
p, l, r = 2, 1, 2
a = types.SimpleNamespace(p=p, l=l, k=1)
pr = PO.Padic_BernoulliRBM(n_components=n, h_components=n, rad_supp=r, random_state=0, args=a,
                           save_dir=tempfile.mkdtemp(), results_dir=tempfile.mkdtemp())
w = np.zeros(n); w[pr._soporte()] = rs.randn(len(pr._soporte()))
pr.components_ = w; pr.intercept_hidden_ = rs.randn(n); pr.intercept_visible_ = rs.randn(n)
de = Conventional_BernoulliRBM(n_components=n, random_state=0)
de.components_ = np.array([[w[(mm - j) % n] for mm in range(n)] for j in range(n)])
de.intercept_hidden_ = pr.intercept_hidden_.copy(); de.intercept_visible_ = pr.intercept_visible_.copy()
V = (rs.rand(6, n) < .5).astype(float)
check(np.allclose(pr._free_energy(V), de._free_energy(V)), "misma energía libre F(v)")
check(np.allclose(pr._mean_hiddens(V), de._mean_hiddens(V)), "mismas P(h=1|v)")
Hh = (rs.rand(6, n) < .5).astype(float)
class _P:
    def __lt__(s, o): return o
class _R:
    def uniform(s, size=None): return _P()
check(np.allclose(pr._sample_visibles(Hh, _R()), de._sample_visibles(Hh, _R())), "mismas P(v=1|h)")

# ---------- 5. inicialización ----------
print("5. inicialización")
X = (rs.rand(10, 64) < .3).astype(float)
mi = Conventional_BernoulliRBM(n_components=64, n_iter=0, init_std=2.0, init_bias_std=2.0, random_state=0).fit(X)
check(abs(mi.components_.std() - 2.0) < 0.1 and abs(mi.intercept_hidden_.std() - 2.0) < 0.5, "init_std=2.0 e init_bias_std=2.0")
m0 = Conventional_BernoulliRBM(n_components=64, n_iter=0, random_state=0).fit(X)
check(abs(m0.components_.std() - 0.01) < 0.002 and np.all(m0.intercept_hidden_ == 0) and np.all(m0.intercept_visible_ == 0),
      "valores por defecto de la clase (0.01 y sesgos en cero) = comportamiento anterior")

# ---------- 6. defaults de option.py ----------
print("6. option.py")
_argv = sys.argv
sys.argv = ["x"]
import option
a = option.args
check(a.rbm_algoritmo == "cd" and a.rbm_init_std == a.init_std == 2.0 and a.rbm_init_bias_std == a.init_bias_std == 2.0,
      "por defecto la densa usa CD-k y la inicialización de la PRBM")
sys.argv = ["x", "--rbm_algoritmo", "pcd", "--rbm_init_std", "0.01", "--rbm_init_bias_std", "0"]
import importlib
importlib.reload(option)
a = option.args
check(a.rbm_algoritmo == "pcd" and a.rbm_init_std == 0.01 and a.rbm_init_bias_std == 0.0, "flags para recuperar el protocolo anterior")
sys.argv = _argv

print("\n" + ("TODO OK" if not fallos else f"{len(fallos)} FALLO(S)"))
sys.exit(1 if fallos else 0)
