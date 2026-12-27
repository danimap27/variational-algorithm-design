# Tema 7: Ejemplos y Aplicaciones

[Anterior: Tema 6 - Instancias y Extensiones](../InstanciasyExtensiones/instanciasyExtensiones.md) | [Volver al índice](../README.md)

En este último tema se integran todos los componentes del curso en cuatro casos prácticos completos: ajuste fino de un VQE personalizado, cálculo del espectro completo con VQD (incluyendo diagnóstico de errores por penalizaciones $\vec{\beta}$ insuficientes o convergencia incompleta), resolución del estado fundamental y excitado de la molécula de hidrógeno ($H_2$) en química cuántica, y resolución de extremo a extremo de **Max-Cut** mediante QAOA.

## Índice

1. [VQE personalizado y experimentos de rendimiento](#1-vqe-personalizado-y-experimentos-de-rendimiento)
   1. [Implementación base y verificación exacta](#11-implementación-base-y-verificación-exacta)
   2. [Efecto del estado de referencia, punto inicial y optimizador](#12-efecto-del-estado-de-referencia-punto-inicial-y-optimizador)
2. [VQD completo con Qiskit Patterns](#2-vqd-completo-con-qiskit-patterns)
   1. [Espectro del observable $\hat{O}_2$ y cálculo de solapamientos](#21-espectro-del-observable-hato_2-y-cálculo-de-solapamientos)
   2. [Qué ocurre cuando $\vec{\beta}$ es demasiado pequeño](#22-qué-ocurre-cuando-vecbeta-es-demasiado-pequeño)
   3. [Ejecución en hardware real y advertencia crítica sobre convergencia](#23-ejecución-en-hardware-real-y-advertencia-crítica-sobre-convergencia)
3. [Química cuántica: estado fundamental y excitado de $H_2$](#3-química-cuántica-estado-fundamental-y-excitado-de-h_2)
4. [Optimización combinatoria: Max-Cut completo con QAOA](#4-optimización-combinatoria-max-cut-completo-con-qaoa)
   1. [Optimización de los parámetros del circuito QAOA](#41-optimización-de-los-parámetros-del-circuito-qaoa)
   2. [Muestreo de la partición óptima con `Sampler` y visualización](#42-muestreo-de-la-partición-óptima-con-sampler-y-visualización)

---

## 1. VQE personalizado y experimentos de rendimiento

Partimos del observable de 2 qubits $\hat{O}_1 = 2II - 2XX + 3YY - 3ZZ$, cuyos autovalores y autoestados exactos (los cuatro estados de Bell) son conocidos analíticamente:

$$\lambda_0 = -6 \, \Big(|\phi_0\rangle = \tfrac{|00\rangle+|11\rangle}{\sqrt{2}}\Big), \quad \lambda_1 = 4 \, \Big(|\phi_1\rangle = \tfrac{|00\rangle-|11\rangle}{\sqrt{2}}\Big), \quad \lambda_2 = 4 \, \Big(|\phi_2\rangle = \tfrac{|01\rangle-|10\rangle}{\sqrt{2}}\Big), \quad \lambda_3 = 6 \, \Big(|\phi_3\rangle = \tfrac{|01\rangle+|10\rangle}{\sqrt{2}}\Big)$$

### 1.1. Implementación base y verificación exacta

```python
import time
import numpy as np
from numpy.linalg import eigvalsh
from qiskit import QuantumCircuit
from qiskit.circuit.library import n_local
from qiskit.primitives import StatevectorEstimator, StatevectorSampler
from qiskit.quantum_info import SparsePauliOp
from scipy.optimize import minimize

observable_1 = SparsePauliOp.from_list([("II", 2), ("XX", -2), ("YY", 3), ("ZZ", -3)])

def cost_func_vqe(params, ansatz, hamiltonian, estimator):
    pub = (ansatz, hamiltonian, params)
    return float(np.asarray(estimator.run([pub]).result()[0].data.evs).squeeze())

# Estado de referencia |01> + forma variacional n_local (8 parámetros)
reference_circuit = QuantumCircuit(2)
reference_circuit.x(0)
variational_form = n_local(
    num_qubits=2,
    rotation_blocks=["rz", "ry"],
    entanglement_blocks="cx",
    entanglement="linear",
    reps=1,
)
raw_ansatz = reference_circuit.compose(variational_form)

estimator = StatevectorEstimator()
x0 = np.ones(raw_ansatz.num_parameters)

start = time.time()
result = minimize(
    cost_func_vqe,
    x0,
    args=(raw_ansatz, observable_1, estimator),
    method="COBYLA",
    options={"maxiter": 1000},
)
elapsed = time.time() - start

# Comprobación exacta mediante diagonalización clásica
exact_min = min(eigvalsh(observable_1.to_matrix()))
rel_err_pct = 100 * abs((result.fun - exact_min) / exact_min)
print(f"VQE base -> E={result.fun:.8f} | evals={result.nfev} | t={elapsed:.2f}s | error={rel_err_pct:.2e}%")
# Resultado típico: E = -6.00000000, evals ~ 103, error ~ 2.7e-8%
```

### 1.2. Efecto del estado de referencia, punto inicial y optimizador

Sobre este problema analizamos tres palancas de diseño:

1. **Estado de referencia informado:** como el estado fundamental es el estado de Bell $|\Phi^+\rangle = \frac{1}{\sqrt{2}}(|00\rangle + |11\rangle)$, anteponer $U_R = \text{CX}_{01} H_0$ hace que el óptimo exacto se alcance en $\vec{\theta} = \vec{0}$. En problemas de 2 qubits el ahorro apenas se nota frente a la sobrecarga fija, pero al escalar a moléculas o grafos grandes partir de un buen estado de referencia es determinante.
2. **Punto inicial $\vec{\theta}_0$:** cambiar de $\vec{\theta}_0 = (1, \dots, 1)$ a $\vec{\theta}_0 = (0, 0, 0, 0, 6, 0, 0, 0)$ o $(6, \dots, 6)$ altera la trayectoria en el paisaje y el número de evaluaciones de función.
3. **Cambio de optimizador (`COBYLA` vs `BFGS`):** en simulación exacta, `BFGS` aprovecha la información de curvatura y converge con menor tiempo de ejecución.

```python
# 1) Añadir estado de referencia |Phi+> delante de la forma variacional
reference = QuantumCircuit(2)
reference.h(0)
reference.cx(0, 1)
reference.barrier()
ref_ansatz = variational_form.decompose().compose(reference, front=True)

ref_result = minimize(cost_func_vqe, x0, args=(ref_ansatz, observable_1, estimator), method="COBYLA")
print(f"Con referencia |Phi+> -> E={ref_result.fun:.8f}, evals={ref_result.nfev}")

# 2) Probar puntos iniciales distintos
for nombre, punto in [("x0_a", [0, 0, 0, 0, 6, 0, 0, 0]), ("x0_b", 6 * np.ones(8))]:
    r = minimize(cost_func_vqe, punto, args=(raw_ansatz, observable_1, estimator), method="COBYLA")
    print(f"{nombre} -> E={r.fun:.8f}, evals={r.nfev}")

# 3) Cambiar a optimizador basado en gradiente BFGS
r_bfgs = minimize(cost_func_vqe, 6 * np.ones(8), args=(raw_ansatz, observable_1, estimator), method="BFGS")
print(f"BFGS -> E={r_bfgs.fun:.8f}, evals={r_bfgs.nfev}")
```

---

## 2. VQD completo con Qiskit Patterns

### 2.1. Espectro del observable $\hat{O}_2$ y cálculo de solapamientos

Buscamos ahora los **4 autovalores** ($k = 4$) del observable no degenerado:

$$\hat{O}_2 = 2II - 3XX + 2YY - 4ZZ \qquad \Longrightarrow \qquad \{\lambda_0, \lambda_1, \lambda_2, \lambda_3\} = \{-7, 3, 5, 7\}$$

Cada término de solapamiento $|\langle \psi(\vec{\theta}) | \psi(\vec{\theta}^j) \rangle|^2$ se evalúa mediante la subrutina *Compute-Uncompute*:

$$p_0 = \left|\langle 0 | U_A^\dagger(\vec{\theta})\, U_A(\vec{\theta}^j) | 0 \rangle\right|^2 = \left|\langle \psi(\vec{\theta}) | \psi(\vec{\theta}^j) \rangle\right|^2$$

Incluimos transpilación condicional dentro de `calculate_overlaps` para que la misma función sirva tanto en simulador (`realbackend=0`) como en hardware real (`realbackend=1`):

```python
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

observable_2 = SparsePauliOp.from_list([("II", 2), ("XX", -3), ("YY", 2), ("ZZ", -4)])
vqd_ansatz = n_local(
    num_qubits=2,
    rotation_blocks=["ry", "rz"],
    entanglement_blocks="cz",
    reps=1,
)

def calculate_overlaps(ansatz, prev_circuits, parameters, sampler, realbackend=0, backend=None):
    def create_fidelity_circuit(c1, c2):
        qc1 = c1.remove_final_measurements(inplace=False)
        qc2 = c2.remove_final_measurements(inplace=False)
        circ = qc1.compose(qc2.inverse())
        circ.measure_all()
        return circ

    overlaps = []
    for prev_circuit in prev_circuits:
        fid_circ = create_fidelity_circuit(ansatz, prev_circuit)
        if realbackend == 1 and backend is not None:
            pm = generate_preset_pass_manager(backend=backend, optimization_level=3)
            fid_circ = pm.run(fid_circ)
        meas_data = sampler.run([(fid_circ, parameters)]).result()[0].data.meas
        overlaps.append(meas_data.get_int_counts().get(0, 0) / meas_data.num_shots)
    return np.array(overlaps)

def cost_func_vqd(parameters, ansatz, prev_states, step, betas, estimator, sampler, hamiltonian, realbackend=0, backend=None):
    estimator_job = estimator.run([(ansatz, hamiltonian, [parameters])])
    penalty = 0.0
    if step > 1:
        overlaps = calculate_overlaps(ansatz, prev_states, parameters, sampler, realbackend, backend)
        penalty = float(np.sum([np.real(betas[i] * ov) for i, ov in enumerate(overlaps)]))
    return float(estimator_job.result()[0].data.evs[0]) + penalty

# Paso 1 y depuración en simulador con betas suficientemente grandes (> salto espectral)
sampler = StatevectorSampler(default_shots=4092)
estimator = StatevectorEstimator()

k = 4
betas = [50, 60, 40]
x0 = np.ones(vqd_ansatz.num_parameters)

prev_states, prev_opt_parameters, eigenvalues = [], [], []
for step in range(1, k + 1):
    if step > 1:
        prev_states.append(vqd_ansatz.assign_parameters(prev_opt_parameters))
    res = minimize(
        cost_func_vqd,
        x0,
        args=(vqd_ansatz, prev_states, step, betas, estimator, sampler, observable_2, 0, None),
        method="COBYLA",
        options={"maxiter": 200, "tol": 1e-6},
    )
    prev_opt_parameters = res.x
    eigenvalues.append(res.fun)

print("Autovalores VQD (exactos: [-7, 3, 5, 7]):", [round(v, 3) for v in eigenvalues])
# Valores típicos: [-7.000, 3.699, 4.731, 7.008]
```

### 2.2. Qué ocurre cuando $\vec{\beta}$ es demasiado pequeño

La condición teórica de VQD exige que cada penalización supere la brecha energética respecto a los niveles superiores ($\beta_0 > \lambda_1 - \lambda_0 = 10$ en $\hat{O}_2$). Si fijamos `betas = [1, 1, 1]`, el coste de permanecer en el estado fundamental $|\phi_0\rangle$ es $-7 + 1 = -6$, que sigue siendo menor que el primer estado excitado ($+3$). En consecuencia, el optimizador **colapsa repetidamente sobre el mismo estado fundamental** y devuelve errores superiores al 100% en todos los niveles excitados.

### 2.3. Ejecución en hardware real y advertencia crítica sobre convergencia

Al ejecutar VQD en una QPU real mediante `Batch` (`EstimatorV2` + `SamplerV2` con `optimization_level=3` y `resilience_level=1`), aparece una sutileza fundamental propia de los algoritmos deflacionarios:

* Si el paso 1 no converge con suficiente precisión al estado fundamental verdadero $|\phi_0\rangle$ (por ejemplo, por límite de iteraciones `maxiter` bajo, tolerancia laxa o ruido de hardware), el estado guardado $|\tilde{\phi}_0\rangle$ difiere del autoestado real.
* Al pasar al paso 2, VQD impone ortogonalidad respecto a $|\tilde{\phi}_0\rangle$ y **no respecto al estado fundamental verdadero $|\phi_0\rangle$**.
* Como resultado, el optimizador puede encontrar un estado ortogonal a $|\tilde{\phi}_0\rangle$ con fuerte proyección sobre $|\phi_0\rangle$, devolviendo una energía para el "primer excitado" igual o incluso inferior a la energía estimada en el paso 1.

Ningún ajuste de $\vec{\beta}$ corrige este fenómeno: la solución exige mejorar primero la convergencia del estado fundamental (más iteraciones, tolerancia más estricta, mejor mitigación de errores o un ansatz más adecuado).

```python
from qiskit_ibm_runtime import Batch, EstimatorV2 as RuntimeEstimator, QiskitRuntimeService, SamplerV2 as RuntimeSampler

service = QiskitRuntimeService()
backend = service.least_busy(operational=True, simulator=False)

pm = generate_preset_pass_manager(backend=backend, optimization_level=3)
isa_ansatz = pm.run(vqd_ansatz)
isa_observable = observable_2.apply_layout(layout=isa_ansatz.layout)

real_prev_states, real_prev_opt_parameters, real_eigenvalues = [], [], []
betas_hw = [30, 50, 80]

with Batch(backend=backend) as batch:
    rt_est = RuntimeEstimator(mode=batch)
    rt_est.options.resilience_level = 1
    rt_est.options.default_shots = 10_000
    rt_samp = RuntimeSampler(mode=batch)

    for step in range(1, 3):  # Estado fundamental + 1er excitado
        if step > 1:
            real_prev_states.append(isa_ansatz.assign_parameters(real_prev_opt_parameters))
        res_hw = minimize(
            cost_func_vqd,
            np.zeros(vqd_ansatz.num_parameters),
            args=(isa_ansatz, real_prev_states, step, betas_hw, rt_est, rt_samp, isa_observable, 1, backend),
            method="COBYLA",
            options={"maxiter": 200, "tol": 1e-3},
        )
        real_prev_opt_parameters = res_hw.x
        real_eigenvalues.append(res_hw.fun)

print("Autovalores en hardware real:", real_eigenvalues)
```

---

## 3. Química cuántica: estado fundamental y excitado de $H_2$

Tras mapear los orbitales moleculares de la molécula de hidrógeno $H_2$ en su distancia de equilibrio mediante transformaciones fermión-qubit (como paridad con reducción de 2 qubits por simetría), el Hamiltoniano electrónico se reduce a un operador de 2 qubits en unidades de **Hartree**:

$$\hat{\mathcal{H}}_{H_2} = -1.0524\, II + 0.3979\, IZ - 0.3979\, ZI - 0.0113\, ZZ + 0.1809\, XX$$

### Estado fundamental con VQE (`efficient_su2`)

```python
from qiskit.circuit.library import efficient_su2

H2_op = SparsePauliOp.from_list([
    ("II", -1.052373245772859),
    ("IZ", 0.39793742484318045),
    ("ZI", -0.39793742484318045),
    ("ZZ", -0.01128010425623538),
    ("XX", 0.18093119978423156),
])

chem_ansatz = efficient_su2(H2_op.num_qubits)
x0_h2 = np.ones(chem_ansatz.num_parameters)

res_h2 = minimize(
    cost_func_vqe,
    x0_h2,
    args=(chem_ansatz, H2_op, StatevectorEstimator()),
    method="COBYLA",
)
print(f"Energía fundamental H2 (VQE): {res_h2.fun:.6f} Ha en {res_h2.nfev} evals")
# Valor esperado: -1.857275 Ha
```

### Estado fundamental y primer estado excitado de $H_2$ con VQD

Usando `vqd_ansatz` (8 parámetros) con `k = 2`, `betas = [33, 33]` y un punto inicial cercano a la solución (*bootstrapping*):

```python
k_h2 = 2
betas_h2 = [33, 33]
x0_vqd_h2 = [1.164, -0.2438, 0.0009358, 0.06745, 1.990, 0.0981, 0.6154, 0.5454]

prev_states_h2, prev_params_h2, energies_h2 = [], [], []
for step in range(1, k_h2 + 1):
    if step > 1:
        prev_states_h2.append(vqd_ansatz.assign_parameters(prev_params_h2))
    res = minimize(
        cost_func_vqd,
        x0_vqd_h2,
        args=(vqd_ansatz, prev_states_h2, step, betas_h2, estimator, sampler, H2_op, 0, None),
        method="COBYLA",
        options={"tol": 1e-3, "maxiter": 2000},
    )
    prev_params_h2 = res.x
    energies_h2.append(res.fun)

print("H2 VQD [E_0, E_1] (Hartree):", energies_h2)
# Resultado esperado: [-1.857267 Ha, -1.032287 Ha]
```

---

## 4. Optimización combinatoria: Max-Cut completo con QAOA

Resolvemos de principio a fin el problema **Max-Cut** sobre el grafo no dirigido de 4 nodos y 5 aristas unitarias presentado en los Temas 3 y 4. Recordando la derivación del Tema 4:

$$\hat{H} = \sum_{(i, j) \in E} \frac{w_{ij}}{2} Z_i Z_j, \qquad \text{offset} = -\sum_{(i, j) \in E} \frac{w_{ij}}{2} = -2.5$$

El valor de corte asociado a una partición es $C(\vec{z}) = -\big(\langle \hat{H} \rangle + \text{offset}\big)$. Para este grafo de 4 nodos y 5 aristas, el corte máximo posible vale **4 aristas** (separando $\{0, 2\}$ de $\{1, 3\}$, cadenas `0101` y `1010`).

### 4.1. Optimización de los parámetros del circuito QAOA

```python
import rustworkx as rx
from qiskit.circuit.library import QAOAAnsatz
from rustworkx.visualization import mpl_draw

# Definir el grafo de 4 nodos y 5 aristas unitarias
n = 4
G = rx.PyGraph()
G.add_nodes_from(range(n))
edges = [(0, 1, 1.0), (0, 2, 1.0), (0, 3, 1.0), (1, 2, 1.0), (2, 3, 1.0)]
G.add_edges_from(edges)

# Hamiltoniano de coste con factor w_ij / 2 = 0.5 por arista
max_hamiltonian = SparsePauliOp.from_list(
    [("IIZZ", 0.5), ("IZIZ", 0.5), ("IZZI", 0.5), ("ZIIZ", 0.5), ("ZZII", 0.5)]
)
offset = -sum(edge[2] for edge in edges) / 2  # -2.5

# Circuito QAOA de 2 capas (4 parámetros: gamma_0, gamma_1, beta_0, beta_1)
max_ansatz = QAOAAnsatz(max_hamiltonian, reps=2)

# Optimizar parámetros con COBYLA y StatevectorEstimator
estimator = StatevectorEstimator()
rng = np.random.default_rng(42)
x0 = 2 * np.pi * rng.random(max_ansatz.num_parameters)

result_qaoa = minimize(
    cost_func_vqe,
    x0,
    args=(max_ansatz, max_hamiltonian, estimator),
    method="COBYLA",
)

eigenvalue = cost_func_vqe(result_qaoa.x, max_ansatz, max_hamiltonian, estimator)
print(f"Valor esperado <H>: {eigenvalue:.4f}")
print(f"Objetivo -C(z) = <H> + offset: {eigenvalue + offset:.4f}")
print(f"Valor medio del corte C(z): {-(eigenvalue + offset):.4f}")
```

### 4.2. Muestreo de la partición óptima con `Sampler` y visualización

En QAOA, una vez hallados los ángulos óptimos `result_qaoa.x` mediante `Estimator`, la solución binaria del grafo se extrae **muestreando el circuito** con `Sampler` tras fijar dichos parámetros y añadir mediciones:

```python
from qiskit.visualization import plot_distribution

# Enlazar los parámetros óptimos y añadir mediciones en todos los qubits
qc_sol = max_ansatz.assign_parameters(result_qaoa.x)
qc_sol.measure_all()

shots = 1024
sampler = StatevectorSampler()
counts = sampler.run([qc_sol], shots=shots).result()[0].data.meas.get_counts()

# Graficar la distribución de bitstrings muestreados
plot_distribution(counts)

# Seleccionar la cadena más probable y revertir el orden (Qiskit usa little-endian)
best_bitstring = max(counts.items(), key=lambda kv: kv[1])[0]
x_sol = np.asarray([int(bit) for bit in reversed(best_bitstring)])

# Calcular el número exacto de aristas cortadas por esa partición
cut_value = sum(w for u, v, w in edges if x_sol[u] != x_sol[v])
print(f"Mejor bitstring: {best_bitstring} -> partición por nodo: {x_sol} -> corte: {cut_value}")

# Colorear los dos grupos de nodos en el grafo
colors = ["r" if x_sol[i] == 0 else "c" for i in range(n)]
mpl_draw(
    G,
    pos=rx.shell_layout(G),
    with_labels=True,
    edge_labels=str,
    node_color=colors,
)
```

> **Detalle de convención en Qiskit:** al leer `best_bitstring` devuelto por `get_counts()`, el carácter más a la izquierda corresponde al qubit `n - 1` y el más a la derecha al qubit `0`. Por ello es imprescindible aplicar `reversed(best_bitstring)` antes de asignar cada bit a su nodo correspondiente del grafo `G`.

### Referencias

* IBM Quantum Learning: [Variational Algorithm Design - Examples and applications](https://quantum.cloud.ibm.com/learning/en/courses/variational-algorithm-design/examples-and-applications)
* Farhi, E., Goldstone, J., & Gutmann, S. (2014). *A Quantum Approximate Optimization Algorithm*. [arXiv:1411.4028](https://arxiv.org/abs/1411.4028)
* SciPy Optimization Reference: [`scipy.optimize.minimize`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html)
