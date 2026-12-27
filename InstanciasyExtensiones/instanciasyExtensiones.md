# Tema 6: Instancias y Extensiones de Algoritmos Variacionales

[Anterior: Tema 5 - Bucles de Optimización](../BuclesDeOptimizacion/buclesDeOptimizacion.md) | [Volver al índice](../README.md) | [Siguiente: Tema 7 - Ejemplos y Aplicaciones](../EjemplosyAplicaciones/ejemplosyAplicaciones.md)

En este tema se aplica el marco modular de los temas anteriores a cuatro algoritmos variacionales concretos que ilustran técnicas de diseño reutilizables en algoritmos propios (pesos en la función de costo, términos de penalización de solapamiento y regresión por muestreo):

* **VQE** (*Variational Quantum Eigensolver*, Peruzzo et al., 2014).
* **SSVQE** (*Subspace Search VQE*, Nakanishi et al., 2019).
* **VQD** (*Variational Quantum Deflation*, Higgott et al., 2019).
* **QSR** (*Quantum Sampling Regression*, Rivero et al., 2020).

## Índice

1. [Variational Quantum Eigensolver (VQE)](#1-variational-quantum-eigensolver-vqe)
   1. [Esquema teórico y flujo Qiskit Patterns](#11-esquema-teórico-y-flujo-qiskit-patterns)
   2. [Implementación local y en hardware IBM Quantum](#12-implementación-local-y-en-hardware-ibm-quantum)
2. [Subspace Search VQE (SSVQE)](#2-subspace-search-vqe-ssvqe)
   1. [Conservación de ortogonalidad y pesos decrecientes](#21-conservación-de-ortogonalidad-y-pesos-decrecientes)
   2. [Implementación de la función de costo de SSVQE](#22-implementación-de-la-función-de-costo-de-ssvqe)
3. [Variational Quantum Deflation (VQD)](#3-variational-quantum-deflation-vqd)
   1. [Penalización de solapamiento y Hamiltoniano efectivo](#31-penalización-de-solapamiento-y-hamiltoniano-efectivo)
   2. [Implementación con cálculo de solapamientos (`Sampler` + `Estimator`)](#32-implementación-con-cálculo-de-solapamientos-sampler--estimator)
4. [Quantum Sampling Regression (QSR)](#4-quantum-sampling-regression-qsr)
   1. [Expansión de Fourier y ecuaciones normales](#41-expansión-de-fourier-y-ecuaciones-normales)
   2. [Escalado, sobre-muestreo y sub-muestreo](#42-escalado-sobre-muestreo-y-sub-muestreo)
5. [Tabla comparativa de los cuatro algoritmos](#5-tabla-comparativa-de-los-cuatro-algoritmos)

---

## 1. Variational Quantum Eigensolver (VQE)

**VQE** es el algoritmo variacional de referencia para estimar el autovalor mínimo (estado fundamental) de un observable $\hat{H}$, y sirve de plantilla base para casi todas las extensiones posteriores.

<div align="center">
<img src="src/instances-vqe.svg" width="80%" alt="Esquema del algoritmo VQE">
</div>

*Figura 1. Esquema de VQE: estado de referencia, ansatz, evaluación de $\langle \hat{H} \rangle$ y actualización iterativa de parámetros.*

### 1.1. Esquema teórico y flujo Qiskit Patterns

Los cuatro pasos del marco **Qiskit Patterns** aplicados a VQE son:

1. **Mapear el problema clásico a un problema cuántico:** definir el operador de referencia $U_R$, la forma variacional $U_V(\vec{\theta})$, el observable $\hat{H}$ y la función de costo $C(\vec{\theta}) = \langle \psi(\vec{\theta}) | \hat{H} | \psi(\vec{\theta}) \rangle$.
2. **Optimizar circuitos para ejecución en hardware:** transpilar el ansatz a las puertas nativas (ISA) con `generate_preset_pass_manager` y adaptar el *layout* del observable con `apply_layout`.
3. **Ejecutar mediante primitivas:** correr el bucle iterativo en `StatevectorEstimator` (depuración local) o dentro de un bloque `Batch`/`Session` en `EstimatorV2` (hardware real).
4. **Posprocesar en formato clásico:** inspeccionar la convergencia, la energía mínima y los parámetros óptimos $\vec{\theta}^*$, utilizables como punto inicial para refinamientos posteriores.

### 1.2. Implementación local y en hardware IBM Quantum

Consideramos el observable de 2 qubits $\hat{O}_1 = 2II - 2XX + 3YY - 3ZZ$, cuyo autovalor mínimo exacto es $\lambda_0 = -6$:

```python
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import TwoLocal
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp
from scipy.optimize import minimize

# Paso 1: Observable, estado de referencia |01> y forma variacional TwoLocal
observable = SparsePauliOp.from_list([("II", 2), ("XX", -2), ("YY", 3), ("ZZ", -3)])

reference_circuit = QuantumCircuit(2)
reference_circuit.x(0)

variational_form = TwoLocal(
    2,
    rotation_blocks=["rz", "ry"],
    entanglement_blocks="cx",
    entanglement="linear",
    reps=1,
)
ansatz = reference_circuit.compose(variational_form)

def cost_func_vqe(parameters, ansatz, hamiltonian, estimator):
    estimator_job = estimator.run([(ansatz, hamiltonian, [parameters])])
    return float(estimator_job.result()[0].data.evs[0])

# Ejecución local en StatevectorEstimator
estimator = StatevectorEstimator()
x0 = np.ones(ansatz.num_parameters)

result = minimize(
    cost_func_vqe,
    x0,
    args=(ansatz, observable, estimator),
    method="COBYLA",
)
print(f"VQE simulador -> mínimo: {result.fun:.8f} en {result.nfev} evaluaciones")
# Resultado esperado: -6.00000000 en ~136 evaluaciones
```

Para llevar el mismo VQE a un procesador real de IBM Quantum (Pasos 2 y 3 de Qiskit Patterns):

```python
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import Batch, EstimatorV2 as RuntimeEstimator, QiskitRuntimeService

service = QiskitRuntimeService()
backend = service.least_busy(operational=True, simulator=False)

# Paso 2: Transpilación ISA y reasignación de layout al observable
pm = generate_preset_pass_manager(backend=backend, optimization_level=3)
isa_ansatz = pm.run(ansatz)
isa_observable = observable.apply_layout(layout=isa_ansatz.layout)

# Paso 3: Ejecución iterativa en Batch con mitigación T-REx (resilience_level=1)
with Batch(backend=backend) as batch:
    rt_estimator = RuntimeEstimator(mode=batch)
    rt_estimator.options.resilience_level = 1
    rt_estimator.options.default_shots = 10_000

    result_hw = minimize(
        cost_func_vqe,
        x0,
        args=(isa_ansatz, isa_observable, rt_estimator),
        method="COBYLA",
        options={"maxiter": 200, "disp": True},
    )

print(result_hw)
```

---

## 2. Subspace Search VQE (SSVQE)

**SSVQE** extiende VQE para hallar simultáneamente los primeros $k$ autovalores $\lambda_0 < \lambda_1 < \dots < \lambda_{k-1}$ de $\hat{H}$ en un **único bucle de optimización**, introduciendo **pesos positivos decrecientes** en la función de costo.

<div align="center">
<img src="src/instances-ssvqe.svg" width="80%" alt="Esquema del algoritmo Subspace Search VQE (SSVQE)">
</div>

*Figura 2. SSVQE aplica una misma forma variacional $U_V(\vec{\theta})$ sobre $k$ estados de referencia mutuamente ortogonales y pondera sus energías con pesos $w_0 > w_1 > \dots > w_{k-1}$.*

### 2.1. Conservación de ortogonalidad y pesos decrecientes

Se eligen $k$ estados de referencia mutuamente ortogonales $\{|\rho_j\rangle\}_{j=0}^{k-1}$ ($\langle \rho_j | \rho_l \rangle = \delta_{jl}$), fáciles de preparar desde la base computacional mediante puertas de Pauli `X` (por ejemplo $|00\rangle, |01\rangle, |10\rangle, \dots$). A todos ellos se les aplica la **misma** forma variacional unitaria $U_V(\vec{\theta})$, y la función de costo es la suma ponderada:

$$C(\vec{\theta}) := \sum_{j=0}^{k-1} w_j \langle \rho_j | U_V^\dagger(\vec{\theta}) \hat{H} U_V(\vec{\theta}) | \rho_j \rangle = \sum_{j=0}^{k-1} w_j \langle \psi_j(\vec{\theta}) | \hat{H} | \psi_j(\vec{\theta}) \rangle$$

con pesos estrictamente decrecientes $w_0 > w_1 > \dots > w_{k-1} > 0$.

La clave matemática reside en que toda transformación unitaria conserva el producto interno:

$$\langle \psi_j(\vec{\theta}) | \psi_l(\vec{\theta}) \rangle = \langle \rho_j | U_V^\dagger(\vec{\theta}) U_V(\vec{\theta}) | \rho_l \rangle = \langle \rho_j | \rho_l \rangle = \delta_{jl}$$

Al ser $w_0$ el peso mayor, el optimizador prioriza llevar $U_V(\vec{\theta})|\rho_0\rangle$ al autoestado de menor energía $|\phi_0\rangle$. Por conservación de la ortogonalidad, el resto de estados $U_V(\vec{\theta})|\rho_j\rangle$ ($j \ge 1$) queda automáticamente confinado al subespacio ortogonal $\{\lambda_1, \dots, \lambda_{N-1}\}$. Por inducción, $w_1$ empuja $|\psi_1\rangle$ hacia $|\phi_1\rangle$, $w_2$ hacia $|\phi_2\rangle$, y así sucesivamente hasta el $k$-ésimo autoestado.

### 2.2. Implementación de la función de costo de SSVQE

A diferencia de VQD, SSVQE no requiere circuitos de solapamiento ni una primitiva `Sampler`, ya que la ortogonalidad está garantizada por construcción unitaria:

```python
def cost_func_ssvqe(params, initialized_ansatz_list, weights, hamiltonian, estimator):
    """Evalúa la suma ponderada de energías de SSVQE en una sola llamada de Estimator."""
    pubs = [(circ, hamiltonian, [params]) for circ in initialized_ansatz_list]
    results = estimator.run(pubs).result()
    energies = [float(res.data.evs[0]) for res in results]
    return float(np.dot(energies, weights))

# Ejemplo para encontrar los k=3 primeros autovalores de observable
ref_states = []
for bits in ["00", "01", "10"]:
    qc_ref = QuantumCircuit(2)
    for idx, b in enumerate(reversed(bits)):
        if b == "1":
            qc_ref.x(idx)
    ref_states.append(qc_ref.compose(variational_form))

weights = [3.0, 2.0, 1.0]  # w_0 > w_1 > w_2 > 0
res_ssvqe = minimize(
    cost_func_ssvqe,
    np.ones(variational_form.num_parameters),
    args=(ref_states, weights, observable, estimator),
    method="COBYLA",
)

# Recuperar cada autovalor individual con los parámetros óptimos
individual_pubs = [(c, observable, [res_ssvqe.x]) for c in ref_states]
individual_energies = [float(r.data.evs[0]) for r in estimator.run(individual_pubs).result()]
print("Autovalores estimados por SSVQE:", individual_energies)
```

---

## 3. Variational Quantum Deflation (VQD)

**VQD** calcula los primeros $k$ autovalores de forma **secuencial** (ejecutando $k$ optimizaciones) añadiendo un **término de penalización** que castiga el solapamiento con los autoestados ya descubiertos.

<div align="center">
<img src="src/instances-vqd.svg" width="80%" alt="Esquema del algoritmo Variational Quantum Deflation (VQD)">
</div>

*Figura 3. VQD añade penalizaciones proporcionales a $\beta_j |\langle \psi(\vec{\theta})|\psi(\vec{\theta}^j)\rangle|^2$ para forzar ortogonalidad con los estados de menor energía.*

### 3.1. Penalización de solapamiento y Hamiltoniano efectivo

1. En el paso $0$, se ejecuta VQE estándar para hallar $\lambda_0$ y los parámetros óptimos $\vec{\theta}^0$ de $|\psi(\vec{\theta}^0)\rangle$.
2. Para el primer estado excitado ($l = 1$), se minimiza:

$$C_1(\vec{\theta}) := \langle \psi(\vec{\theta}) | \hat{H} | \psi(\vec{\theta}) \rangle + \beta_0 \, |\langle \psi(\vec{\theta}) | \psi(\vec{\theta}^0) \rangle|^2$$

donde la penalización $\beta_0$ debe ser estrictamente mayor que el salto energético $\lambda_1 - \lambda_0$. Minimizar $C_1$ equivale a ejecutar VQE sobre el Hamiltoniano efectivo desplazado $\hat{H}_1 := \hat{H} + \beta_0 |\psi(\vec{\theta}^0)\rangle\langle\psi(\vec{\theta}^0)|$, que eleva la energía de $|\phi_0\rangle$ por encima de $\lambda_1$ convirtiendo a $|\phi_1\rangle$ en el nuevo estado fundamental del operador efectivo.

3. De forma general, para el $l$-ésimo estado excitado ($l = 0, \dots, k-1$), se minimiza:

$$C_l(\vec{\theta}) = \langle \psi(\vec{\theta}) | \hat{H} | \psi(\vec{\theta}) \rangle + \sum_{j=0}^{l-1} \beta_j \, |\langle \psi(\vec{\theta}) | \psi(\vec{\theta}^j) \rangle|^2$$

### 3.2. Implementación con cálculo de solapamientos (`Sampler` + `Estimator`)

El solapamiento $|\langle \psi(\vec{\theta}) | \psi(\vec{\theta}^j) \rangle|^2$ se estima mediante el circuito de cómputo y descómputo (*Compute-Uncompute*): se compone $U_A(\vec{\theta})$ con $U_A^\dagger(\vec{\theta}^j)$ y se mide con `Sampler` la probabilidad $p_0$ de observar la cadena nula $|0\dots 0\rangle$:

```python
from qiskit.primitives import StatevectorSampler

def calculate_overlaps(ansatz, prev_circuits, parameters, sampler):
    def create_fidelity_circuit(circuit_1, circuit_2):
        c1 = circuit_1.remove_final_measurements(inplace=False)
        c2 = circuit_2.remove_final_measurements(inplace=False)
        circuit = c1.compose(c2.inverse())
        circuit.measure_all()
        return circuit

    overlaps = []
    for prev_circuit in prev_circuits:
        fidelity_circuit = create_fidelity_circuit(ansatz, prev_circuit)
        sampler_job = sampler.run([(fidelity_circuit, parameters)])
        meas_data = sampler_job.result()[0].data.meas
        counts_0 = meas_data.get_int_counts().get(0, 0)
        overlaps.append(counts_0 / meas_data.num_shots)

    return np.array(overlaps)

def cost_func_vqd(parameters, ansatz, prev_states, step, betas, estimator, sampler, hamiltonian):
    estimator_job = estimator.run([(ansatz, hamiltonian, [parameters])])
    penalty = 0.0
    if step > 1:
        overlaps = calculate_overlaps(ansatz, prev_states, parameters, sampler)
        penalty = float(np.sum([np.real(betas[i] * ov) for i, ov in enumerate(overlaps)]))
    energy = float(estimator_job.result()[0].data.evs[0])
    return energy + penalty

# Calcular los 3 primeros autovalores de observable (exactos: -6, 4, 4)
vqd_ansatz = TwoLocal(2, rotation_blocks=["ry", "rz"], entanglement_blocks="cz", reps=1)
sampler = StatevectorSampler()
k = 3
betas = [33, 33, 33]
x0 = np.zeros(vqd_ansatz.num_parameters)

prev_states, prev_opt_parameters, eigenvalues = [], [], []
for step in range(1, k + 1):
    if step > 1:
        prev_states.append(vqd_ansatz.assign_parameters(prev_opt_parameters))
    res = minimize(
        cost_func_vqd,
        x0,
        args=(vqd_ansatz, prev_states, step, betas, estimator, sampler, observable),
        method="COBYLA",
        options={"maxiter": 200},
    )
    prev_opt_parameters = res.x
    eigenvalues.append(res.fun)

print("Autovalores VQD:", eigenvalues)  # aprox. [-6.00, 4.02, 5.61]
```

> **Nota sobre hardware real:** como `create_fidelity_circuit` genera circuitos nuevos al vuelo, en hardware real dichos circuitos de fidelidad también deben transpilase con `generate_preset_pass_manager` antes de enviarse al `Sampler` (véase el Tema 7).

---

## 4. Quantum Sampling Regression (QSR)

Una limitación práctica de VQE y VQD es la necesidad de enviar decenas o cientos de llamadas secuenciales al ordenador cuántico dentro del bucle iterativo. **QSR** sustituye ese bucle cuántico-clásico por **una sola tanda de muestreo cuántico** seguida de una regresión y optimización global puramente clásica.

<div align="center">
<img src="src/instances-qsr.svg" width="80%" alt="Esquema de Quantum Sampling Regression (QSR)">
</div>

*Figura 4. QSR muestrea la superficie de costo en un lote único, reconstruye su serie de Fourier clásica y halla el mínimo global en un ordenador clásico.*

### 4.1. Expansión de Fourier y ecuaciones normales

Para circuitos compuestos por puertas de rotación cuántica estándar, el valor esperado $C(\theta) = \langle \psi(\theta) | \hat{H} | \psi(\theta) \rangle$ es una función periódica de ancho de banda finito $S$ que puede escribirse exactamente como una serie de Fourier trigonométrica:

$$C(\theta) = a_0 + \sum_{k=1}^{S} \Big[a_k \cos(k\theta) + b_k \sin(k\theta)\Big]$$

Esta expansión posee $2S + 1$ coeficientes desconocidos $\mathbf{a} = (a_0, a_1, b_1, \dots, a_S, b_S)^T$. Al evaluar $C(\theta)$ en el ordenador cuántico en $2S + 1$ puntos $\{\theta_1, \dots, \theta_{2S+1}\}$ (todos en un único lote), se obtiene el sistema lineal:

$$\begin{pmatrix} 1 & \cos(\theta_1) & \sin(\theta_1) & \cdots & \sin(S\theta_1) \\ 1 & \cos(\theta_2) & \sin(\theta_2) & \cdots & \sin(S\theta_2) \\ \vdots & \vdots & \vdots & \ddots & \vdots \\ 1 & \cos(\theta_{2S+1}) & \sin(\theta_{2S+1}) & \cdots & \sin(S\theta_{2S+1}) \end{pmatrix} \begin{pmatrix} a_0 \\ a_1 \\ b_1 \\ \vdots \\ b_S \end{pmatrix} = \begin{pmatrix} C(\theta_1) \\ C(\theta_2) \\ \vdots \\ C(\theta_{2S+1}) \end{pmatrix} \quad \Longleftrightarrow \quad F\mathbf{a} = \mathbf{c}$$

Como las evaluaciones cuánticas $\mathbf{c}$ contienen ruido, el sistema suele ser sobredeterminado o inconsistente. Se resuelve en el sentido de mínimos cuadrados mediante las **ecuaciones normales**:

$$F^\dagger F \mathbf{a} = F^\dagger \mathbf{c}$$

Una vez obtenidos los coeficientes $\mathbf{a}$, disponemos de la expresión analítica reconstruida $\hat{C}(\theta)$ en el ordenador clásico, donde podemos aplicar cualquier optimizador global sin volver a consultar la QPU.

### 4.2. Escalado, sobre-muestreo y sub-muestreo

Para un ansatz con $p$ parámetros donde cada parámetro $\theta_i$ tiene ancho de banda $S_i$, el número total de evaluaciones necesarias para la reconstrucción exacta crece como el producto:

$$T = \prod_{i=1}^{p} (2S_i + 1) \le (2S_{\max} + 1)^p$$

Tratar el número de muestras $T$ (o $S_{\max}$) como un hiperparámetro ofrece dos regímenes de diseño útiles:

* **Sobre-muestreo (*over-sampling*, muestras $> T$):** reduce la varianza causada por el ruido cuántico y mejora la precisión de la regresión.
* **Sub-muestreo (*under-sampling*, muestras $< T$):** reduce el tiempo de cómputo cuántico y actúa como filtro paso-bajo que suaviza el paisaje de costo, pudiendo eliminar mínimos locales espurios de alta frecuencia.

---

## 5. Tabla comparativa de los cuatro algoritmos

| Algoritmo | Objetivo | Idea de diseño clave | Llamadas cuánticas | Requisitos de primitivas |
| --- | --- | --- | --- | --- |
| **VQE** | Estado fundamental ($\lambda_0$) | Teorema variacional directo | Iterativas (1 bucle) | `Estimator` |
| **SSVQE** | Primeros $k$ estados ($\lambda_0 \dots \lambda_{k-1}$) | Referencias ortogonales + pesos $w_j$ decrecientes | Iterativas (1 bucle, $k$ circuitos/paso) | `Estimator` |
| **VQD** | Primeros $k$ estados ($\lambda_0 \dots \lambda_{k-1}$) | Penalización de solapamiento $\beta_j |\langle\psi|\psi^j\rangle|^2$ | Iterativas ($k$ bucles secuenciales) | `Estimator` + `Sampler` |
| **QSR** | Mínimo global de $C(\vec{\theta})$ | Serie de Fourier + mínimos cuadrados clásicos | Un único lote inicial ($T$ muestras) | `Estimator` |

### Referencias

* Peruzzo, A., et al. (2014). *A variational eigenvalue solver on a photonic quantum processor*. Nature Communications, 5, 4213. [arXiv:1304.3061](https://arxiv.org/abs/1304.3061)
* Nakanishi, K. M., Mitarai, K., & Fujii, K. (2019). *Subspace-search variational quantum eigensolver for excited states*. Physical Review Research, 1(3), 033062. [arXiv:1810.09434](https://arxiv.org/abs/1810.09434)
* Higgott, O., Wang, D., & Brierley, S. (2019). *Variational Quantum Computation of Excited States*. Quantum, 3, 156. [arXiv:1805.08138](https://arxiv.org/abs/1805.08138)
* Rivero, P., et al. (2020). *Quantum Sampling Regression*. [arXiv:2012.02338](https://arxiv.org/abs/2012.02338)
* IBM Quantum Learning: [Variational Algorithm Design - Instances and extensions](https://quantum.cloud.ibm.com/learning/en/courses/variational-algorithm-design/instances-and-extensions)
