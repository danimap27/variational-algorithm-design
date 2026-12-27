# Tema 4: Funciones de Costo y Primitivas de Qiskit

[Anterior: Tema 3 - Ansätze y Formas Variacionales](../AnsatzeyFormasVariacionales/ansatzeyFormasVariacionales.md) | [Volver al índice](../README.md) | [Siguiente: Tema 5 - Bucles de Optimización](../BuclesDeOptimizacion/buclesDeOptimizacion.md)

Una **función de costo** $C(\vec{\theta})$ traduce el objetivo del problema en una magnitud escalar que el optimizador clásico intenta minimizar (o maximizar). En este tema se explica cómo las primitivas de Qiskit (`Sampler` y `Estimator`) evalúan funciones de costo sobre estados cuánticos, cómo mapear problemas combinatorios como Max-Cut a operadores de Pauli y cómo configurar las estrategias de **supresión** y **mitigación de errores** para equilibrar velocidad y precisión en hardware real.

<div align="center">
<img src="src/cost-function-workflow.svg" width="85%" alt="Flujo de diseño de la función de costo y primitivas">
</div>

*Figura 1. Componentes clave de la función de costo: primitivas (`Sampler` y `Estimator`), supresión de errores y mitigación de errores.*

## Índice

1. [Las primitivas de Qiskit: `Sampler` y `Estimator`](#1-las-primitivas-de-qiskit-sampler-y-estimator)
   1. [La primitiva `Sampler`](#11-la-primitiva-sampler)
   2. [La primitiva `Estimator` y la descomposición de Pauli](#12-la-primitiva-estimator-y-la-descomposición-de-pauli)
   3. [Ejemplo guiado: cálculo de $\langle 2X - Z \rangle_+$](#13-ejemplo-guiado-cálculo-de-2x---z_)
2. [Definición de funciones de costo en VQE y ejecución en hardware](#2-definición-de-funciones-de-costo-en-vqe-y-ejecución-en-hardware)
3. [Mapeo de sistemas no físicos: Max-Cut a operadores de Pauli](#3-mapeo-de-sistemas-no-físicos-max-cut-a-operadores-de-pauli)
4. [Estrategia de medición: velocidad frente a precisión](#4-estrategia-de-medición-velocidad-frente-a-precisión)
   1. [Supresión de errores y transpilación ISA (`optimization_level`)](#41-supresión-de-errores-y-transpilación-isa-optimization_level)
   2. [Mitigación de errores: compromiso sesgo-varianza, T-REx y ZNE](#42-mitigación-de-errores-compromiso-sesgo-varianza-t-rex-y-zne)
   3. [Ejecución comparativa de niveles de resiliencia en IBM Quantum](#43-ejecución-comparativa-de-niveles-de-resiliencia-en-ibm-quantum)

---

## 1. Las primitivas de Qiskit: `Sampler` y `Estimator`

En mecánica cuántica, un estado se representa mediante un vector columna complejo normalizado $|\psi\rangle$ y una propiedad medible mediante un operador lineal hermítico $\hat{H} = \hat{H}^\dagger$ (un **observable**). Qiskit ofrece dos primitivas V2 fundamentales para interactuar con simuladores y procesadores cuánticos:

* **`Sampler`:** dado un circuito que prepara $|\psi\rangle$, devuelve muestras (cadenas de bits) que permiten estimar la distribución de probabilidad en la base computacional.
* **`Estimator`:** dados un circuito $|\psi\rangle$ y uno o varios observables $\hat{H}$, devuelve el valor esperado $\langle \psi | \hat{H} | \psi \rangle$.

### 1.1. La primitiva `Sampler`

`Sampler` estima la probabilidad de observar cada estado de la base computacional $|k\rangle$ tras ejecutar el circuito múltiples veces (*shots*):

$$p_k = |\langle k | \psi \rangle|^2 \qquad \forall k \in \{0, 1, \dots, 2^n - 1\}$$

Como el número de salidas posibles crece exponencialmente ($2^n$), reconstruir una distribución **densa** exige un número exponencial de *shots*. Por ello `Sampler` solo resulta eficiente cuando el estado objetivo produce una distribución **dispersa** (*sparse*), concentrada en un número a lo sumo polinómico de cadenas de bits:

$$|\psi\rangle = \sum_{k}^{\text{Poly}(n)} w_k |k\rangle$$

### 1.2. La primitiva `Estimator` y la descomposición de Pauli

El valor esperado de un observable hermítico $\hat{H}$ con autoestados $|\lambda\rangle$ y autovalores $\lambda$ es el promedio ponderado por las probabilidades $p_\lambda = |\langle \lambda | \psi \rangle|^2$:

$$\langle \hat{H} \rangle_\psi := \sum_{\lambda} p_\lambda \lambda = \langle \psi | \hat{H} | \psi \rangle$$

En general no conocemos de antemano la transformación unitaria $V$ que diagonaliza $\hat{H} = V^\dagger \Lambda V$ (si conociéramos sus autovalores no necesitaríamos el algoritmo variacional). Para resolverlo, `Estimator` descompone $\hat{H}$ en la base de cadenas de Pauli $\hat{P}_k = \sigma_{k_{n-1}} \otimes \dots \otimes \sigma_{k_0}$ con $\sigma_j \in \{I, X, Y, Z\}$:

$$\hat{H} = \sum_{k=0}^{4^n - 1} w_k \hat{P}_k$$

Cada matriz de Pauli posee diagonalización conocida $\hat{P}_k = V_k^\dagger \Lambda_k V_k$:

| Operador | Matriz $\sigma$ | Cambio de base $V$ | Autovalores $\Lambda$ |
| :---: | :---: | :---: | :---: |
| $I$ | $\begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix}$ | $I$ | $\text{diag}(1, 1)$ |
| $X$ | $\begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}$ | $H$ | $\text{diag}(1, -1)$ |
| $Y$ | $\begin{pmatrix} 0 & -i \\ i & 0 \end{pmatrix}$ | $H S^\dagger$ | $\text{diag}(1, -1)$ |
| $Z$ | $\begin{pmatrix} 1 & 0 \\ 0 & -1 \end{pmatrix}$ | $I$ | $\text{diag}(1, -1)$ |

`Estimator` añade las rotaciones de cambio de base $V_k$ antes de medir en la base $Z$ (agrupando además los términos de Pauli que conmutan entre sí para reducir circuitos) y combina linealmente los resultados:

$$\langle \hat{H} \rangle_\psi = \sum_{k=0}^{4^n - 1} w_k \sum_{j=0}^{2^n - 1} p_{kj}\,\lambda_{kj}, \qquad p_{kj} = |\langle j | V_k | \psi \rangle|^2$$

Para que esta evaluación sea eficiente en número de circuitos, la descomposición de Pauli de $\hat{H}$ debe ser **dispersa**, con $\mathcal{O}(\text{Poly}(n))$ términos distintos de cero.

### 1.3. Ejemplo guiado: cálculo de $\langle 2X - Z \rangle_+$

Consideremos el estado $|+\rangle = H|0\rangle$ y el observable:

$$\hat{H} = \begin{pmatrix} -1 & 2 \\ 2 & 1 \end{pmatrix} = 2X - Z$$

Su valor esperado exacto es $\langle + | 2X - Z | + \rangle = 2(1) - 0 = 2$. Como $X$ y $Z$ no conmutan, para calcularlo manualmente con `StatevectorSampler` construimos un circuito auxiliar por cada término (añadiendo $H$ para medir $X$ y $I$ para medir $Z$) y lo comparamos con `StatevectorEstimator`:

```python
import numpy as np
from qiskit import QuantumCircuit
from qiskit.primitives import StatevectorEstimator, StatevectorSampler
from qiskit.quantum_info import SparsePauliOp

# Estado |+> = H|0> y observable H = 2X - Z
original_circuit = QuantumCircuit(1)
original_circuit.h(0)
H = SparsePauliOp(["X", "Z"], [2, -1])

# Construir circuitos auxiliares para cambiar de base antes de medir en Z
aux_circuits = []
for pauli in H.paulis:
    aux_circ = original_circuit.copy()
    aux_circ.barrier()
    if str(pauli) == "X":
        aux_circ.h(0)
    elif str(pauli) == "Y":
        aux_circ.sdg(0)
        aux_circ.h(0)
    aux_circ.measure_all()
    aux_circuits.append(aux_circ)

# 1) Cálculo manual mediante StatevectorSampler (con ruido estadístico de shots)
shots = 10_000
sampler = StatevectorSampler()
job = sampler.run(aux_circuits, shots=shots)

expvals = []
for index, pauli in enumerate(H.paulis):
    counts = job.result()[index].data.meas.get_counts()
    p0 = counts.get("0", 0) / shots
    p1 = counts.get("1", 0) / shots
    # Autovalores de X, Y y Z son +1 para |0> y -1 para |1> en la base rotada
    expvals.append(p0 - p1)

total_sampler = float(np.sum(H.coeffs * expvals).real)
print(f"Sampler  -> <X>={expvals[0]:.4f}, <Z>={expvals[1]:.4f}, <H>={total_sampler:.4f}")

# 2) Cálculo directo y exacto con StatevectorEstimator
estimator = StatevectorEstimator()
observables = [*H.paulis, H]
evs = estimator.run([(original_circuit, observables)]).result()[0].data.evs
print(f"Estimator -> <X>={evs[0]:.4f}, <Z>={evs[1]:.4f}, <H>={evs[2]:.4f}")
```

Con 10 000 *shots*, `StatevectorSampler` devuelve un valor próximo a `1.996` (fluctuación estadística de muestreo), mientras que `StatevectorEstimator` devuelve exactamente `2.0000`.

---

## 2. Definición de funciones de costo en VQE y ejecución en hardware

Para hallar el estado fundamental de un Hamiltoniano $\hat{\mathcal{H}}$, la función de costo recibe un vector de parámetros y devuelve la estimación de energía mediante un PUB (*Primitive Unified Bloc*) `(circuit, hamiltonian, params)`:

```python
from qiskit.circuit.library import TwoLocal

def cost_func_vqe(params, circuit, hamiltonian, estimator):
    """Evalúa <psi(params)|H|psi(params)> con un Estimator V2."""
    pub = (circuit, hamiltonian, params)
    cost = estimator.run([pub]).result()[0].data.evs
    return float(np.asarray(cost).squeeze())

# Ejemplo de 2 qubits: H = XX - 3YY, estado de referencia |01> y ansatz TwoLocal
observable = SparsePauliOp.from_list([("XX", 1), ("YY", -3)])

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

theta_list = 2 * np.pi * np.random.rand(ansatz.num_parameters)

# Depuración local con StatevectorEstimator
estimator = StatevectorEstimator()
print("Energía en simulador:", cost_func_vqe(theta_list, ansatz, observable, estimator))
```

Si la minimización falla, solo existen dos causas posibles:

1. **Limitación del ansatz:** el estado solución no pertenece al subespacio generado por $U_A(\vec{\theta})$.
2. **Limitación del optimizador:** el estado solución sí está en el espacio de búsqueda, pero el optimizador queda atrapado en un mínimo local o en una región plana.

### Ejecución en hardware real (ISA, `apply_layout` y `Batch`/`Session`)

En los procesadores reales de IBM Quantum es obligatorio transpilar el circuito al conjunto de instrucciones nativo del dispositivo (**ISA**, *Instruction Set Architecture*) mediante `generate_preset_pass_manager` y reordenar los qubits del observable con `observable.apply_layout(isa_ansatz.layout)` para reflejar el mapeo físico aplicado.

Además, se recomienda agrupar las llamadas en un `Batch` (o una `Session` en planes de pago para evitar colas entre iteraciones variacionales):

```python
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import Batch, EstimatorV2 as RuntimeEstimator, QiskitRuntimeService

service = QiskitRuntimeService()
backend = service.least_busy(
    operational=True, min_num_qubits=ansatz.num_qubits, simulator=False
)

# Transpilar circuito y adaptar el layout del observable al backend físico
pm = generate_preset_pass_manager(backend=backend, optimization_level=1)
isa_ansatz = pm.run(ansatz)
isa_observable = observable.apply_layout(layout=isa_ansatz.layout)

with Batch(backend=backend) as batch:
    rt_estimator = RuntimeEstimator(mode=batch)
    rt_estimator.options.resilience_level = 1
    rt_estimator.options.default_shots = 10_000
    cost_hw = cost_func_vqe(theta_list, isa_ansatz, isa_observable, rt_estimator)

print("Energía en hardware:", cost_hw)
```

---

## 3. Mapeo de sistemas no físicos: Max-Cut a operadores de Pauli

Dado un grafo no dirigido $G = (V, E)$ con matriz de pesos simétrica $w_{ij} = w_{ji}$, asignamos una variable binaria $x_i \in \{0, 1\}$ a cada nodo $i$ indicando su partición. El número total de aristas cortadas que deseamos **maximizar** es:

$$C(\vec{x}) = \sum_{i < j} w_{ij} \big(x_i (1 - x_j) + x_j (1 - x_i)\big) = \sum_{i, j} w_{ij} x_i (1 - x_j)$$

Como los operadores de Pauli $Z$ tienen autovalores $\{+1, -1\}$ en lugar de $\{0, 1\}$, aplicamos el cambio de variable:

$$z_i = 1 - 2x_i \quad \Longleftrightarrow \quad x_i = \frac{1 - z_i}{2} \qquad (x_i = 0 \to z_i = +1, \, x_i = 1 \to z_i = -1)$$

Sustituyendo en $C(\vec{x})$ y cambiando de signo para transformar la maximización en una **minimización** (natural en algoritmos variacionales):

$$-C(\vec{z}) = \sum_{i < j} \frac{w_{ij}}{2} z_i z_j - \sum_{i < j} \frac{w_{ij}}{2}$$

Identificando cada $z_i$ con el operador $Z_i = I^{\otimes (n-1-i)} \otimes Z \otimes I^{\otimes i}$ (puesto que $\langle x | Z_i | x \rangle = z_i$), el problema equivale a minimizar el valor esperado del Hamiltoniano de Ising $\hat{H}$ más una constante clásica (`offset`):

$$\hat{H} = \sum_{(i, j) \in E} \frac{w_{ij}}{2} Z_i Z_j, \qquad \text{offset} = -\sum_{(i, j) \in E} \frac{w_{ij}}{2}$$

Ejemplo para el grafo de 4 nodos y 5 aristas unitarias (cuyo `offset` es $-2.5$):

```python
import rustworkx as rx
from qiskit.circuit.library import QAOAAnsatz

edges = [(0, 1, 1.0), (0, 2, 1.0), (0, 3, 1.0), (1, 2, 1.0), (2, 3, 1.0)]
offset = -sum(edge[2] for edge in edges) / 2  # -2.5

# Operador de coste (multiplicado por 2 respecto a w_ij/2 o con coeficientes 0.5)
hamiltonian = SparsePauliOp.from_list(
    [("IIZZ", 0.5), ("IZIZ", 0.5), ("IZZI", 0.5), ("ZIIZ", 0.5), ("ZZII", 0.5)]
)

ansatz_qaoa = QAOAAnsatz(hamiltonian, reps=2)
x0 = 2 * np.pi * np.random.rand(ansatz_qaoa.num_parameters)

cost = cost_func_vqe(x0, ansatz_qaoa, hamiltonian, StatevectorEstimator())
print(f"Costo QAOA inicial: {cost:.4f} | Valor de corte estimado: {-(cost + offset):.4f}")
```

---

## 4. Estrategia de medición: velocidad frente a precisión

El ruido en los procesadores actuales vuelve estocásticas y sesgadas las evaluaciones de la función de costo, lo que dificulta la convergencia del optimizador. Mientras llegan los ordenadores tolerantes a fallos con corrección de errores cuántica (QEC), la **supresión** y la **mitigación de errores** permiten extraer resultados útiles a escala.

<div align="center">
<img src="src/cost-function-path-to-quantum-advantage.svg" width="80%" alt="Camino hacia la ventaja cuántica mediante mitigación y corrección de errores">
</div>

*Figura 2. Coste frente a complejidad de circuito: simulación clásica (exponencial), mitigación de errores y corrección de errores (lineal).*

### 4.1. Supresión de errores y transpilación ISA (`optimization_level`)

La **supresión de errores** actúa en tiempo de compilación (sobrecarga puramente clásica) para reducir la exposición del circuito al ruido físico:

* Descomposición en puertas nativas del backend (ISA).
* Selección de los qubits físicos con menor tasa de error (*layout*).
* Inserción óptima de puertas `SWAP` según la topología (*routing*).
* Simplificación y cancelación de puertas de 1 y 2 qubits.
* Inserción de secuencias de **desacoplamiento dinámico** (*dynamical decoupling*) en qubits inactivos para frenar la decoherencia.

En `generate_preset_pass_manager(backend=..., optimization_level=...)`, el nivel `0` apenas adapta el circuito sin optimizarlo, mientras que el nivel `3` aplica el conjunto completo de pasadas de optimización (recomendado por defecto).

```python
import matplotlib.pyplot as plt
from qiskit.circuit import Parameter
from qiskit_aer import AerSimulator

# Circuito de prueba de 2 qubits cuyo valor esperado ideal de ZZ es 2*sin^2(theta/2) - 1
theta = Parameter("theta")
qc = QuantumCircuit(2)
qc.x(1)
qc.h(0)
qc.cp(theta, 0, 1)
qc.h(0)
observables = SparsePauliOp.from_list([("ZZ", 1)])

phases = np.linspace(0, 2 * np.pi, 50)
individual_phases = [[phase] for phase in phases]

# Emular un backend real ruidoso con AerSimulator.from_backend(backend)
backend_sim = AerSimulator.from_backend(backend)
sim_estimator = RuntimeEstimator(mode=backend_sim)

# Comparar optimization_level = 0 frente a optimization_level = 3
results = {}
for opt_lvl in (0, 3):
    pm = generate_preset_pass_manager(backend=backend_sim, optimization_level=opt_lvl)
    isa_qc = pm.run(qc)
    isa_obs = observables.apply_layout(layout=isa_qc.layout)
    pub = (isa_qc, isa_obs, [individual_phases])
    results[opt_lvl] = sim_estimator.run([pub]).result()[0].data.evs[0]

plt.plot(phases, results[0], "o", label="opt=0")
plt.plot(phases, results[3], "o", label="opt=3")
plt.plot(phases, 2 * np.sin(phases / 2) ** 2 - 1, label="ideal")
plt.ylabel("Valor esperado <ZZ>")
plt.legend()
plt.show()
```

### 4.2. Mitigación de errores: compromiso sesgo-varianza, T-REx y ZNE

La **mitigación de errores** modela el ruido durante la ejecución y aplica posprocesado clásico para corregir los valores esperados estimados. Introduce un compromiso fundamental entre **sesgo** (*bias*) y **varianza**: reducir el sesgo sistemático producido por el ruido amplía la varianza estadística de la estimación, lo que obliga a aumentar el número de *shots* para mantener la precisión.

<div align="center">
<img src="src/cost-function-bias-variance-trade-off.svg" width="75%" alt="Compromiso entre sesgo y varianza en mitigación de errores">
</div>

*Figura 3. La mitigación de errores acerca la media al valor ideal (menor sesgo) a costa de ensanchar la distribución (mayor varianza), compensable aumentando los shots.*

En `EstimatorV2`, el parámetro `resilience_level` selecciona automáticamente el nivel de mitigación:

* **`resilience_level = 0`:** sin mitigación de errores.
* **`resilience_level = 1` (T-REx, *Twirled Readout Error Extinction*):** aplica *Pauli twirling* aleatorio (puertas `X` antes de la medición) tanto sobre el estado $|0\rangle^{\otimes n}$ de calibración como sobre el circuito objetivo, eliminando errores de lectura sin asumir un modelo de ruido concreto.

<div align="center">
<img src="src/cost-function-trex-data-collection.svg" width="80%" alt="Flujo de calibración y medida de T-REx">
</div>

*Figura 4. Recogida de datos de calibración y medición con Pauli twirling en T-REx.*

* **`resilience_level = 2` (ZNE, *Zero-Noise Extrapolation*):** amplifica deliberadamente el ruido del circuito por varios factores (por ejemplo, plegando puertas $U \to U U^\dagger U$), ejecuta cada versión amplificada y extrapola la curva resultante hacia el límite teórico de ruido cero.

<div align="center">
<img src="src/cost-function-zne-stages.svg" width="80%" alt="Etapas de Zero-Noise Extrapolation (ZNE)">
</div>

*Figura 5. Amplificación de ruido y extrapolación al límite sin ruido en ZNE.*

| Característica | `resilience_level = 1` (T-REx) | `resilience_level = 2` (ZNE) |
| --- | --- | --- |
| Supuestos sobre el ruido | Ninguno (solo lectura) | Capacidad de escalar el ruido de puertas |
| Sobrecarga en qubits | 1x (sin qubits extra) | 1x (sin qubits extra) |
| Sobrecarga en muestreo | ~2x | Proporcional a $N_{\text{noise-factors}}$ |
| Sesgo residual | ~0 en errores de lectura | $\mathcal{O}(\lambda^{N_{\text{noise-factors}}})$ |

### 4.3. Ejecución comparativa de niveles de resiliencia en IBM Quantum

La mitigación de errores solo se aplica en hardware cuántico real (no en simuladores sin ruido):

```python
pm = generate_preset_pass_manager(backend=backend, optimization_level=2)
isa_circuit = pm.run(qc)
isa_observables = observables.apply_layout(layout=isa_circuit.layout)
pub = (isa_circuit, isa_observables, [individual_phases])

ev_by_resil = {}
with Batch(backend=backend) as batch:
    for level in (0, 1, 2):
        est = RuntimeEstimator(mode=batch)
        est.options.resilience_level = level
        est.options.default_shots = 10_000
        ev_by_resil[level] = est.run([pub]).result()[0].data.evs[0]
```

---

## Esquema del circuito hasta esta etapa

Al añadir las mediciones y el cálculo del valor esperado obtenemos la evaluación completa de $C(\vec{\theta})$, que se ejecutará en cada paso del bucle de optimización:

<div align="center">
<img src="src/cost-function-circuit.svg" width="75%" alt="Circuito variacional con medición para evaluar la función de costo">
</div>

*Figura 6. Circuito variacional con preparación del estado de referencia, forma variacional y etapa de medición.*

### Referencias

* IBM Quantum Learning: [Variational Algorithm Design - Cost functions](https://quantum.cloud.ibm.com/learning/en/courses/variational-algorithm-design/cost-functions)
* Guía de mitigación y supresión de errores de Qiskit: [Error suppression and mitigation techniques](https://quantum.cloud.ibm.com/docs/guides/error-mitigation-and-suppression-techniques)
