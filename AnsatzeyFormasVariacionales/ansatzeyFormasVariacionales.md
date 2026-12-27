# Tema 3: Ansätze y Formas Variacionales

[Anterior: Tema 2 - Estados de Referencia](../EstadosReferencia/estadosReferencia.md) | [Volver al índice](../README.md) | [Siguiente: Tema 4 - Funciones de Costo](../FuncionesDeCosto/funcionesDeCosto.md)

## Introducción

El principio central de los algoritmos variacionales consiste en explorar una familia continua y diferenciable de estados cuánticos parametrizados $|\psi(\vec{\theta})\rangle$. La **forma variacional** $U_V(\vec{\theta})$ define esa familia de transformaciones parametrizadas, y al aplicarla sobre el estado de referencia $|\rho\rangle = U_R |0\rangle$ se obtiene el **ansatz** completo del algoritmo.

<div align="center">
<img src="src/ansatz-workflow.svg" width="85%" alt="Flujo de diseño de ansätze heurísticos y específicos de problema">
</div>

*Figura 1. Diseño del ansatz: circuitos heurísticos frente a circuitos específicos de problema.*

---

## 1. Circuitos cuánticos parametrizados

Un circuito parametrizado utiliza objetos `Parameter` como símbolos sin valor numérico fijo. Esto permite construir la estructura del circuito una sola vez y enlazar diferentes ángulos $\vec{\theta}$ en cada iteración del optimizador mediante `assign_parameters`:

```python
from math import pi
from qiskit.circuit import Parameter, QuantumCircuit

theta = Parameter("θ")

qc = QuantumCircuit(3)
qc.rx(theta, 0)
qc.cx(0, 1)
qc.x(2)
qc.draw("mpl")

# Enlazar distintos valores concretos al parámetro θ
angle_list = [pi / 3, pi / 2]
circuits = [qc.assign_parameters({theta: angle}) for angle in angle_list]

for circuit in circuits:
    circuit.draw("mpl")
```

---

## 2. Forma variacional, ansatz y maldición de la dimensionalidad

La preparación del estado variacional combina el operador fijo $U_R$ y la forma variacional parametrizada $U_V(\vec{\theta})$:

$$|0\rangle \xrightarrow{U_R} |\rho\rangle \xrightarrow{U_V(\vec{\theta})} U_A(\vec{\theta})|0\rangle = U_V(\vec{\theta})U_R|0\rangle = |\psi(\vec{\theta})\rangle$$

donde el ansatz queda definido como $U_A(\vec{\theta}) := U_V(\vec{\theta}) U_R$.

Al diseñar $U_V(\vec{\theta})$ surge el problema de la **dimensionalidad**: un registro de $n$ qubits abarca un espacio de configuraciones unitarias con $D = 2^{2n}$ grados de libertad reales. Explorar todo ese espacio exige un número exponencial de parámetros y puertas (**maldición de la dimensionalidad**). Por esta razón, en la práctica se diseñan ansätze restringidos que concentran la búsqueda en un subespacio manejable.

---

## 3. Ansätze heurísticos y compromisos

Cuando no se dispone de simetrías o estructura del problema para acotar el espacio de búsqueda, se recurre a circuitos heurísticos con un número polinómico de parámetros ($\ll 2^{2n}$), asumiendo tres compromisos simultáneos:

1. **Velocidad:** menos parámetros reducen las evaluaciones necesarias en cada iteración.
2. **Precisión (expresividad):** restringir demasiado el espacio puede dejar fuera el estado solución exacto.
3. **Ruido en hardware:** circuitos más profundos acumulan más errores de puertas y decoherencia, por lo que conviene alinear la conectividad del ansatz con la topología del procesador.

### 3.1. Circuitos `NLocal`

Los circuitos **N-local** alternan capas de rotación y capas de entrelazamiento compuestas por puertas que actúan sobre un máximo de $N$ qubits ($N < n$):

* **Implementación eficiente:** emplean puertas locales sencillas que se compilan con menor sobrecarga en hardware real.
* **Captura de correlaciones:** incluso con pocas repeticiones (`reps`) generan entrelazamiento útil entre qubits.
* **Estructura:** cada repetición combina un bloque de rotaciones (como `RX`, `RY`, `RZ` o `CRZ`) y un bloque de entrelazamiento (como `CX`, `CZ` o `CCX`), pudiendo añadir una capa final de rotación. Al menos uno de los bloques debe contener parámetros ajustables.

```python
from qiskit.circuit import Parameter
from qiskit.circuit.library import CCXGate, CRZGate, NLocal, RXGate

theta = Parameter("θ")
ansatz = NLocal(
    num_qubits=5,
    rotation_blocks=[RXGate(theta), CRZGate(theta)],
    entanglement_blocks=CCXGate(),
    entanglement=[[0, 1, 2], [0, 2, 3], [4, 2, 1], [3, 1, 0]],
    reps=2,
    insert_barriers=True,
)
ansatz.decompose().draw("mpl")
```

Como la puerta mayor del ejemplo es la puerta Toffoli (`CCX`, de 3 qubits), el circuito resultante es **3-local**.

### 3.2. Circuitos `TwoLocal`

El caso más extendido son los circuitos **2-local**, formados por rotaciones de 1 qubit y puertas de entrelazamiento de 2 qubits (`cx`, `cz`). Permiten pasar las puertas directamente como cadenas de texto y elegir estrategias de entrelazamiento predefinidas (`"linear"`, `"circular"`, `"full"`, `"pairwise"`):

```python
from qiskit.circuit.library import TwoLocal

ansatz = TwoLocal(
    num_qubits=5,
    rotation_blocks=["rx", "rz"],
    entanglement_blocks="cx",
    entanglement="linear",
    reps=2,
    insert_barriers=True,
)
ansatz.decompose().draw("mpl")
```

### 3.3. `efficient_su2`

`efficient_su2` es un ansatz eficiente en hardware que combina capas de rotaciones de 1 qubit capaces de cubrir $SU(2)$ con capas de entrelazamiento `CX`. Se emplea con frecuencia tanto en VQE (estados de prueba en química o física) como en circuitos clasificadores de QML:

```python
from qiskit.circuit.library import efficient_su2

ansatz = efficient_su2(4, su2_gates=["rx", "y"], entanglement="linear", reps=1)
ansatz.decompose().draw("mpl")
```

---

## 4. Ansätze específicos de problema

Incorporar conocimiento del dominio permite diseñar ansätze que permanecen dentro del subespacio relevante del problema, acelerando la optimización sin sacrificar precisión.

### 4.1. Optimización combinatoria: Max-Cut y `QAOAAnsatz`

En el problema **Max-Cut** buscamos particionar los nodos de un grafo no dirigido $G = (V, E)$ en dos grupos maximizando el número de aristas que cruzan entre ambos grupos.

```python
import rustworkx as rx
from rustworkx.visualization import mpl_draw

n = 4
G = rx.PyGraph()
G.add_nodes_from(range(n))
# Cada tupla representa (nodo_origen, nodo_destino, peso)
edges = [(0, 1, 1.0), (0, 2, 1.0), (0, 3, 1.0), (1, 2, 1.0), (2, 3, 1.0)]
G.add_edges_from(edges)

mpl_draw(
    G,
    pos=rx.shell_layout(G),
    with_labels=True,
    edge_labels=str,
    node_color="#1192E8",
)
```

Para resolverlo con QAOA codificamos cada arista $(i, j)$ mediante un término $Z_i Z_j$ (recordando que en Qiskit el qubit 0 ocupa la posición más a la derecha):

$$\hat{H} = ZZII + IZZI + ZIIZ + IZIZ + IIZZ$$

El circuito `QAOAAnsatz` alterna automáticamente evoluciones bajo el operador de costo $\exp(-i\gamma_k \hat{H})$ y el operador mezclador $\exp(-i\beta_k \sum_j X_j)$ durante `reps` capas:

```python
from qiskit.circuit.library import QAOAAnsatz
from qiskit.quantum_info import SparsePauliOp

# Hamiltoniano de coste de Max-Cut para el grafo de 4 nodos
hamiltonian = SparsePauliOp.from_list(
    [("ZZII", 1), ("IZZI", 1), ("ZIIZ", 1), ("IZIZ", 1), ("IIZZ", 1)]
)

# Ansatz QAOA de 2 capas (4 parámetros: 2 gamma y 2 beta)
ansatz = QAOAAnsatz(hamiltonian, reps=2)

# Descomposición en puertas básicas (reps=3) o vista de bloques QAOA (reps=2)
ansatz.decompose(reps=3).draw("mpl")
ansatz.decompose(reps=2).draw("mpl")
```

### 4.2. Aprendizaje automático cuántico (QML)

En clasificación cuántica se compone un **mapa de características** (que recibe el vector de datos $\vec{x}$, actuando como estado de referencia) con una **forma variacional** (que introduce los pesos entrenables $\vec{\theta}$):

```python
from qiskit.circuit.library import TwoLocal, zz_feature_map

data = [0.1, 0.2]

# Mapa de características con los datos asignados
zz_feature_map_reference = zz_feature_map(feature_dimension=2, reps=2)
zz_feature_map_reference = zz_feature_map_reference.assign_parameters(data)

# Forma variacional parametrizada
variation_form = TwoLocal(2, ["ry", "rz"], "cz", reps=2)

# Ansatz completo de un VQC
vqc_ansatz = zz_feature_map_reference.compose(variation_form)
vqc_ansatz.decompose().draw("mpl")
```

---

## Esquema del circuito hasta esta etapa

Con el operador de referencia $U_R$ y la forma variacional $U_V(\vec{\theta})$ enlazados, el circuito queda listo para añadir la etapa de medición y función de costo:

<div align="center">
<img src="src/ansatz-circuit.svg" width="65%" alt="Circuito del ansatz combinando estado de referencia y forma variacional">
</div>

*Figura 2. Circuito variacional compuesto por el estado de referencia $U_R$ seguido de la forma variacional $U_V(\vec{\theta})$.*

### Referencias

* IBM Quantum Learning: [Variational Algorithm Design - Ansätze and variational forms](https://quantum.cloud.ibm.com/learning/en/courses/variational-algorithm-design/ansaetze-and-variational-forms)
* Documentación de Qiskit: [Circuit Library (`NLocal`, `TwoLocal`, `efficient_su2`, `QAOAAnsatz`)](https://quantum.cloud.ibm.com/docs/api/qiskit/circuit_library)
