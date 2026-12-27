# Tema 2: Estados de Referencia en Algoritmos Variacionales

[Anterior: Tema 1 - Algoritmos Variacionales](../AlgoritmosVariacionales/algoritmosVariacionales.md) | [Volver al índice](../README.md) | [Siguiente: Tema 3 - Ansätze y Formas Variacionales](../AnsatzeyFormasVariacionales/ansatzeyFormasVariacionales.md)

## Introducción

Los **estados de referencia** son configuraciones iniciales fijas (no parametrizadas) preparadas al inicio de un algoritmo variacional mediante un operador unitario $U_R$, tal que $|\rho\rangle = U_R |0\rangle^{\otimes n}$. Partir de un estado de referencia informado o cercano a la solución reduce el número de iteraciones necesarias para que el optimizador converja.

<div align="center">
<img src="src/reference-workflow.svg" width="80%" alt="Tipos de estados de referencia en algoritmos variacionales">
</div>

*Figura 1. Categorías de estados de referencia: predeterminado, clásico, cuántico y específico de aplicación.*

---

## 1. Estado de referencia predeterminado

El **estado predeterminado** es la inicialización más directa de un registro de $n$ qubits: todos los qubits en el estado base $|0\rangle^{\otimes n}$.

* **Definición:** $|\rho\rangle = U_R |0\rangle^{\otimes n}$ con $U_R = I$ (operador identidad).
* **Implementación:** no requiere puertas adicionales al comienzo del circuito.

Es la opción habitual cuando no se dispone de conocimiento previo sobre la solución óptima y se prefiere un punto de partida neutral.

---

## 2. Estado de referencia clásico

Un **estado de referencia clásico** prepara un estado específico de la base computacional distinto de $|0\rangle^{\otimes n}$ utilizando únicamente puertas de inversión `X`. Resulta útil cuando se conoce una solución clásica aproximada (por ejemplo, el estado de Hartree-Fock en química cuántica).

### Ejemplo: Estado $|001\rangle$

Siguiendo la convención *little-endian* de Qiskit (el qubit 0 es el bit menos significativo, situado más a la derecha), el estado $|001\rangle$ se prepara aplicando $X_0$ sobre $|000\rangle$:

$$|\rho\rangle = X_0 |000\rangle = |001\rangle$$

```python
from qiskit import QuantumCircuit

# Preparación del estado clásico |001> en 3 qubits
qc = QuantumCircuit(3)
qc.x(0)

qc.draw("mpl")
```

---

## 3. Estado de referencia cuántico

Un **estado de referencia cuántico** incorpora **superposición** y/o **entrelazamiento** desde el primer paso del circuito, permitiendo iniciar la exploración en regiones no clásicas del espacio de Hilbert.

### Ejemplo: Estado $\frac{1}{\sqrt{2}}(|100\rangle + |111\rangle)$

Para prepararlo desde $|000\rangle$ aplicamos:

1. Hadamard sobre el qubit 0 ($H_0$) para generar superposición.
2. Puerta `CX` controlada en el qubit 0 y objetivo en el qubit 1 ($\text{CNOT}_{01}$) para entrelazarlos.
3. Puerta `X` sobre el qubit 2 ($X_2$) para fijar el bit más significativo en 1.

$$|\rho\rangle = X_2 \, \text{CNOT}_{01} \, H_0 |000\rangle = \frac{1}{\sqrt{2}}(|100\rangle + |111\rangle)$$

```python
from qiskit import QuantumCircuit

qc = QuantumCircuit(3)
qc.h(0)
qc.cx(0, 1)
qc.x(2)

qc.draw("mpl")
```

---

## 4. Estados de referencia con circuitos plantilla

También es posible construir un estado de referencia a partir de circuitos parametrizados de la biblioteca de Qiskit (como `TwoLocal` o `n_local`), siempre que sus parámetros se **fijen previamente** con `assign_parameters()`. Una vez enlazados los ángulos, el circuito deja de tener variables libres y actúa como un operador de referencia fijo $U_R$.

```python
from math import pi
from qiskit.circuit.library import TwoLocal

# Definir plantilla 2-local de 2 qubits y fijar sus 4 ángulos
reference_circuit = TwoLocal(2, "rx", "cz", entanglement="linear", reps=1)
theta_list = [pi / 2, pi / 3, pi / 3, pi / 2]

reference_circuit = reference_circuit.assign_parameters(theta_list)
reference_circuit.decompose().draw("mpl")
```

---

## 5. Estados de referencia específicos para aplicaciones

En dominios concretos, el estado de referencia codifica la propia estructura del problema o los datos de entrada.

### Aprendizaje automático cuántico (QML)

En un Clasificador Cuántico Variacional (VQC), cada muestra clásica $\vec{x}$ del conjunto de datos se codifica en el circuito mediante un **mapa de características** (*feature map*). Una vez asignado el vector de entrada $\vec{x}$ al circuito, el *feature map* actúa como el estado de referencia sobre el que operará posteriormente la forma variacional entrenable.

Con `zz_feature_map` de Qiskit 2.x:

```python
from qiskit.circuit.library import zz_feature_map

data = [0.1, 0.2]

# Construir mapa de características ZZ de 2 qubits y asignar el vector de datos
zz_feature_map_reference = zz_feature_map(feature_dimension=2, reps=2)
zz_feature_map_reference = zz_feature_map_reference.assign_parameters(data)
zz_feature_map_reference.decompose().draw("mpl")
```

---

## Esquema del circuito hasta esta etapa

En el flujo completo de un algoritmo variacional, la preparación del estado de referencia constituye el primer bloque unitario $U_R$:

<div align="center">
<img src="src/reference-circuit.svg" width="60%" alt="Circuito del operador de referencia U_R">
</div>

*Figura 2. Primera etapa del circuito variacional: aplicación del operador no parametrizado $U_R$ sobre $|0\rangle$.*

| Tipo de estado de referencia | Operador $U_R$ | Ejemplo | Uso habitual |
| --- | --- | --- | --- |
| Predeterminado | $I$ | $\|000\rangle$ | Sin conocimiento previo del problema |
| Clásico | Puertas $X$ | $\|001\rangle$ | Inicialización desde soluciones clásicas o Hartree-Fock |
| Cuántico | $H$, `CX`, rotaciones fijas | $\frac{1}{\sqrt{2}}(\|100\rangle + \|111\rangle)$ | Estados superpuestos o entrelazados |
| Específico de aplicación | *Feature map* o circuito de dominio | `zz_feature_map(x)` | Codificación de datos en QML o química cuántica |

### Referencias

* IBM Quantum Learning: [Variational Algorithm Design - Reference states](https://quantum.cloud.ibm.com/learning/en/courses/variational-algorithm-design/reference-states)
