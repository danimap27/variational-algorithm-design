# Tema 5: Bucles de Optimización

[Anterior: Tema 4 - Funciones de Costo](../FuncionesDeCosto/funcionesDeCosto.md) | [Volver al índice](../README.md) | [Siguiente: Tema 6 - Instancias y Extensiones](../InstanciasyExtensiones/instanciasyExtensiones.md)

El **bucle de optimización** cierra el ciclo híbrido de un algoritmo variacional: en cada iteración, un optimizador clásico recibe el valor de la función de costo $C(\vec{\theta})$ evaluado en el ordenador cuántico y decide el siguiente vector de parámetros hasta converger en un conjunto óptimo $\vec{\theta}^*$. Este tema analiza los tipos de optimizadores (locales vs globales, con gradiente vs sin gradiente), la inicialización por *bootstrapping* y el fenómeno de las **mesetas estériles** (*barren plateaus*).

<div align="center">
<img src="src/optimization-workflow.svg" width="85%" alt="Factores clave del bucle de optimización variacional">
</div>

*Figura 1. Factores críticos en el bucle de optimización: optimizadores locales/globales, uso de gradientes, bootstrapping y mesetas estériles.*

## Índice

1. [Configuración del problema de ejemplo](#1-configuración-del-problema-de-ejemplo)
2. [Optimizadores locales vs globales y *bootstrapping*](#2-optimizadores-locales-vs-globales-y-bootstrapping)
   1. [Optimizadores locales](#21-optimizadores-locales)
   2. [Optimizadores globales](#22-optimizadores-globales)
   3. [Bootstrapping: estado de referencia vs estado inicial](#23-bootstrapping-estado-de-referencia-vs-estado-inicial)
3. [Optimizadores basados en gradiente vs libres de gradiente](#3-optimizadores-basados-en-gradiente-vs-libres-de-gradiente)
   1. [Métodos basados en gradiente (`BFGS`, `SLSQP`)](#31-métodos-basados-en-gradiente-bfgs-slsqp)
   2. [Métodos libres de gradiente (`COBYLA`, `SPSA`)](#32-métodos-libres-de-gradiente-cobyla-spsa)
4. [Paisajes de costo y *Barren Plateaus* (mesetas estériles)](#4-paisajes-de-costo-y-barren-plateaus-mesetas-estériles)
5. [Resumen comparativo y circuito completo](#5-resumen-comparativo-y-circuito-completo)

---

## 1. Configuración del problema de ejemplo

Utilizamos el observable $\hat{H} = XX - 3YY$ (cuyo autovalor mínimo exacto es $\lambda_0 = -4$), el estado de referencia $|01\rangle$ y una forma variacional `TwoLocal` con 8 parámetros entrenables:

```python
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import TwoLocal
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp
from scipy.optimize import minimize

# Observable cuyo autovalor mínimo es -4
observable = SparsePauliOp.from_list([("XX", 1), ("YY", -3)])

# Estado de referencia |01> + forma variacional TwoLocal (8 parámetros)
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
estimator = StatevectorEstimator()

def cost_func_vqe(params, ansatz, hamiltonian, estimator):
    pub = (ansatz, hamiltonian, params)
    cost = estimator.run([pub]).result()[0].data.evs
    return float(np.asarray(cost).squeeze())
```

---

## 2. Optimizadores locales vs globales y *bootstrapping*

### 2.1. Optimizadores locales

Un **optimizador local** comienza en un punto inicial $\vec{\theta}_0$ y explora únicamente la vecindad inmediata de la región donde se encuentra.

* **Ventaja:** convergen con rapidez en paisajes suaves y requieren pocas evaluaciones cuánticas.
* **Desventaja:** dependen fuertemente de $\vec{\theta}_0$ y pueden quedar atrapados en un **mínimo local** sin llegar a ver valles más profundos en otras zonas del dominio.

Ejemplo con `SLSQP` (*Sequential Least Squares Programming*) de `scipy.optimize`:

```python
x0 = np.ones(8)

result_slsqp = minimize(
    cost_func_vqe,
    x0,
    args=(ansatz, observable, estimator),
    method="SLSQP",
)
print(f"SLSQP -> mínimo: {result_slsqp.fun:.8f} en {result_slsqp.nfev} evaluaciones")
# Salida típica: mínimo = -4.00000000 en ~112 evaluaciones (12 iteraciones)
```

### 2.2. Optimizadores globales

Un **optimizador global** (como algoritmos evolutivos, *differential evolution*, *dual annealing* o búsqueda bayesiana) evalúa simultáneamente un conjunto de vectores de parámetros $\Theta_i = \{\vec{\theta}_{i, j}\}$ repartidos por varias regiones del dominio.

* **Ventaja:** son menos sensibles a la inicialización y escapan con mayor facilidad de mínimos locales.
* **Desventaja:** exigen muchas más evaluaciones de la función de costo y convergen mucho más despacio.

### 2.3. Bootstrapping: estado de referencia vs estado inicial

El **bootstrapping** consiste en fijar el punto inicial $\vec{\theta}_0$ del optimizador a partir de una solución previa (por ejemplo, de un problema más pequeño, una simulación clásica aproximada o una primera pasada con un optimizador global).

Es clave distinguir dos conceptos que a menudo se confunden:

* **Estado de referencia $|\rho\rangle = U_R |0\rangle$:** fijo, sin parámetros variacionales, define dónde empieza el circuito antes de $U_V(\vec{\theta})$.
* **Estado inicial $|\psi(\vec{\theta}_0)\rangle = U_V(\vec{\theta}_0)|\rho\rangle$:** depende del punto inicial $\vec{\theta}_0$ elegido en el bucle de optimización. Solo coincide con $|\rho\rangle$ si $U_V(\vec{\theta}_0) = I$.

Una estrategia híbrida muy efectiva consiste en realizar una exploración gruesa con un optimizador global para localizar la cuenca adecuada y después hacer *bootstrapping* con un optimizador local para refinar el mínimo con precisión.

---

## 3. Optimizadores basados en gradiente vs libres de gradiente

### 3.1. Métodos basados en gradiente (`BFGS`, `SLSQP`)

Cuando disponemos del gradiente $\vec{\nabla} C(\vec{\theta})$ (calculado mediante diferencias finitas o mediante la regla del desplazamiento de parámetros cuántica), el descenso por gradiente actualiza los parámetros en la dirección de máxima pendiente decreciente:

$$\vec{\theta}_{n+1} = \vec{\theta}_n - \eta \, \vec{\nabla} C(\vec{\theta}_n)$$

donde el hiperparámetro $\eta > 0$ es la **tasa de aprendizaje** (*learning rate*). Métodos cuasi-Newton como **BFGS** estiman además la inversa de la matriz Hessiana para acelerar la convergencia cuadráticamente cerca del mínimo.

<div align="center">
<img src="src/optimization-gradient-descent.svg" width="65%" alt="Descenso por gradiente sobre una curva de costo">
</div>

*Figura 2. Evolución iterativa de un algoritmo basado en gradiente hacia un mínimo de la función de costo.*

```python
x0 = np.ones(8)

result_bfgs = minimize(
    cost_func_vqe,
    x0,
    args=(ansatz, observable, estimator),
    method="BFGS",
)
print(f"BFGS -> mínimo: {result_bfgs.fun:.10f} en {result_bfgs.nit} iteraciones")
# Salida típica: mínimo = -4.0000000000 en 14 iteraciones
```

En simulación exacta sin ruido `BFGS` alcanza precisión de máquina en muy pocas iteraciones. En hardware cuántico real, el ruido de muestreo distorsiona las diferencias finitas del gradiente y cada paso exige $\mathcal{O}(k)$ evaluaciones del circuito (donde $k$ es el número de parámetros).

### 3.2. Métodos libres de gradiente (`COBYLA`, `SPSA`)

Los optimizadores libres de gradiente solo utilizan valores escalares de $C(\vec{\theta})$ sin estimar derivadas parciales exactas por cada parámetro:

* **`COBYLA`** (*Constrained Optimization BY Linear Approximation*): aproxima localmente la función objetivo mediante modelos lineales sobre un símplice. Requiere solo 1 evaluación por iteración, aunque en dimensiones altas el coste crece.
* **`SPSA`** (*Simultaneous Perturbation Stochastic Approximation*): perturba todos los parámetros a la vez en dos direcciones opuestas, necesitando únicamente **2 evaluaciones por iteración** independientemente del número de parámetros $k$, lo que lo hace especialmente adecuado para hardware cuántico ruidoso.

```python
x0 = np.ones(8)

result_cobyla = minimize(
    cost_func_vqe,
    x0,
    args=(ansatz, observable, estimator),
    method="COBYLA",
)
print(f"COBYLA -> mínimo: {result_cobyla.fun:.8f} en {result_cobyla.nfev} evaluaciones")
# Salida típica: mínimo = -3.99999997 en ~137 evaluaciones
```

---

## 4. Paisajes de costo y *Barren Plateaus* (mesetas estériles)

En problemas reales, la superficie $C(\vec{\theta})$ presenta numerosos picos, valles y puntos de silla. Dependiendo del punto de partida, varios recorridos distintos pueden quedar atrapados en mínimos locales subóptimos:

<div align="center">
<img src="src/optimization-loss-landscape.svg" width="75%" alt="Paisaje de costo no convexo con múltiples mínimos locales">
</div>

*Figura 3. Paisaje de costo complejo donde dos de las tres trayectorias convergen a mínimos locales en lugar del mínimo global.*

Un obstáculo aún más severo en circuitos cuánticos parametrizados grandes son las **mesetas estériles** (*barren plateaus*, McClean et al., 2018): para amplias familias de ansätze profundos o con observables globales, la varianza del gradiente a lo largo de cualquier dirección decae **exponencialmente** con el número de qubits $n$:

$$\operatorname{Var}_{\vec{\theta}}\!\left[\frac{\partial C(\vec{\theta})}{\partial \theta_k}\right] \in \mathcal{O}\!\left(\frac{1}{b^n}\right), \qquad b > 1$$

Cuando el paisaje se vuelve exponencialmente plano, distinguir una dirección de descenso del ruido estadístico exige un número exponencial de *shots*, anulando cualquier posible ventaja cuántica.

<div align="center">
<img src="src/optimization-barren-plateaus.svg" width="75%" alt="Comparación entre pendiente útil y meseta estéril">
</div>

*Figura 4. Contraste entre una pendiente informativa que guía la búsqueda y una meseta estéril donde el gradiente desaparece.*

### Recomendaciones para mitigar las mesetas estériles

* **Bootstrapping e inicialización estructurada:** iniciar cerca de la identidad (bloques que se cancelan al inicio) o desde parámetros transferidos de instancias pequeñas evita caer en la región plana típica de inicializaciones aleatorias uniformes.
* **Ansätze locales, poco profundos o específicos de problema:** reducir la profundidad del circuito y emplear funciones de costo con observables locales (en lugar de proyecciones globales sobre todos los qubits) previene el colapso exponencial de los gradientes (por ejemplo, QCNN o *ansätze* con simetrías del problema).
* **Supresión y mitigación de errores:** el propio ruido del hardware induce *barren plateaus* adicionales (*noise-induced barren plateaus*), por lo que configurar `optimization_level` y `resilience_level` en las primitivas ayuda a preservar señal utilizable.
* **Optimizadores robustos frente al ruido:** métodos como `COBYLA` o `SPSA` toleran mucho mejor las fluctuaciones estocásticas de los *shots* que `BFGS` o `SLSQP`. *(Nota teórica: en circuitos con auténticos barren plateaus exponenciales, los métodos sin gradiente también sufren la desaparición exponencial de diferencias de coste, por lo que la defensa estructural sigue siendo el diseño del ansatz, observables locales e inicialización.)*

---

## 5. Resumen comparativo y circuito completo

| Optimizador | Tipo | Uso de gradiente | Comportamiento en simulador exacto | Comportamiento con ruido (QPU) |
| --- | --- | :---: | --- | --- |
| `BFGS` | Local | Sí (cuasi-Newton) | Muy rápido y preciso | Muy sensible al ruido |
| `SLSQP` | Local | Sí (con restricciones) | Rápido y preciso | Sensible al ruido |
| `COBYLA` | Local | No | Robusto, más evaluaciones | Buena tolerancia a ruido moderado |
| `SPSA` | Local estocástico | Estimación simultánea | Convergencia ruidosa | Excelente en hardware real (2 evals/paso) |
| `Differential Evolution` | Global | No | Evita mínimos locales, lento | Costoso en número de ejecuciones |

Con el bucle de optimización clásico realimentando $\vec{\theta}$ sobre el circuito parametrizado, el esquema general de un algoritmo variacional queda completo:

<div align="center">
<img src="src/optimization-circuit.svg" width="80%" alt="Esquema completo del flujo variacional con realimentación clásica">
</div>

*Figura 5. Flujo completo de un algoritmo variacional con bucle de optimización clásico actualizando los parámetros de $U_V(\vec{\theta})$.*

### Referencias

* IBM Quantum Learning: [Variational Algorithm Design - Optimization loops](https://quantum.cloud.ibm.com/learning/en/courses/variational-algorithm-design/optimization-loops)
* McClean, J. R., Boixo, S., Smelyanskiy, V. N., Babbush, R., & Neven, H. (2018). *Barren plateaus in quantum neural network training landscapes*. Nature Communications, 9, 4812.
* Arrasmith, A., Cerezo, M., Czarnik, P., Cincio, L., & Coles, P. J. (2021). *Effect of barren plateaus on gradient-free optimization*. Quantum, 5, 558.
