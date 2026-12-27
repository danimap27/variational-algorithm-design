# Tema 1: Algoritmos Variacionales

[Volver al índice](../README.md) | [Siguiente: Tema 2 - Estados de Referencia](../EstadosReferencia/estadosReferencia.md)

Los **algoritmos variacionales** forman una familia de algoritmos híbridos cuántico-clásicos basados en el teorema variacional de la mecánica cuántica. Están diseñados de manera modular para aprovechar el hardware cuántico actual (aún no tolerante a fallos) y adaptarse a los avances progresivos en software, técnicas de mitigación de errores y procesadores cuánticos.

Sus tres pilares fundamentales son:

1. **Función de costo:** codifica el problema específico mediante un conjunto de parámetros $\vec{\theta}$ y asigna un valor numérico a cada solución candidata.
2. **Ansatz:** define el subespacio de estados cuánticos parametrizados que el algoritmo puede explorar.
3. **Optimizador clásico:** explora iterativamente ese espacio de búsqueda a partir de las evaluaciones de la función de costo hasta converger en una solución óptima.

Su carácter híbrido se debe a que la función de costo se evalúa en recursos cuánticos (circuitos y mediciones), mientras que la actualización de los parámetros se ejecuta en recursos clásicos.

<div align="center">
<img src="src/variational-workflow.svg" width="85%" alt="Flujo híbrido de un algoritmo variacional">
</div>

*Figura 1. Flujo simplificado de un algoritmo variacional híbrido cuántico-clásico.*

---

## Pasos de un Algoritmo Variacional

### 1. Inicializar el problema (Estado de referencia)

El algoritmo parte del estado base por defecto del ordenador cuántico, $|0\rangle^{\otimes n}$, y lo transforma en un estado inicial fijo (no parametrizado) denominado **estado de referencia** $|\rho\rangle$.

Esta preparación se representa mediante un **operador unitario de referencia** $U_R$:

$$U_R |0\rangle = |\rho\rangle$$

### 2. Preparar el Ansatz

Para evolucionar iterativamente desde el estado de referencia $|\rho\rangle$ hasta el estado objetivo $|\psi(\vec{\theta})\rangle$, se define una **forma variacional** $U_V(\vec{\theta})$ que genera una familia continua y diferenciable de estados parametrizados.

La composición del operador de referencia y la forma variacional recibe el nombre de **ansatz**:

$$U_A(\vec{\theta}) := U_V(\vec{\theta}) U_R$$

El ansatz se implementa como un circuito cuántico parametrizado que transforma $|0\rangle$ en el estado de prueba $|\psi(\vec{\theta})\rangle$:

$$|0\rangle \xrightarrow{U_R} U_R |0\rangle = |\rho\rangle \xrightarrow{U_V(\vec{\theta})} U_A(\vec{\theta}) |0\rangle = U_V(\vec{\theta}) U_R |0\rangle = U_V(\vec{\theta}) |\rho\rangle = |\psi(\vec{\theta})\rangle$$

### 3. Evaluar la función de costo

El problema se traduce en una **función de costo** $C(\vec{\theta})$, habitualmente expresada como el valor esperado de una combinación lineal de operadores de Pauli evaluada en un sistema cuántico. Puede describir propiedades físicas (energía o espín de un sistema) o problemas abstractos (optimización combinatoria, aprendizaje automático o finanzas).

Al ejecutarse en hardware real con ruido, esta etapa integra herramientas de **supresión y mitigación de errores** a través de las primitivas de Qiskit (`Estimator` y `Sampler`).

### 4. Optimizar los parámetros

El valor $C(\vec{\theta})$ se envía al procesador clásico, donde un optimizador analiza el historial de evaluaciones y propone el siguiente vector de parámetros. Si se dispone de una solución previa aproximada, puede fijarse como **punto inicial** $\vec{\theta}_0$ (*bootstrapping*), preparando un estado inicial $|\psi(\vec{\theta}_0)\rangle$ que acelera la convergencia.

### 5. Ajustar los parámetros del ansatz y repetir

El bucle cuántico-clásico se repite hasta satisfacer el criterio de parada del optimizador clásico, devolviendo un conjunto óptimo de parámetros $\vec{\theta}^*$. El estado solución propuesto para el problema queda definido por:

$$|\psi(\vec{\theta}^*)\rangle = U_A(\vec{\theta}^*) |0\rangle$$

---

## Teorema Variacional

Gran parte de los algoritmos variacionales busca el estado cuántico asociado al autovalor mínimo (o máximo) de un observable dado. El fundamento teórico que garantiza este procedimiento es el **teorema variacional de la mecánica cuántica**.

### Intuición matemática para energía y estado fundamental

En mecánica cuántica, la energía de un sistema viene representada por el **Hamiltoniano** $\hat{\mathcal{H}}$, un operador hermítico cuya descomposición espectral es:

$$\hat{\mathcal{H}} = \sum_{k=0}^{N-1} \lambda_k |\phi_k\rangle \langle \phi_k|$$

donde:

* $N$ es la dimensión del espacio de Hilbert del sistema.
* $\lambda_k$ es el $k$-ésimo autovalor (nivel de energía), ordenados de menor a mayor ($\lambda_0 \le \lambda_1 \le \dots \le \lambda_{N-1}$).
* $|\phi_k\rangle$ es el autoestado ortonormal asociado: $\hat{\mathcal{H}}|\phi_k\rangle = \lambda_k |\phi_k\rangle$.

El valor esperado de la energía para cualquier estado normalizado $|\psi\rangle$ es:

$$\langle \psi | \hat{\mathcal{H}} | \psi \rangle = \langle \psi | \left(\sum_{k=0}^{N-1} \lambda_k |\phi_k\rangle \langle \phi_k|\right) | \psi \rangle = \sum_{k=0}^{N-1} \lambda_k \langle \psi | \phi_k \rangle \langle \phi_k | \psi \rangle = \sum_{k=0}^{N-1} \lambda_k |\langle \psi | \phi_k \rangle|^2$$

Como $\lambda_0 \le \lambda_k$ para todo $k$ y la base $\{|\phi_k\rangle\}$ es ortonormal, las probabilidades $p_k = |\langle \psi | \phi_k \rangle|^2$ satisfacen $\sum_{k=0}^{N-1} p_k = 1$, de donde se deduce:

$$\langle \psi | \hat{\mathcal{H}} | \psi \rangle = \sum_{k=0}^{N-1} \lambda_k |\langle \psi | \phi_k \rangle|^2 \ge \lambda_0 \sum_{k=0}^{N-1} |\langle \psi | \phi_k \rangle|^2 = \lambda_0$$

Por consiguiente, el valor esperado de la energía de cualquier estado normalizado $|\psi\rangle$ constituye una **cota superior** de la energía del estado fundamental $\lambda_0$.

### Enunciado variacional y generalización

Al restringir $|\psi\rangle$ a una familia de estados parametrizados $|\psi(\vec{\theta})\rangle$ y definir $C(\vec{\theta}) := \langle \psi(\vec{\theta}) | \hat{\mathcal{H}} | \psi(\vec{\theta}) \rangle$, el mínimo sobre el espacio de parámetros siempre cumple:

$$\min_{\vec{\theta}} C(\vec{\theta}) = \min_{\vec{\theta}} \langle \psi(\vec{\theta}) | \hat{\mathcal{H}} | \psi(\vec{\theta}) \rangle \ge \lambda_0$$

La igualdad se alcanza únicamente si el ansatz contiene al estado fundamental $|\phi_0\rangle$ (es decir, existe $\vec{\theta}^*$ tal que $|\psi(\vec{\theta}^*)\rangle = |\phi_0\rangle$) y el optimizador logra encontrarlo.

**Hipótesis y extensión a otros observables:**

* El teorema exige la existencia de una **cota inferior finita** ($\lambda_0 > -\infty$), condición física que cumplen los Hamiltonianos acotados inferiormente. En general, un Hamiltoniano físico no posee cota superior finita en espacios infinito-dimensionales.
* Desde el punto de vista matemático, el resultado se extiende a cualquier observable hermítico acotado inferiormente. En espacios finito-dimensionales (como sistemas de $n$ qubits), donde también existe cota superior finita, el mismo razonamiento permite **maximizar** autovalores invirtiendo el signo del observable ($\min (-\hat{O})$).

### Referencias

* IBM Quantum Learning: [Variational Algorithm Design - Variational algorithms](https://quantum.cloud.ibm.com/learning/en/courses/variational-algorithm-design/variational-algorithms)
