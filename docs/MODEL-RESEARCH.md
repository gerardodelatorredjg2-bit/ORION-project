# Investigación de arquitectura y optimización

Estado: notas iniciales para guiar experimentos de ORION. Revisado el 27 de diciembre de 2026. Las referencias externas son material de estudio y comparación; no son dependencias del runtime ORION.

## 1. Hipótesis principal

La meta no es lograr el archivo de pesos más pequeño a cualquier coste. La meta es maximizar la calidad conversacional general por byte de RAM y por operación de CPU.

ORION deberá equilibrar cuatro presupuestos:

1. memoria persistente del modelo;
2. memoria de estado y contexto;
3. tráfico de memoria y coste matemático por token;
4. capacidad aprendida durante el entrenamiento.

Una mejora en uno de estos puntos puede empeorar otro. Por ejemplo, una codificación de 1,6 bits puede reducir almacenamiento, pero una decodificación escalar lenta puede anular la ganancia durante la generación.

## 2. Pesos de baja precisión

### Referencia: BitNet

El proyecto oficial BitNet de Microsoft documenta un runtime CPU especializado para modelos ternarios y kernels optimizados. Su repositorio informa de optimizaciones de CPU publicadas en enero de 2026 y de modelos de embedding de baja precisión publicados en julio de 2026. El propio repositorio reporta mejoras de velocidad y energía en sus pruebas, pero esos valores dependen del hardware, el kernel, el tamaño del modelo y el workload.

Referencias:
- https://github.com/microsoft/BitNet
- https://arxiv.org/abs/2504.12285
- https://arxiv.org/abs/2402.17764

### Decisión de investigación ORION

- Evaluar ternario {-1, 0, +1} como representación principal de pesos.
- Medir calidad antes y después de cuantizar.
- Permitir escalas por bloque o canal.
- Mantener la opción de conservar algunas matrices sensibles en mayor precisión.
- Implementar kernels fusionados: no decodificar todos los pesos a FP32 como paso obligatorio.
- Comparar el empaquetado TERNARY5 de ORX con representaciones alternativas que puedan ser más rápidas en ARM y x86.

Importante: TERNARY5 es solo una codificación de almacenamiento. No es por sí misma una multiplicación de matrices rápida ni demuestra que una red ternaria conserve la calidad.

## 3. Memoria acotada sin perder todos los detalles

### Referencia: EdgeRock

EdgeRock investiga una combinación de estado recurrente, atención local y una memoria fija de anclas que conserva detalles seleccionados de contexto lejano. El informe propone un banco de memoria de tamaño limitado, en lugar de depender exclusivamente de una ventana deslizante o de un resumen recurrente.

El resultado conceptual es relevante para ORION: un estado pequeño puede ahorrar memoria, pero comprimir toda la conversación en un único vector puede borrar hechos concretos que luego hacen falta.

Límite de la referencia: el informe presenta un modelo de 4B y sus comparativas de rendimiento se ejecutaron con pesos BF16 en una GPU Hopper de 80 GB. No demuestra que esa implementación funcione en 2 GiB de RAM ni que se pueda trasladar directamente a CPU modesta.

Referencia:
- https://rockmatrix.ai/documents/edgerock-report-en.pdf
- https://github.com/rockmatrix-ai/EdgeRock

### Decisión de investigación ORION

Probar, como hipótesis y no como arquitectura ya elegida:

- un núcleo recurrente de estado acotado;
- una ventana local muy pequeña para los tokens recientes;
- un banco fijo y compacto de recuerdos seleccionados;
- un mecanismo entrenado para escribir, puntuar, sustituir y recuperar recuerdos.

La memoria selectiva debe tener un límite estricto, una política determinista de reserva y pruebas de recuperación de detalles antiguos. El coste de sus claves, valores y lectura debe incluirse en el presupuesto de RAM.

## 4. Destilación entre arquitecturas

Una línea útil es transferir capacidades de un modelo docente a una arquitectura de estudiante diferente. Llamba describe estudiantes basados en Mamba-2 destilados de modelos Llama y presenta una vía para reducir el coste de entrenamiento relativo al entrenamiento completo de un modelo del mismo tamaño.

Esto puede ser una opción de investigación, pero no elimina la necesidad de datos, evaluación ni permisos de uso. Si ORION aspira a entrenar desde cero para maximizar su independencia, esa ruta debe medirse aparte.

Referencia:
- https://openreview.net/forum?id=uciWntM6iv
- https://github.com/cartesia-ai/edge

## 5. Experimentos que decidirán la arquitectura

No elegir una arquitectura solo por su nombre. Crear prototipos pequeños y comparar:

| Experimento | Núcleo | Memoria de contexto | Pesos |
|---|---|---|---|
| A | Recurrente | Estado fijo | INT8 |
| B | Recurrente | Estado fijo + anclas | Ternario |
| C | Híbrido | Estado + ventana local corta + anclas | Ternario / mixto |
| D | Atención eficiente | Ventana limitada | INT4 / INT8 |

Las variantes deben usar datos de entrenamiento comparables y el mismo conjunto de evaluación.

Medir:
- calidad conversacional en español;
- conocimiento general y factualidad;
- matemáticas y razonamiento;
- programación como una competencia más;
- seguimiento de instrucciones;
- recuperación de detalles antiguos;
- tokens/s y latencia;
- RSS máximo;
- tamaño de pesos y estado;
- coste de CPU y energía cuando se pueda medir.

## 6. Entrenamiento y autonomía

Hay dos rutas que no deben confundirse:

### Entrenamiento desde cero

Mayor independencia de modelos docentes, pero requiere corpus de alta calidad, derechos de uso claros, infraestructura y muchos experimentos. No se debe prometer una capacidad competitiva sin calcular el presupuesto de entrenamiento.

### Destilación o entrenamiento asistido

Puede transferir capacidades a un estudiante más pequeño con menos cómputo que el entrenamiento completo. El docente se usa durante la fase de creación; el runtime final puede seguir siendo totalmente local y no depender de él.

La decisión se tomará con resultados de calidad, coste, licencias y reproducibilidad, no por preferencia abstracta.

## 7. Conocimiento hasta una fecha concreta

Los pesos por sí solos no garantizan cobertura factual completa de todos los sucesos hasta una fecha. ORION debe separar:

- conocimiento aprendido durante el entrenamiento;
- paquetes offline con fuentes, fechas, licencias y procedencia;
- la fecha de corte declarada de cada edición.

Una edición de conocimiento no puede afirmar que cubre eventos posteriores a su fecha de corte. Las respuestas factuales importantes deberían poder rastrearse al paquete de datos cuando proceda.

## 8. Regla de decisión

Una técnica entra en ORION solo cuando:
1. existe una implementación reproducible;
2. supera pruebas funcionales;
3. se mide en más de una familia de CPU cuando sea posible;
4. mejora la relación calidad/RAM/velocidad frente a la referencia;
5. sus licencias y procedencia están documentadas.

ORION debe aprender de la investigación pública sin convertirse en un envoltorio de otro motor. El producto final tendrá su propio runtime y su propio formato; las referencias aquí sirven para evitar errores conocidos y orientar los experimentos.


## 9. Tokenización multilingüe — investigación para ORION 0.0.1.8

### Byte-level BPE como referencia inicial

ORION introduce un tokenizador byte-level BPE propio con vocabulario base de 256 bytes. Esto garantiza que cualquier secuencia de bytes, incluidos los bytes de UTF-8 de español, acentos, símbolos y emojis, pueda representarse sin un token UNK. La normalización es identidad: no se eliminan tildes, no se normaliza Unicode y no se transforma el texto antes de tokenizar.

La ventaja inmediata es la cobertura completa y el round-trip exacto. No demuestra que el vocabulario sea eficiente: un texto puede requerir muchos tokens de byte si no se entrenó con un corpus que represente ese dominio. Tampoco garantiza que el modelo aprenda bien ortografía, idiomas o código.

### Comparación pendiente con Unigram

SentencePiece implementa BPE y Unigram a partir de texto crudo y documenta byte fallback. Hugging Face Tokenizers separa normalización, pre-tokenización, modelo y post-procesamiento. Son referencias útiles para evaluar alternativas, pero ORION mantiene su propio formato OTK/OTV y no depende de sus bibliotecas durante inferencia.

Fuentes:
- https://github.com/google/sentencepiece
- https://github.com/google/sentencepiece/blob/master/doc/options.md
- https://huggingface.co/docs/tokenizers/main/guides/pipeline

No se ha demostrado que BPE gane a Unigram para español o inglés. La decisión debe compararse con:
- el mismo corpus de entrenamiento, deduplicado y con licencias;
- el mismo tamaño de vocabulario y presupuesto de almacenamiento;
- tokens por byte por idioma, dominio, código, emojis y texto mixto;
- velocidad de encode/decode en CPU x86 y ARM;
- memoria de tablas y scratch;
- efecto en pérdida del modelo y calidad conversacional después del entrenamiento.

### Entrenador incluido

El entrenador actual sirve para corpus pequeños y pruebas deterministas. Calcula frecuencias de pares, escoge la frecuencia máxima y desempata por el par de IDs menor. Conserva límites entre documentos. No hace limpieza de datos, deduplicación, balanceo de idiomas, evaluación de vocabulario ni gestión de licencias. No debe usarse para crear un modelo público de producción hasta completar ese pipeline.

### Seguridad del protocolo

Los tokens de control tienen IDs especiales dedicados. El codificador de texto plano no convierte automáticamente cadenas como <|bos|> o <|assistant|> en esos IDs. Así, el texto del usuario no puede crear cabeceras de conversación simplemente conteniendo su spelling. El protocolo de chat será responsable de insertar IDs especiales a partir de mensajes estructurados y confiables.


## 10. Arquitectura autoregresiva — investigación para ORION 0.0.1.9

El bucle de generación está separado de la arquitectura mediante AutoregressiveModel: reset, prefill y advance. Esto permite que un Transformer con KV cache, un modelo recurrente con estado por capa o un diseño híbrido puedan compartir EOS, samplers, límites y cancelación.

### Candidatos

- Decoder-only Transformer con atención causal local: ecosistema maduro y grafo comprensible. KV cache acotada por ventana, capas y dimensiones, pero los kernels de proyección/atención deben optimizarse para CPU.
- Arquitecturas recurrentes modernas (familia RWKV): pueden conservar estado por secuencia en lugar de una KV cache que crece linealmente con el contexto. La implementación exacta del estado y los kernels es más especializada y debe medirse frente a la calidad alcanzada.
- State-space / Mamba: ofrece otra forma de modelar secuencias largas y puede tener buen throughput en kernels fusionados; no se debe extrapolar rendimiento GPU a CPU móvil sin benchmarks reales.
- Modelos ternarios tipo BitNet: reducen el almacenamiento de pesos, pero requieren escalas, kernels de matvec rápidos y entrenamiento a gran escala. Cuantización pequeña no garantiza por sí sola calidad conversacional.

### Criterios de decisión

La arquitectura no se fijará por un único paper o una cifra de tokens/s publicada por terceros. Se construirá un pequeño modelo de referencia para cada candidato factible, y se comparará:
- misma distribución de datos y presupuesto de entrenamiento;
- calidad en español e inglés, seguimiento de instrucciones, matemáticas, código y conocimiento;
- memoria de pesos, activaciones, cache/estado y RSS del proceso;
- prefill/TTFT, generación tokens/s y latencia sostenida;
- energía y temperatura en ARM real;
- estabilidad del formato del grafo y complejidad de implementar kernels.

### Referencias de investigación

- RWKV-7 / Eagle: https://arxiv.org/abs/2503.14456
- Mamba-2 / State Space Duality: https://arxiv.org/abs/2405.21060
- BitNet b1.58 2B4T: https://arxiv.org/abs/2504.12285

La base actual todavía no tiene un modelo neuronal conectado a AutoregressiveModel. La generación de tests con logits simulados no cuenta como modelo de lenguaje ni como resultado de calidad.



## 11. Maestro y estudiante — decisión para ORION 0.0.1.32

La primera estrategia de entrenamiento queda fijada en [ORION-CORE-TRAINING-PLAN](ORION-CORE-TRAINING-PLAN.md):
- Maestro principal: Qwen3-4B-Instruct-2507, revisión inmutable y licencia Apache-2.0 declarada en el Hub.
- Verificador selectivo: Qwen3-8B para una fracción de los ejemplos difíciles.
- Estudiante: ORION-Core, con objetivo aproximado 0.5B; preentrenamiento propio desde cero y ajuste de instrucciones mediante destilación textual.
- Comparadores: Qwen3-0.6B y Alfa 1 para modelos pequeños; Qwen2.5-0.5B solo como referencia de interoperabilidad y arquitectura en la ruta Qwen2.
- El maestro no entra en la inferencia final. La destilación inicial es textual, no por logits, para permitir un tokenizador y una arquitectura del estudiante independientes.

La decisión no cierra todavía la arquitectura final ni fija el número de tokens, pasos, hardware o coste. Primero se debe validar el corpus y entrenar un piloto. El trabajo de 0.5B desde cero requiere un presupuesto sustancial: Alfa 1 publica un ejemplo de ~520M entrenado con 80B tokens; esa cifra es referencia de escala, no una meta automática para ORION. No se afirmará que ORION cabe en 2 GiB hasta medir un proceso real.
