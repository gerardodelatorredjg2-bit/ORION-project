# Arquitectura ORION

Estado de este documento: propuesta de investigación para ORION 0.0.1.13.

## 1. Objetivo de diseño

ORION debe ser un asistente conversacional generalista, no un sistema centrado exclusivamente en programación. La capacidad de programar será una competencia más dentro de un modelo equilibrado en idioma, conocimiento general, razonamiento y diálogo.

La prioridad de ingeniería es que una edición pequeña funcione con memoria limitada sin convertir el runtime en un conjunto de dependencias pesadas.

## 2. Separación de responsabilidades

### ORION Architecture

Define la red neuronal: bloques, estado, capas, entrenamiento y comportamiento. La arquitectura final todavía no está elegida.

Se investigarán como hipótesis, entre otras:

- modelos recurrentes o con estado acotado;
- atención local o híbrida cuando aporte calidad medible;
- pesos ternarios y cuantización por bloques;
- destilación desde modelos docentes;
- vocabulario y tokenización multilingües.

RWKV, BitNet y otras publicaciones sirven como referencias de investigación, no como componentes que debamos copiar ni como prueba de que una combinación nueva funcionará.

### ORX

El crate orx-format es responsable del contenedor binario, parser, directorio, checksums y codecs de almacenamiento. No contiene el motor matemático de inferencia. Debe permitir:

- leer y validar el encabezado sin cargar el archivo entero;
- leer bloques por separado;
- comprobar rangos, alineación, tamaños y checksums;
- omitir extensiones desconocidas cuando sea seguro;
- representar distintos tipos de cuantización sin cambiar el contenedor.

La especificación del contenedor está en specifications/ORX-0.0.1.md. El manifiesto binario ORMF v1 está documentado en specifications/ORION-MANIFEST-1.md. El tokenizador OTK/OTV está especificado en specifications/ORION-TOKENIZER-1.md. El contrato de generación está en docs/GENERATION.md.

### ORION Runtime

El crate orion-runtime es propietario de las operaciones matemáticas, la validación de metadatos del modelo y la ejecución del modelo. Debe ser CPU-first, evitar asignaciones en el bucle de tokens y ofrecer kernels optimizados por arquitectura cuando estén disponibles.

La versión 0.0.1.12 incluye un kernel escalar TERNARY5 matriz-vector y una proyección densa F32 de referencia y operaciones generales RMSNorm, SiLU×Up, softmax, residual add, embedding lookup y argmax en orion-runtime. Todas tienen rutas de referencia portables; las operaciones vectoriales usan buffers del llamador y evitan tensores temporales. La ruta genérica debe funcionar sin SIMD específico. Los caminos NEON, AVX2 u otros serán optimizaciones opcionales y deberán producir resultados equivalentes dentro de una tolerancia definida.

### ORION Knowledge Packs

Permiten distribuir conocimiento verificable y actualizado sin conexión. El conocimiento neuronal y los paquetes externos son cosas diferentes:

- el entrenamiento enseña patrones, lenguaje y relaciones;
- los paquetes incorporan material consultable, fechado y atribuible.

No se debe prometer que un modelo conoce todos los acontecimientos de una fecha. Para responder sobre eventos recientes hacen falta datos de entrenamiento o paquetes de conocimiento que los contengan.

## 3. Flujo de inferencia previsto

1. Abrir el contenedor ORX.
2. Validar el encabezado y el directorio.
3. Leer el manifiesto y comprobar que la arquitectura es compatible.
4. Cargar o mapear únicamente los bloques necesarios.
5. Reservar memoria para estado, contexto, tokenizer y buffers.
6. Ejecutar el bucle de generación con asignaciones controladas.
7. Liberar recursos al terminar la sesión.

La implementación avanza por capas verificables. ORX aporta parser, lector por bloques, checksums y TERNARY5; ORMF valida el manifiesto y el tokenizador OTK/OTV implementa byte-BPE con entrenamiento offline experimental. El runtime incluye operaciones RMSNorm, SiLU×Up, residual y embedding, proyección densa F32, RoPE, GQA incremental, KV cache fija y un forward por token de una capa decoder que conecta proyecciones Q/K/V/O y MLP SwiGLU. También incluye la interfaz autoregresiva común y los samplers Greedy/TopK/TopP. `orion-inspect` valida MANIFEST, TOKENIZER y TOKEN_VOCAB en un ORX. El forward por capa se prueba con pesos sintéticos y no equivale a un modelo completo: faltan embedding de entrada, normalización final, cabeza de vocabulario, recorrido integrado de toda la pila, loader de pesos ORX y checkpoint entrenado.

## 4. Restricciones de memoria

El escenario de investigación es un dispositivo con 2 GiB de RAM física. Esto no significa que el proceso pueda utilizar los 2 GiB completos: el sistema operativo, otras aplicaciones, el runtime, el estado del modelo y los buffers también consumen memoria.

Cada benchmark deberá distinguir:

- RAM física instalada;
- memoria disponible antes del arranque;
- RSS máximo del proceso;
- memoria de pesos;
- memoria de estado/contexto;
- buffers temporales;
- tamaño del archivo del modelo.

El tamaño comprimido del archivo nunca se presentará como si fuera el consumo total de RAM.

## 5. Independencia

El runtime de inferencia no debe depender de servicios remotos ni de una API comercial. Las herramientas de desarrollo y entrenamiento pueden tener requisitos distintos, pero los artefactos finales deberán poder ejecutarse sin conexión.

Independencia no significa ausencia de sistema operativo, compilador o firmware: significa que el proceso de inferencia y el modelo no necesitan un proveedor externo para responder.

## 6. Criterio para aceptar una arquitectura

Ninguna arquitectura será seleccionada solo porque tenga pesos pequeños o una publicación atractiva. Debe medirse frente a referencias con:

- calidad conversacional en español;
- conocimiento general;
- matemáticas y razonamiento;
- tareas de programación;
- tokens por segundo;
- latencia del primer token;
- RSS máximo;
- tamaño real del modelo;
- calidad a varios tamaños de contexto.

Una arquitectura solo avanza si ofrece una relación calidad/recursos competitiva y reproducible.


## Estado de implementación — ORION 0.0.1.13

El runtime dispone de `decoder_layer_forward`, un forward incremental por token que conecta RMSNorm pre-atención, proyecciones Q/K/V, RoPE, escritura y lectura de KV, GQA causal, proyección O, residual, RMSNorm pre-MLP y SwiGLU Gate/Up/Down. Los pesos F32 y el scratch son buffers del llamador; no se realizan asignaciones en la capa.

La KV cache confirma el token mediante `commit_token` únicamente después de que la última capa ha completado también MLP y residual. Si una capa falla después de escribir K/V, el llamador puede descartar el token parcial y volver a escribir la misma posición. El hidden visible para la siguiente capa solo cambia tras completar correctamente el forward actual.

Esto es una capa decoder comprobable, no un modelo completo. Faltan embedding inicial, RMSNorm final, cabeza LM, un wrapper que recorra toda la pila dentro de `AutoregressiveModel`, loader ORX de tensores, checkpoint entrenado y evaluación de calidad. No se han medido aún RSS de proceso completo, TTFT o tokens/s en un dispositivo de 2 GiB.
