# Bucle de generación ORION

Estado: ORION 0.0.1.9.

## Objetivo

El bucle autoregresivo coordina un modelo que produce logits del token siguiente. No implementa por sí mismo ninguna arquitectura neuronal. Separa la lógica común de generación para que distintas arquitecturas puedan compararse sin duplicar muestreo, EOS, límites y cancelación.

## Contrato del modelo

Una implementación de AutoregressiveModel proporciona:
- vocab_size(): tamaño del vocabulario de salida;
- reset(): limpia el estado de la sesión y conserva capacidad preasignada;
- prefill(prompt, logits): procesa el prompt y devuelve logits para el primer token nuevo;
- advance(token_id, logits): consume el último token generado y devuelve logits del paso siguiente.

El modelo conserva su estado persistente, cache de contexto o KV cache. La implementación debe aplicar su propio máximo de contexto y rechazar entradas que no quepan. Este contrato no obliga a conservar el prompt completo si la arquitectura usa estado recurrente.

## generate_into

generate_into recibe:
- tokens del prompt como IDs;
- una salida con capacidad de al menos max_new_tokens;
- un buffer de logits con al menos vocab_size elementos;
- SamplerScratch preasignado para TopK o TopP;
- un AtomicBool de cancelación;
- GenerationConfig.

No reserva memoria por token en el muestreador. El modelo tampoco debe crecer por encima de sus reservas si se quiere una inferencia con memoria controlada.

El ID EOS se incluye en el buffer de salida y en generated_tokens cuando aparece. El consumidor puede omitirlo al decodificar texto. Si se alcanza max_new_tokens, el último token se devuelve sin llamar a advance innecesariamente.

Si el modelo falla después de producir un prefijo, ese prefijo puede permanecer escrito en output; la función devuelve el error del modelo y no un GenerationResult.

## Samplers

### Greedy

Selecciona el mayor logit. En empate, gana el token ID menor. No necesita scratch.

### TopK

Selecciona los k logits más altos y muestrea dentro de ese subconjunto. El umbral se valida entre 1 y vocab_size. La selección parcial es lineal promedio en vocabulario y después ordena solo los k candidatos.

### TopP

Ordena candidatos por logit descendente, acumula la masa de softmax hasta alcanzar p y muestrea dentro del conjunto resultante. p debe estar en (0,1]. La normalización resta el logit máximo y usa f64 para evitar overflow numérico.

Los empates en ranking se resuelven por token ID ascendente. La semilla se usa con XorShift64* para reproducibilidad. Este generador no es criptográfico y no debe utilizarse para seguridad o generación de secretos.

## Memoria y complejidad

SamplerScratch mantiene un candidato por ID del vocabulario. Candidate tiene dos campos de 32 bits; la reserva nominal es aproximadamente 8 bytes por token del vocabulario, más el over-allocation que pueda devolver el allocator. Para vocabulario de 32 000 tokens, el vector guarda unos 256 KiB de candidatos.

- Greedy: O(V) por token y no requiere el vector de candidatos.
- TopK: O(V) para selección parcial más O(k log k) para ordenar los candidatos seleccionados.
- TopP: O(V log V) por token al ordenar el vocabulario completo.

TopP es más costoso que TopK. El benchmark mide ambas políticas de forma aislada y no representa tokens/s de un modelo real. La optimización de TopP (por ejemplo, heaps de tamaño limitado o histogramas) solo debe adoptarse si mantiene equivalencia estadística y mejora mediciones en CPU de destino.

El modelo implementa sus propias reservas de estado. Para una arquitectura Transformer debe limitar KV cache; para una arquitectura recurrente debe limitar el estado por capa. El bucle común no oculta ni asigna esos buffers.

## Cancelación

El bucle consulta el AtomicBool:
- antes de reset/prefill;
- entre prefill y el primer token;
- entre cada token generado.

La petición no interrumpe un kernel o una llamada advance en curso. Una implementación que tenga kernels largos debe añadir checkpoints de cancelación internos. La orden de memoria Relaxed basta para observar el indicador booleano; no se usa para publicar otros datos.

## Validaciones

Antes de reset/prefill:
- vocab_size debe ser mayor que cero y caber en IDs u32;
- logits debe cubrir el vocabulario;
- output debe cubrir max_new_tokens;
- EOS y todos los IDs del prompt deben estar dentro del vocabulario;
- k, p y temperatura deben ser válidos;
- TopK/TopP necesitan SamplerScratch para todo el vocabulario.

En cada paso:
- los logits no pueden contener NaN o infinitos;
- el sampler debe producir un ID dentro del vocabulario;
- la generación termina en EOS, límite o cancelación.

## Límites actuales

ORION 0.0.1.9 contiene el bucle y tests con modelos simulados. Todavía no incluye una implementación AutoregressiveModel respaldada por pesos ORX ni un grafo neuronal real. Los resultados de pruebas solo verifican la lógica del bucle. La primera inferencia completa se entregará después de definir y probar la arquitectura, el mapa de tensores y la carga de pesos.
