# Versionado ORION

ORION mantiene una versión de proyecto independiente de las versiones de los crates Cargo y del contenedor ORX.

## Hitos de desarrollo

Durante la construcción del motor se usa el archivo VERSION con cuatro componentes:

- 0.0.1: fundamentos del workspace, el formato y el runtime;
- 0.0.1.1 a 0.0.1.49: revisiones incrementales del primer hito; 0.0.1.7 incorpora ORMF v1 y la primera CLI de inspección; 0.0.1.8 añade tokenizador byte-BPE OTK/OTV; 0.0.1.9 añade el bucle autoregresivo y muestreo; 0.0.1.10 añade proyección densa de referencia y el contrato candidato ORION Decoder Baseline v1; 0.0.1.11 añade RoPE y atención incremental GQA; 0.0.1.12 añade KV cache fija por capas; 0.0.1.13 conecta las primitivas en un forward incremental de una capa decoder; 0.0.1.14 añade la pila decoder completa y su sesión AutoregressiveModel; 0.0.1.15 añade el loader ORX por bloques, ODC1 y el tokenizer integrado; 0.0.1.16 ejecuta matrices TERNARY5 directamente y carga pesos packed sin expansión F32; 0.0.1.17 añade comparación de prefill F32 frente a TERNARY5 en un decoder sintético completo; 0.0.1.18 elimina ramas por peso en el matvec TERNARY5 y mide una primera mejora frente a F32; 0.0.1.19 añade el escritor ORX incremental con alineación, SHA-256 y validación de TERNARY5; 0.0.1.20 añade el constructor y serializador validado de manifiestos ORMF v1.0/v1.1; 0.0.1.21 conecta ORMF con el escritor ORX mediante un empaquetador completo y una prueba end-to-end; 0.0.1.22 añade un lector neutral de encabezados Safetensors y copia por tensor acotada a 64 KiB; 0.0.1.23 añade SHA-256 incremental y escritura ORX desde rangos seekable con buffer fijo de 64 KiB; 0.0.1.24 conecta el writer streaming con el serializador ORMF para crear modelos ORX completos desde fuentes externas; 0.0.1.25 añade mapeos explícitos de tensores y conversiones BF16/F16 a F32 por streaming; 0.0.1.26 permite validar y mapear checkpoints Safetensors multi-shard; 0.0.1.27 añade OTK/OTV v2, importador ByteLevel BPE estricto y loader ORX unificado; 0.0.1.28 añade una CLI offline de conversión de tokenizer.json y actualiza orion-inspect para v1/v2; 0.0.1.29 añade comparación golden de IDs/decode contra Hugging Face Tokenizers para el tokenizer Qwen2.5 fijado; 0.0.1.30 añade RoPE split-half y bias opcional Q/K/V para futuras arquitecturas del decoder, sin alterar el loader V1; 0.0.1.31 añade QDC1/QWEN2_DECODER_V1, un mapa ORMF Qwen2 y dtype BF16 RAW (sin kernels de inferencia BF16 todavía); 0.0.1.32 fija Qwen3-4B-Instruct-2507 como maestro textual, Qwen3-8B como verificador selectivo y ORION-Core como primera familia propia (sin entrenamiento ejecutado todavía); 0.0.1.33 añade matvec, embedding lookup y decoder CPU BF16 sin expansión permanente de pesos (loader Qwen2 completo pendiente); 0.0.1.34 añade el auditor de corpus ORION-Core con manifiesto de derechos, deduplicación entre splits, hashes y tests Python (sin corpus real ni entrenamiento todavía); 0.0.1.35 fija revisiones de datasets candidatos y un manifiesto piloto bloqueado hasta revisión humana de derechos; 0.0.1.36 añade un adaptador local OASST1→SFT con SHA fijada, reconstrucción de rank y rights gate (sin procesar datos reales); 0.0.1.37 añade preflight estricto de manifiestos, hashes y separación de splits; 0.0.1.38 fija una configuración candidata ORION-Core 0.5B y estima el presupuesto BF16/TERNARY5; 0.0.1.39 añade entrenador ByteLevel BPE desde train auditado y exportación OTK/OTV v2; 0.0.1.40 añade conversión de train/validation a secuencias ORSQ con máscaras SFT y test sellado; 0.0.1.41 añade lector ORSQ streaming con comprobación SHA-256, validación de IDs/máscaras y CLI de inspección; 0.0.1.42 añade el forward PyTorch de referencia ORION_DECODER_V1 con CI CPU; 0.0.1.43 añade el entrenador ORSQ con AdamW, validación y exportación Safetensors, probado con fixtures sintéticos; 0.0.1.44 añade el empaquetador F32 Safetensors→ORX con mapa ORMF/ODC1 y validación estructural del runtime; 0.0.1.45 añade una prueba dorada de paridad de logits PyTorch↔Rust sobre un checkpoint ORX sintético; 0.0.1.46 extiende la paridad al primer avance incremental con KV cache y golden logits del token siguiente; 0.0.1.47 amplía la paridad a cuatro avances consecutivos hasta completar el contexto del fixture; 0.0.1.48 añade prefills de distintas longitudes, rechazo sin mutación al llenar KV y pruebas PyTorch con varias semillas/contextos; 0.0.1.49 documenta la revisión preliminar de derechos de datos y añade un filtro fail-closed de etiquetas PII al adaptador OASST1;
- 0.0.2, 0.0.3 y 0.0.4: modelo ejecutable, calidad y endurecimiento;
- después de cumplir los criterios de publicación, 0.1.0-beta.1.

La cadena oficial de desarrollo se guarda en VERSION. Un número mayor no implica por sí solo un modelo inteligente, rendimiento demostrado ni estado de beta.

## Publicación beta y estable

Los artefactos publicados usarán versiones SemVer:

- 0.1.0-beta.1, 0.1.0-beta.2, etc. para versiones beta públicas;
- 0.1.0 para la primera edición estable después de resolver los problemas bloqueantes.

La beta solo se publicará si cumple los criterios de ROADMAP.md: modelo conversacional funcional, evaluación reproducible, instalación sin red, métricas reales de memoria/velocidad y licencias verificadas.

## Cargo y SemVer

Cargo usa versiones compatibles con Semantic Versioning de tres componentes. Por eso los crates Rust mantienen una versión Cargo válida, inicialmente 0.0.1, mientras que VERSION puede seguir el esquema de cuatro componentes durante el desarrollo. No se debe escribir 0.0.1.1 como versión de paquete Cargo.

## Formatos de tokenizer

Los bloques TOKENIZER/TOKEN_VOCAB conservan su propia versión OTK/OTV, independiente de la versión ORION. OTK/OTV v1 es el byte-BPE nativo; v2 es el perfil externo ByteLevel BPE definido en `specifications/ORION-TOKENIZER-2.md`. El loader detecta ambas versiones y mantiene APIs de scratch diferenciadas mediante `TokenizerScratch`.

## Formato ORX y modelo

El contenedor ORX tiene su propio número de versión. El manifiesto, el tokenizer y los pesos también tendrán sus identificadores/versiones propios. Ninguno debe confundirse con la versión del motor, de la aplicación o del modelo entrenado.
