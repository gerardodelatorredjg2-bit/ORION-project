# Empaquetado Safetensors → ORX

Estado: implementación de referencia del conversor \`orion-pack\` para checkpoints F32 de \`ORION_DECODER_V1\`. Este paso convierte el contenedor de pesos; no ejecuta la inferencia ni certifica la calidad del modelo.

## Entrada requerida

El directorio de checkpoint debe haber sido creado por \`orion_training.train_decoder\` e incluir:

- \`config.json\`, con el esquema y las dimensiones exactas de ORION_DECODER_V1.
- \`training-report.json\`, con estado completado, hashes de procedencia, tokenizer bundle y hashes de cada shard.
- \`model.safetensors.index.json\` y todos los shards enumerados en el índice.

Los archivos \`tokenizer.otk\` y \`token_vocab.otv\` se proporcionan por separado desde el bundle producido por \`orion_training.tokenizer_train\`. El empaquetador calcula el SHA-256 canónico del bundle y lo compara con \`training-report.json\`; no basta con que ambos tokenizers tengan el mismo tamaño de vocabulario.

## Uso

Desde la raíz del repositorio, primero compila el comando:

\`\`\`bash
cargo build --release -p orion-tools --bin orion-pack
\`\`\`

Después ejecuta:

\`\`\`bash
target/release/orion-pack \\
  --checkpoint-dir /ruta/checkpoint-orion \\
  --tokenizer-otk /ruta/tokenizer.otk \\
  --tokenizer-otv /ruta/token_vocab.otv \\
  --output /ruta/salida/orion-core.orx
\`\`\`

El directorio padre de la salida debe existir. La salida no se sobrescribe: el comando crea un temporal junto al destino, escribe y valida el ORX y publica el archivo mediante creación atómica sin reemplazar otro archivo.

## Validaciones

\`orion-pack\` aplica un contrato deliberadamente explícito:

- Acepta únicamente checkpoints F32 de ORION_DECODER_V1, con embeddings atados, RoPE intercalado y proyecciones sin bias.
- Exige exactamente los nombres, formas y conteos del mapa tensorial ORION. Rechaza tensores faltantes, adicionales o \`lm_head\`.
- Contrasta el índice global con el training report, vuelve a calcular los SHA-256 de los shards y vuelve a comprobarlos tras el empaquetado.
- Verifica que el bundle OTK/OTV coincida con el hash que acompañó al entrenamiento, que el vocabulario tenga la dimensión del modelo y que exista el token EOS.
- Comprueba que cada peso F32 sea finito mientras lo transmite.
- Copia los tensores desde sus offsets Safetensors a los bloques ORX mediante streaming de 64 KiB, sin crear una segunda copia de todas las matrices en RAM.
- Genera los descriptores ORMF y el bloque ODC1 de configuración del decoder.
- Vuelve a abrir el contenedor resultante y ejecuta \`inspect_decoder_load_requirements\` del runtime Rust para validar arquitectura, configuración, IDs, formas y conteo total de parámetros.

El informe JSON que imprime el comando incluye el hash y el tamaño del ORX, parámetros, tensores, tokenizer, dtype y estado de la validación estructural del runtime.

## Límites actuales

- Solo se aceptan pesos F32. La conversión/compresión a TERNARY5 es un trabajo separado.
- La comprobación ORX actual valida la estructura y el mapa que el loader espera; todavía no ejecuta el forward Rust ni compara logits frente a PyTorch.
- No convierte checkpoints de arquitecturas externas ni intenta adivinar nombres de tensores.
- El empaquetador no abre el split test. La procedencia y los flags de test del informe de entrenamiento se conservan y se exigen cerrados.
- La CI usa un decoder pequeño, tokenizer sintético y pesos sintéticos. No hay todavía un checkpoint entrenado real de ORION-Core ni un corpus autorizado.
