# Qwen2 Decoder Profile v1

El contrato QDC1 y su mapa ORMF se describen en [QWEN2-DECODER-1](../specifications/QWEN2-DECODER-1.md).

ORION 0.0.1.31 añade:
- ID independiente `QWEN2_DECODER_V1`;
- QDC1 versionado con split-half, bias Q/K/V y tied embeddings;
- doce IDs de tensor por capa, con normas/bias F32 y matrices BF16;
- validación del mapa y soporte de descriptor ORMF dtype 5 (BF16 RAW).

La revisión no integra pesos. BF16 se puede describir y validar en ORMF, pero todavía no puede ejecutarse como matriz dentro de `MatrixWeights` ni cargarse a una sesión Qwen. El perfil Safetensors y el importador por streaming siguen pendientes.
