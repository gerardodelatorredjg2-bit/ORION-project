# Preflight de entrenamiento ORION-Core

Estado: herramienta de verificación previa, incorporada en ORION 0.0.1.37. No es un entrenador neuronal y no inicia procesos de entrenamiento.

## Propósito

Antes de consumir cómputo en un piloto, ORION debe demostrar que la configuración está revisada, que el conjunto de datos sigue siendo exactamente el auditado y que los splits de validación/evaluación no se filtran al entrenamiento.

El preflight no decide derechos de autor ni sustituye la revisión humana. Comprueba que el manifiesto de ejecución está aprobado y que el auditor declaró el corpus `ready`.

## Entradas

- `run-manifest.json`: configuración `orion-training-run-1`, estado `approved`, revisión, modelo, tokenizer, semilla, hiperparámetros y política de splits.
- `audit-report.json`: informe `orion-corpus-audit-1` generado por `orion_corpus`.
- `corpus-manifest.json`: manifiesto exacto usado por el auditor; su SHA-256 debe coincidir.
- Carpeta de splits: debe contener `train.jsonl`, `validation.jsonl` y `test.jsonl` cuyos hashes y conteos coincidan con la auditoría.

La herramienta rechaza rutas simbólicas para los artefactos críticos, JSON inválido, claves duplicadas, valores no finitos, hashes incorrectos, splits vacíos, archivos modificados y registros que no pertenecen al split esperado.

## Política de separación

| Archivo | Uso permitido |
|---|---|
| `train.jsonl` | Optimización del modelo |
| `validation.jsonl` | Validación y selección de configuración |
| `test.jsonl` | Evaluación sellada; nunca entrenamiento ni selección iterativa |

Para `ORION_DECODER_V1`, el campo opcional/obligatorio por perfil `model.architecture_config` se valida contra el schema `orion-decoder-config-1`: el conteo de parámetros debe coincidir con `parameter_target`, el vocabulario con el tokenizer y la secuencia con el contexto máximo. El informe incorpora las estimaciones BF16/TERNARY5/F32.

El manifiesto debe declarar exactamente `training_splits: ["train"]`, `validation_split: "validation"`, `sealed_test_split: "test"` y `include_test_in_training: false`.

## Ejecución

Desde la raíz del repositorio, con los artefactos ya creados por el auditor:

```bash
PYTHONPATH=training python -m orion_training.preflight \
  --run-manifest ./experiments/run.json \
  --audit-report ./corpus/audited/audit-report.json \
  --corpus-manifest ./corpus/manifest.json \
  --data-dir ./corpus/audited \
  --report ./experiments/preflight-report.json
```

El informe se crea de forma exclusiva: una ruta de informe existente no se sobrescribe. Un resultado `ready_to_start` significa únicamente que los artefactos superaron las comprobaciones previas; `training_started` permanece en `false`. La revisión humana del plan y la decisión explícita de iniciar un experimento son pasos separados.

## Límites

- No descarga datos ni llama al modelo maestro.
- No aprueba fuentes ni interpreta licencias automáticamente.
- No genera corpus ni tokeniza datos.
- No entrena, reanuda, cuantiza ni exporta pesos.
- No sustituye la revisión de privacidad, contaminación de evaluación o términos de las fuentes.
