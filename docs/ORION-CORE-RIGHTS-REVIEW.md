# Revisión de derechos y privacidad para ORION-Core

Fecha de revisión documental: 2027-01-02

**Estado: evaluación preliminar; ninguna fuente queda aprobada.** Este documento resume declaraciones públicas y riesgos que deben evaluarse. No es asesoramiento jurídico, no determina por sí solo que un conjunto sea apto y no autoriza descargas, ingesta, entrenamiento ni redistribución. La decisión `rights_review.status` del registro sigue requiriendo una atestación humana independiente.

## 1. OASST1 — candidato SFT, todavía bloqueado

Fuentes consultadas:

- Dataset y esquema: https://huggingface.co/datasets/OpenAssistant/oasst1
- FAQ oficial de OpenAssistant: https://projects.laion.ai/Open-Assistant/docs/faq
- Requisitos públicos de datasets de OpenAssistant: https://projects.laion.ai/Open-Assistant/docs/data/datasets
- Revisión fijada en el registro ORION: `fdf72ae0827c1cda404aff25b6603abec9e3399b`

El dataset card identifica OASST1 como un corpus de conversaciones generadas y anotadas por personas. Describe 161.443 mensajes en 35 idiomas, 461.292 valoraciones y más de 10.000 árboles; el contenido fue recogido hasta el 12 de abril de 2023. Hugging Face muestra la declaración `apache-2.0`, y la FAQ del proyecto declara expresamente que los datos se publican bajo Apache-2.0. Son señales relevantes a favor del uso del dataset, no una comprobación del historial de consentimiento, de cada contribución individual ni de los datos personales residuales.

El esquema incluye `deleted`, `review_result`, `synthetic`, `rank`, `tree_state` y `labels.pii`. El adaptador ORION mantiene los filtros estructurales existentes y, desde 0.0.1.49, exige una señal PII válida con `count > 0` y `value == 0`. Si el valor PII es positivo, o la etiqueta falta, está duplicada o es inválida, el mensaje se excluye. Las ramas estructurales y las respuestas hermanas se conservan para no sustituir una respuesta preferida filtrada por una respuesta inferior.

**Límite del filtro:** `labels.pii` es una señal agregada de anotación y no un detector completo. Un valor cero no demuestra que el texto no contenga nombres, direcciones, teléfonos, identificadores, información médica u otros datos personales. La guía de datasets de OpenAssistant dice que los datasets no deben contener información personal de individuos privados. Se necesita una revisión manual de privacidad sobre muestras representativas, además de comprobar los términos de contribución/consentimiento y las condiciones aplicables al entrenamiento y distribución del modelo.

Decisión actual: mantener OASST1 como candidato prioritario para SFT, pero con `rights_review.status=pending`. No exportar, transformar ni entrenar con datos reales hasta que un responsable humano revise la licencia y los términos aplicables, la procedencia y consentimiento de contribuciones, privacidad/PII y condiciones de publicación del modelo derivado, y documente evidencia concreta.

## 2. FineWeb-2 español — diferido

Fuentes consultadas:

- Dataset: https://huggingface.co/datasets/HuggingFaceFW/fineweb-2
- ODC-By 1.0: https://opendatacommons.org/licenses/by/1-0/
- Términos vigentes de Common Crawl: https://www.commoncrawl.org/terms-of-use

La declaración ODC-By 1.0 cubre derechos sobre la base de datos y ciertos derechos de base de datos, pero su sección 2.4 aclara que no cubre los derechos independientes que puedan recaer sobre cada elemento de contenido (incluidos derechos de autor, protección de datos, privacidad y personalidad). Por ello, la etiqueta ODC-By del conjunto no demuestra por sí sola que cada página o texto incorporado pueda usarse para entrenar o redistribuir un modelo.

Los términos actuales de Common Crawl dicen que el contenido rastreado puede estar sujeto a términos propios del sitio de origen, atribuyen al originador la responsabilidad del contenido y exigen respetar derechos de terceros. También incluyen una cláusula de indemnización que menciona expresamente reclamaciones relacionadas con el uso de contenido rastreado para entrenar sistemas de IA/ML. Estos términos aumentan la necesidad de una revisión jurídica específica antes de cualquier uso de FineWeb-2.

Decisión actual: mantener FineWeb-2 en `rights_review.status=pending` y diferido. No descargar ni ingerir sus shards. Reabrir la revisión solo cuando exista un método verificable para conservar URL/procedencia, excluir o resolver contenido con derechos incompatibles y documentar la base de uso del contenido individual, además de revisar los términos vigentes de Common Crawl y la licencia de la base de datos.

## 3. Evaluación y separación de conjuntos

Global-MMLU español continúa marcado como `evaluation_only`. Su split test debe permanecer sellado: no entra en entrenamiento, selección de ejemplos, prompts del maestro ni generación de datos sintéticos. La aprobación de otra fuente no cambia esta separación.

## 4. Lista de comprobación humana antes de aprobar una fuente

La persona responsable debe aportar, para la revisión fijada:

1. Identidad del conjunto, SHA/revisión exacta y copia de la licencia y términos aplicables en la fecha de la decisión.
2. Evidencia de que las contribuciones/textos pueden usarse para el propósito previsto, incluido entrenamiento de modelos y la forma de publicar o distribuir pesos.
3. Revisión de privacidad, consentimiento, información personal y filtros aplicados; indicar límites y muestras revisadas.
4. Obligaciones de atribución, avisos, share-alike, restricciones de redistribución y requisitos para artefactos derivados.
5. Nombre del revisor, fecha ISO, enlaces/evidencia y notas explícitas para la atestación de `rights_review`.

Solo después de una decisión documentada se podrá cambiar manualmente un estado de `pending` a `approved`. La herramienta de auditoría no interpreta licencias ni aprueba derechos automáticamente.

## 5. Estado del piloto

- OASST1: candidato prioritario, pero pendiente de revisión humana de derechos, consentimiento y privacidad.
- FineWeb-2 español: diferido; ODC-By de la base de datos no aclara por sí sola los derechos de cada contenido y los términos de Common Crawl incluyen riesgos contractuales adicionales.
- Wikipedia español y xP3x: siguen diferidos por los riesgos y obligaciones ya anotados en el registro.
- Global-MMLU español: evaluación únicamente; test sellado.
- Descarga, exportación, preparación de corpus, tokenizer real y entrenamiento con datos reales: no autorizados ni ejecutados.

La CI de ORION usa fixtures sintéticos para probar los filtros; esos fixtures no representan una aprobación ni contienen datos extraídos de los conjuntos reales.
