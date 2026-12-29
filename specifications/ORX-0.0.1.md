# ORX — especificación de contenedor 0.0.1

Estado: **borrador experimental**. El formato de contenedor se mantiene en 0.0.1 durante la revisión del proyecto ORION 0.0.1.1. No es todavía un formato estable y no se garantiza compatibilidad hacia atrás.

## 1. Objetivos

ORX es un contenedor binario para modelos locales. El diseño prioriza:

- lectura y validación incremental;
- acceso a bloques sin copiar las matrices de pesos;
- alineación explícita;
- tamaños y offsets verificables;
- metadatos extensibles;
- cuantización compacta;
- parser de referencia sin dependencias de terceros.

ORX es un contenedor. No define por sí solo una arquitectura neuronal ni garantiza calidad o velocidad.

## 2. Convenciones

- Todos los enteros multibyte son little-endian.
- Los offsets se cuentan desde el comienzo del archivo.
- Los rangos usan la forma semiabierta [inicio, fin).
- Los campos reservados deben escribirse como cero y rechazarse si no son cero en esta revisión.
- Los lectores deben comprobar overflow antes de sumar o multiplicar tamaños.
- El lector no debe reservar memoria usando tamaños de archivo no validados.
- Los bytes del bloque se mantienen prestados del archivo de entrada; el parser no copia sus contenidos.

## 3. Encabezado fijo

El encabezado ocupa 64 bytes.

| Offset | Tamaño | Campo | Descripción |
|---:|---:|---|---|
| 0 | 4 | magic | Bytes ORX\0 |
| 4 | 2 | format_major | Versión mayor del contenedor |
| 6 | 2 | format_minor | Versión menor |
| 8 | 2 | format_patch | Revisión de formato |
| 10 | 2 | header_size | Tamaño total del encabezado, mínimo 64 |
| 12 | 4 | flags | Flags del contenedor; cero en 0.0.1 |
| 16 | 8 | directory_offset | Offset de la tabla de bloques |
| 24 | 4 | directory_count | Número de entradas |
| 28 | 4 | directory_entry_size | Tamaño de cada entrada, mínimo 72 |
| 32 | 8 | file_size | Tamaño declarado del archivo |
| 40 | 24 | reserved | Debe ser cero |

El parser 0.0.1.1 admite versiones de formato con major=0, minor=0 y patch entre 0 y 1. Una versión mayor, minor no reconocido o patch futuro se rechaza.

Un lector debe validar magic, tamaño mínimo, campos reservados, flags, versión soportada y que el tamaño declarado sea idéntico al tamaño real.

Cuando directory_count es mayor que cero, el rango completo de la tabla debe quedar dentro del archivo y comenzar después del encabezado, con alineación de 8 bytes. El producto directory_count * directory_entry_size y la suma con directory_offset deben comprobarse sin overflow.

## 4. Entrada del directorio

Cada entrada tiene 72 bytes como mínimo. Las entradas de 0.0.1 usan exactamente 72 bytes.

| Offset | Tamaño | Campo | Descripción |
|---:|---:|---|---|
| 0 | 2 | block_kind | Tipo de bloque |
| 2 | 1 | codec | Codificación de almacenamiento |
| 3 | 1 | quantization | Representación numérica |
| 4 | 4 | flags | Flags de bloque; cero en 0.0.1 |
| 8 | 8 | offset | Inicio de los datos |
| 16 | 8 | stored_length | Bytes almacenados |
| 24 | 8 | unpacked_length | Longitud lógica tras decodificar |
| 32 | 4 | alignment | Alineación requerida, potencia de dos |
| 36 | 2 | checksum_kind | Algoritmo de checksum |
| 38 | 2 | reserved | Debe ser cero |
| 40 | 32 | checksum | SHA-256 o ceros según checksum_kind |

En codec RAW, unpacked_length se mide en bytes. En TERNARY5, unpacked_length es el número de valores ternarios, cada uno expandido a un i8.

Un lector puede aceptar entradas mayores o iguales a 72 para permitir futuras extensiones, pero en esta revisión solo interpreta los primeros 72 bytes.

Los bloques deben estar alineados, estar completamente dentro del archivo y no solaparse con el encabezado, el directorio ni otros bloques. Los bloques vacíos no están permitidos en 0.0.1.

## 5. Tipos iniciales de bloque

| ID | Tipo | Uso |
|---:|---|---|
| 0x0001 | MANIFEST | Descripción de arquitectura, tensores y tokenizer |
| 0x0002 | TENSOR_DATA | Datos de pesos |
| 0x0003 | TOKENIZER | Reglas y configuración del tokenizer |
| 0x0004 | TOKEN_VOCAB | Vocabulario o tablas auxiliares |
| 0x0005 | MODEL_STATE | Estado inicial o parámetros auxiliares |
| 0x0006 | MODEL_CONFIG | Parámetros de arquitectura (por ejemplo ODC1 para ORION_DECODER_V1) |
| 0x7FFF | EXTENSION | Bloque de extensión experimental |

Un contenedor de modelo válido debe contener exactamente un MANIFEST. El parser orx-format verifica su presencia y unicidad y valida la estructura ORX. El runtime valida el esquema interno ORMF v1.0/v1.1 descrito en specifications/ORION-MANIFEST-1.md y comprueba sus referencias al directorio. ORMF v1.1 puede referenciar MODEL_CONFIG (0x0006); para ORION_DECODER_V1, ese bloque usa el esquema ODC1 de ORION-DECODER-BASELINE-1.md.

## 6. Codificaciones iniciales

### Codec 0 — RAW

Los bytes del bloque se almacenan tal cual. stored_length debe ser igual a unpacked_length.

### Codec 1 — TERNARY5

Empaqueta cinco pesos ternarios en un byte. En 0.0.1.1 se permite únicamente para bloques TENSOR_DATA y requiere quantization=1, que representa pesos ternarios expandidos como i8.

Cada peso pertenece al conjunto {-1, 0, +1} y se transforma a un dígito:

- -1 → 0
- 0 → 1
- +1 → 2

Para cinco dígitos d0..d4, el byte es:

code = d0 + 3*d1 + 9*d2 + 27*d3 + 81*d4

Los códigos de 0 a 242 son válidos. Los códigos de 243 a 255 están reservados y deben rechazarse.

Los valores de cada tensor se empaquetan como un flujo lineal en el orden row-major definido por el manifiesto. Los grupos de cinco valores pueden cruzar límites entre filas; no se inserta padding por fila. Solo el último grupo incompleto del tensor se rellena con el valor neutro 0 (dígito 1), y el decodificador valida que ese relleno sea neutro. El tamaño almacenado es ceil(unpacked_length / 5).

Las escalas por bloque o canal se almacenan en metadatos aparte; no están incluidas en los 1,6 bits/peso. TERNARY5 define almacenamiento, no el kernel matemático: decodificar a i8 es una ruta de referencia, no necesariamente la ruta rápida de inferencia.

## 7. Checksum

- 0: sin checksum; el campo checksum debe estar a cero.
- 1: SHA-256 de los bytes almacenados del bloque.

El parser de referencia verifica SHA-256 en 0.0.1.1 sin dependencias externas y sin copiar el bloque. El checksum detecta corrupción accidental o cambios en el archivo; no autentica al autor ni sustituye firmas digitales.

## 8. Límites del parser de referencia

Los valores predeterminados de ParseLimits en ORION 0.0.1.2 son:

| Límite | Valor |
|---|---:|
| Archivo | 8 GiB |
| Entradas de directorio | 65 536 |
| Bloque almacenado | 64 MiB |
| Bloque expandido | 320 MiB |
| Suma expandida | 16 GiB |

Los consumidores pueden establecer límites menores. Los límites son protecciones de parsing, no una promesa de que el hardware tenga memoria suficiente para ejecutar el modelo.

El parser crea una lista de entradas y una lista temporal de rangos para detectar solapamientos. Los bytes de los bloques no se copian. Las asignaciones de metadatos se hacen después de comprobar el límite de entradas.

## 8.1. Lector basado en Read + Seek

OrxReader permite abrir un origen seekable sin cargar el archivo completo:

1. consulta el tamaño del archivo;
2. lee el encabezado fijo;
3. lee únicamente las entradas del directorio;
4. valida límites, codecs, manifest y solapamientos;
5. deja el origen abierto para leer bloques bajo demanda.

read_block_into lee un bloque completo en un buffer que aporta el llamador. El tamaño del buffer debe ser exactamente stored_length. Si el bloque tiene SHA-256, se verifica al leerlo. El llamador puede reutilizar el mismo buffer para varios bloques.

El lector no asigna buffers de pesos. Cada aplicación decide cuánta memoria dedica a un bloque y puede reducir max_block_stored_length y max_block_unpacked_length para ajustarse a su dispositivo. La lectura de subrangos y los orígenes no seekables quedan para otra revisión.

## 8.2. Escritor incremental de referencia

Desde ORION 0.0.1.19, `orx-format::writer::write_orx` emite un contenedor desde slices de bloques y un destino `Write + Seek` vacío. El escritor calcula offsets, padding de alineación, tamaño de directorio y SHA-256 antes de escribir. El payload se transmite bloque a bloque sin construir una segunda copia del archivo completo en memoria.

El escritor de referencia:
- exige al menos un bloque y exactamente un MANIFEST RAW sin cuantización;
- admite RAW y TERNARY5 según las restricciones de esta revisión;
- rechaza longitudes incompatibles, alineaciones no potencia de dos, códigos TERNARY5 reservados y padding no neutro;
- escribe SHA-256 en todos los bloques;
- requiere que el destino esté vacío; un archivo debe abrirse con truncado.

El escritor no interpreta ORMF, no asigna IDs ni dimensiones a tensores, no convierte pesos o tokenizers externos y no firma el archivo. La construcción de manifiestos y la conversión de checkpoints pertenecen a capas superiores que deben validar la semántica antes de llamar al escritor.

## 9. Validación obligatoria

Un lector seguro debe:

1. validar longitud antes de leer cualquier campo;
2. comprobar el magic y la versión;
3. comprobar campos reservados y flags;
4. comprobar multiplicaciones y sumas con operaciones checked;
5. verificar que la tabla completa está dentro del archivo;
6. comprobar alineación y límites de cada bloque;
7. rechazar solapamientos;
8. requerir exactamente un MANIFEST;
9. validar el checksum cuando exista;
10. aplicar límites configurables antes de reservar memoria;
11. validar las longitudes según el codec;
12. rechazar codecs y códigos no soportados.

## 10. Fuera de alcance

- grafo de ejecución y semántica de arquitectura;
- catálogo semántico completo de nombres e IDs de tensor por arquitectura;
- autenticación mediante firma;
- compresión general;
- indexación de grandes vocabularios;
- lectura desde orígenes no seekables y lectura parcial de un bloque;
- memory mapping;
- kernels SIMD para TERNARY5;
- compatibilidad estable entre versiones.

Estos puntos se implementarán después de pruebas y benchmarks. ORMF v1 define los metadatos estructurales básicos, pero no constituye todavía una arquitectura de modelo completa.
