# ORX — especificación de contenedor 0.0.1

Estado: **borrador experimental**. Puede cambiar en revisiones 0.0.1.x. No es todavía un formato estable ni se garantiza compatibilidad hacia atrás.

## 1. Objetivos

ORX es un contenedor binario para modelos locales. El diseño prioriza:

- lectura incremental;
- acceso a bloques sin cargar el archivo completo;
- alineación explícita;
- tamaños y offsets verificables;
- metadatos extensibles;
- cuantización compacta;
- implementación posible sin dependencias externas.

ORX es un contenedor. No define por sí solo una arquitectura neuronal ni garantiza calidad o velocidad.

## 2. Convenciones

- Todos los enteros multibyte son little-endian.
- Los offsets se cuentan desde el comienzo del archivo.
- Los rangos usan la forma semiabierta [inicio, fin).
- Los campos reservados deben escribirse como cero y rechazarse si no son cero en esta revisión.
- Los lectores deben comprobar overflow antes de sumar o multiplicar tamaños.
- El lector no debe reservar memoria usando tamaños de archivo no validados.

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

Un lector debe validar magic, tamaño mínimo, campos reservados, versión soportada y que el tamaño declarado sea coherente con el tamaño real del archivo.

Cuando directory_count es mayor que cero, el rango completo de la tabla debe quedar dentro del archivo y comenzar después del encabezado. El producto directory_count * directory_entry_size y la suma con directory_offset deben comprobarse sin overflow.

## 4. Entrada del directorio

Cada entrada tiene 72 bytes como mínimo. Las entradas de 0.0.1 usan exactamente 72 bytes.

| Offset | Tamaño | Campo | Descripción |
|---:|---:|---|---|
| 0 | 2 | block_kind | Tipo de bloque |
| 2 | 1 | codec | Codificación de almacenamiento |
| 3 | 1 | quantization | Representación numérica |
| 4 | 4 | flags | Flags de bloque |
| 8 | 8 | offset | Inicio de los datos |
| 16 | 8 | stored_length | Bytes almacenados |
| 24 | 8 | unpacked_length | Bytes después de decodificar |
| 32 | 4 | alignment | Alineación requerida, potencia de dos |
| 36 | 2 | checksum_kind | Algoritmo de checksum |
| 38 | 2 | reserved | Debe ser cero |
| 40 | 32 | checksum | SHA-256 o ceros según checksum_kind |

Un lector 0.0.1 puede aceptar tamaños de entrada mayores o iguales a 72 para permitir futuras extensiones, pero debe interpretar solo los primeros 72 bytes.

Los bloques deben estar alineados, estar completamente dentro del archivo y no solaparse con el encabezado, el directorio ni otros bloques.

## 5. Tipos iniciales de bloque

| ID | Tipo | Uso |
|---:|---|---|
| 0x0001 | MANIFEST | Descripción de arquitectura, tensores y tokenizer |
| 0x0002 | TENSOR_DATA | Datos de pesos |
| 0x0003 | TOKENIZER | Reglas y configuración del tokenizer |
| 0x0004 | TOKEN_VOCAB | Vocabulario o tablas auxiliares |
| 0x0005 | MODEL_STATE | Estado inicial o parámetros auxiliares |
| 0x7FFF | EXTENSION | Bloque de extensión experimental |

Un modelo ORX válido debe contener exactamente un MANIFEST. Las reglas completas de campos del manifiesto se definirán en una revisión posterior.

## 6. Codificaciones iniciales

### Codec 0 — RAW

Los bytes del bloque se almacenan tal cual.

### Codec 1 — TERNARY5

Empaqueta cinco pesos ternarios en un byte.

Cada peso pertenece al conjunto {-1, 0, +1} y se transforma a un dígito:

- -1 → 0
- 0 → 1
- +1 → 2

Para cinco dígitos d0..d4, el byte es:

code = d0 + 3*d1 + 9*d2 + 27*d3 + 81*d4

Los códigos de 0 a 242 son válidos. Los códigos de 243 a 255 están reservados y deben rechazarse.

El último grupo incompleto se describe en el manifiesto y se completa con el valor neutro 0. Las escalas por bloque o canal se almacenan en metadatos aparte; no están incluidas en los 1,6 bits/peso.

Este codec define almacenamiento, no el kernel matemático. Un runtime puede decodificar a un buffer temporal o implementar operaciones ternarias fusionadas.

## 7. Checksum

- 0: sin checksum; el campo checksum debe estar a cero.
- 1: SHA-256 de los bytes almacenados del bloque.

El checksum permite detectar corrupción accidental o cambios en el archivo. No autentica al autor ni sustituye firmas digitales.

## 8. Reglas de validación obligatorias

Un lector seguro debe:

1. validar longitud antes de leer cualquier campo;
2. comprobar el magic;
3. rechazar versiones mayores no soportadas;
4. comprobar campos reservados;
5. comprobar multiplicaciones y sumas con operaciones checked;
6. verificar que la tabla completa está dentro del archivo;
7. comprobar alineación y límites de cada bloque;
8. rechazar solapamientos;
9. validar el checksum cuando exista;
10. no asignar memoria a partir de longitudes sin límites configurables.

## 9. Lo que queda fuera de 0.0.1

- esquema completo del manifiesto;
- catálogo formal de tipos de tensor y formas;
- firmas y autenticidad de modelos;
- compresión general;
- indexación de grandes vocabularios;
- lectura memory-mapped;
- decodificación SIMD;
- compatibilidad estable entre versiones.

Estos puntos se implementarán solo después de pruebas y benchmarks.
