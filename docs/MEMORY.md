# Gestión de memoria ORION

Estado: ORION 0.0.1.6.

## Objetivo

El runtime no debe asumir que toda la RAM física está disponible. Un dispositivo de 2 GiB comparte esa memoria con el sistema operativo, el proceso, el tokenizer, el estado de conversación, las activaciones y los buffers de trabajo.

ORION separa el presupuesto en cuatro reservas:

- límite total del proceso;
- reserva del sistema;
- reserva persistente del runtime y tokenizer;
- espacio de trabajo para activaciones y estado.

El saldo es el máximo teórico que podría asignarse a pesos. No garantiza que un modelo concreto quepa ni incluye automáticamente las reservas del sistema del dispositivo.

## Perfiles iniciales

MemoryBudget::conservative_2_gib() y MemoryBudget::conservative_4_gib() son perfiles de planificación configurables, no mediciones reales de Android ni estimaciones universales.

| Perfil | RAM total | Sistema | Runtime | Workspace | Presupuesto restante para pesos |
|---|---:|---:|---:|---:|---:|
| 2 GiB | 2048 MiB | 512 MiB | 128 MiB | 256 MiB | 1152 MiB |
| 4 GiB | 4096 MiB | 768 MiB | 256 MiB | 512 MiB | 2560 MiB |

En dispositivos Android se debe medir la memoria disponible y ajustar las reservas. Un límite de proceso impuesto por el sistema puede ser menor que la RAM física instalada.

## ScratchArena

orion_runtime::memory::ScratchArena reutiliza un slice de bytes reservado por el llamador:

- no crea un Vec ni llama al allocator global;
- permite reservar regiones con alineación real de dirección;
- detecta desbordamientos y capacidad insuficiente;
- mantiene un high-water mark;
- permite recuperar la arena con reset();
- invalida las regiones anteriores después del reset;
- reset_zeroed() pone a cero la región utilizada antes de reiniciar.

La arena no hace borrado seguro criptográfico garantizado. Tampoco convierte automáticamente los bytes a slices tipados; las operaciones deben conservar las reglas de alineación y representación de Rust.

## Política de uso

1. Calcular el espacio requerido antes de reservar.
2. Reservar activaciones temporales en una arena por ejecución o por capa.
3. Reutilizar los buffers a lo largo de los tokens.
4. Medir el high-water mark con cargas representativas.
5. Mantener espacio para el sistema operativo y otras aplicaciones.
6. Devolver un error explícito cuando el presupuesto sea insuficiente; no intentar reservar RAM sin límite.

## Validación pendiente

El código y los tests verifican límites, alineación y reutilización de buffers. Aún falta medir RSS máximo y asignaciones de una inferencia completa en teléfonos ARM de 2 GiB y 4 GiB. No se declara alcanzado el objetivo de 2 GiB hasta que exista un modelo ORION y un test reproducible de proceso completo.
