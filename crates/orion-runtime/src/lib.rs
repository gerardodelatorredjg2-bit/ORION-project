//! Primitivas y kernels de ejecución del runtime ORION.
//!
//! El runtime consume contenedores ORX, aplica presupuestos de memoria y
//! ejecuta una pila decoder autoregresiva de referencia. Todavía no incluye
//! un checkpoint ORION entrenado ni pesos conversacionales.

#![deny(unsafe_op_in_unsafe_fn)]

pub mod attention;
pub mod decoder_layer;
pub mod decoder_model;
pub mod generation;
pub mod kernels;
pub mod kv_cache;
pub mod linear;
pub mod manifest;
pub mod memory;
pub mod model_loader;
pub mod model_pack;
pub mod ops;
pub mod qwen2;
pub mod simd;

/// Presupuesto de memoria configurable para una ejecución.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryBudget {
    /// RAM que el dispositivo informa como límite para este proceso.
    pub total_limit_bytes: u64,
    /// Reserva que debe quedar para el sistema operativo y otros procesos.
    pub system_reserve_bytes: u64,
    /// Reserva para runtime, tokenizer y estructuras persistentes.
    pub runtime_reserve_bytes: u64,
    /// Reserva para estado, contexto y buffers de trabajo.
    pub workspace_reserve_bytes: u64,
}

impl MemoryBudget {
    /// Perfil inicial conservador para un dispositivo con 2 GiB de RAM física.
    ///
    /// Las reservas son hipótesis configurables, no una medición del sistema:
    /// 512 MiB para sistema, 128 MiB para runtime y 256 MiB para workspace.
    pub const fn conservative_2_gib() -> Self {
        const MIB: u64 = 1024 * 1024;
        Self {
            total_limit_bytes: 2 * 1024 * MIB,
            system_reserve_bytes: 512 * MIB,
            runtime_reserve_bytes: 128 * MIB,
            workspace_reserve_bytes: 256 * MIB,
        }
    }

    /// Perfil inicial conservador para un dispositivo con 4 GiB de RAM física.
    ///
    /// Las reservas son hipótesis configurables, no una medición del sistema:
    /// 768 MiB para sistema, 256 MiB para runtime y 512 MiB para workspace.
    pub const fn conservative_4_gib() -> Self {
        const MIB: u64 = 1024 * 1024;
        Self {
            total_limit_bytes: 4 * 1024 * MIB,
            system_reserve_bytes: 768 * MIB,
            runtime_reserve_bytes: 256 * MIB,
            workspace_reserve_bytes: 512 * MIB,
        }
    }
}

/// Valida el encabezado ORX antes de que el runtime reserve memoria o cargue bloques.
pub fn parse_orx_header(bytes: &[u8]) -> Result<orx_format::Header, orx_format::ParseError> {
    orx_format::Header::parse(bytes)
}

/// Valida el contenedor ORX completo y devuelve una vista prestada sobre sus bloques.
pub fn parse_orx_container(
    bytes: &[u8],
) -> Result<orx_format::Container<'_>, orx_format::ParseError> {
    orx_format::Container::parse(bytes)
}

/// Abre un archivo ORX mediante lectura aleatoria sin cargarlo completo en RAM.
pub fn open_orx_reader<R: std::io::Read + std::io::Seek>(
    source: R,
) -> Result<orx_format::reader::OrxReader<R>, orx_format::ParseError> {
    orx_format::reader::OrxReader::open(source)
}

/// Error al calcular un presupuesto de memoria.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BudgetError {
    /// Las reservas superan el límite configurado.
    ReservationsExceedLimit,
}

impl MemoryBudget {
    /// Calcula los bytes máximos disponibles para los pesos del modelo.
    ///
    /// El resultado no incluye una garantía de que el modelo quepa: el llamador
    /// debe comparar el tamaño de trabajo real y mantener un margen adicional.
    pub fn available_for_weights(&self) -> Result<u64, BudgetError> {
        self.total_limit_bytes
            .checked_sub(self.system_reserve_bytes)
            .and_then(|remaining| remaining.checked_sub(self.runtime_reserve_bytes))
            .and_then(|remaining| remaining.checked_sub(self.workspace_reserve_bytes))
            .ok_or(BudgetError::ReservationsExceedLimit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calculates_available_weight_budget() {
        let budget = MemoryBudget {
            total_limit_bytes: 2_048,
            system_reserve_bytes: 512,
            runtime_reserve_bytes: 256,
            workspace_reserve_bytes: 256,
        };

        assert_eq!(budget.available_for_weights(), Ok(1_024));
    }

    #[test]
    fn conservative_memory_profiles_leave_explicit_weight_budgets() {
        let two_gib = MemoryBudget::conservative_2_gib();
        let four_gib = MemoryBudget::conservative_4_gib();

        assert_eq!(two_gib.available_for_weights(), Ok(1_152 * 1024 * 1024));
        assert_eq!(four_gib.available_for_weights(), Ok(2_560 * 1024 * 1024));
    }

    #[test]
    fn rejects_reservations_larger_than_limit() {
        let budget = MemoryBudget {
            total_limit_bytes: 100,
            system_reserve_bytes: 60,
            runtime_reserve_bytes: 30,
            workspace_reserve_bytes: 20,
        };

        assert_eq!(
            budget.available_for_weights(),
            Err(BudgetError::ReservationsExceedLimit)
        );
    }
}
