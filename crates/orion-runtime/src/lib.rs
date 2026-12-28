//! Primitivas y kernels de ejecución del runtime ORION.
//!
//! El runtime consume contenedores ORX, aplica presupuestos de memoria y
//! ejecuta operaciones matemáticas propias. Todavía no incluye un grafo neuronal
//! completo ni un bucle de generación de tokens.

#![forbid(unsafe_code)]

pub mod kernels;
pub mod ops;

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
