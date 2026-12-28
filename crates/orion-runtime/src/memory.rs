//! Arena de memoria temporal con capacidad fija y sin asignaciones.
//!
//! El llamador proporciona todo el almacenamiento. Las regiones son handles
//! seguros que dejan de ser válidos después de reset().

#![forbid(unsafe_code)]

/// Error al reservar memoria temporal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArenaError {
    /// La alineación debe ser una potencia de dos distinta de cero.
    InvalidAlignment,
    /// El cálculo de una dirección o un tamaño desbordó usize.
    AddressOverflow,
    /// La reserva excede la capacidad del buffer.
    CapacityExceeded,
}

/// Región reservada dentro de una ScratchArena.
///
/// Los campos privados impiden fabricar regiones fuera de la arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArenaAllocation {
    start: usize,
    end: usize,
    epoch: u64,
}

impl ArenaAllocation {
    /// Desplazamiento de la región respecto al inicio del buffer.
    pub fn offset(self) -> usize {
        self.start
    }

    /// Longitud de la región en bytes.
    pub fn len(self) -> usize {
        self.end - self.start
    }

    /// Indica si la región tiene longitud cero.
    pub fn is_empty(self) -> bool {
        self.start == self.end
    }
}

/// Arena bump de capacidad fija, apropiada para scratch reutilizable por capas.
///
/// Las reservas no llaman al allocator global. reset() invalida los handles
/// anteriores y permite reutilizar el buffer. No se garantiza borrado seguro
/// criptográfico; reset_zeroed() solo rellena con cero la parte previamente usada.
pub struct ScratchArena<'a> {
    storage: &'a mut [u8],
    cursor: usize,
    high_water_mark: usize,
    epoch: u64,
}

impl<'a> ScratchArena<'a> {
    /// Crea una arena sobre un buffer proporcionado por el llamador.
    pub fn new(storage: &'a mut [u8]) -> Self {
        Self {
            storage,
            cursor: 0,
            high_water_mark: 0,
            epoch: 1,
        }
    }

    /// Capacidad total del buffer.
    pub fn capacity(&self) -> usize {
        self.storage.len()
    }

    /// Bytes consumidos en la época actual, incluido el padding de alineación.
    pub fn used(&self) -> usize {
        self.cursor
    }

    /// Bytes que quedan desde el cursor actual, sin prever padding futuro.
    pub fn remaining(&self) -> usize {
        self.capacity() - self.cursor
    }

    /// Máximo cursor alcanzado desde que se creó la arena.
    pub fn high_water_mark(&self) -> usize {
        self.high_water_mark
    }

    /// Reserva una región alineada a una potencia de dos.
    ///
    /// La alineación se calcula sobre la dirección real del buffer, no solo
    /// sobre el desplazamiento, porque el inicio del slice puede no estar
    /// alineado al tamaño solicitado.
    pub fn allocate(
        &mut self,
        length: usize,
        alignment: usize,
    ) -> Result<ArenaAllocation, ArenaError> {
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(ArenaError::InvalidAlignment);
        }

        let base_address = self.storage.as_ptr() as usize;
        let current_address = base_address
            .checked_add(self.cursor)
            .ok_or(ArenaError::AddressOverflow)?;
        let remainder = current_address & (alignment - 1);
        let padding = if remainder == 0 {
            0
        } else {
            alignment - remainder
        };
        let start = self
            .cursor
            .checked_add(padding)
            .ok_or(ArenaError::AddressOverflow)?;
        let end = start
            .checked_add(length)
            .ok_or(ArenaError::AddressOverflow)?;

        if end > self.storage.len() {
            return Err(ArenaError::CapacityExceeded);
        }

        let allocation = ArenaAllocation {
            start,
            end,
            epoch: self.epoch,
        };
        self.cursor = end;
        self.high_water_mark = self.high_water_mark.max(end);
        Ok(allocation)
    }

    /// Vista inmutable de una región que siga vigente.
    pub fn get(&self, allocation: ArenaAllocation) -> Option<&[u8]> {
        self.validate(allocation)
            .then(|| &self.storage[allocation.start..allocation.end])
    }

    /// Vista mutable de una región que siga vigente.
    pub fn get_mut(&mut self, allocation: ArenaAllocation) -> Option<&mut [u8]> {
        if !self.validate(allocation) {
            return None;
        }
        Some(&mut self.storage[allocation.start..allocation.end])
    }

    /// Invalida todas las regiones y reinicia el cursor sin borrar el buffer.
    pub fn reset(&mut self) {
        self.cursor = 0;
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.epoch = 1;
        }
    }

    /// Pone a cero los bytes usados y reinicia la arena.
    ///
    /// No sustituye una primitiva de borrado criptográficamente garantizada.
    pub fn reset_zeroed(&mut self) {
        self.storage[..self.cursor].fill(0);
        self.reset();
    }

    fn validate(&self, allocation: ArenaAllocation) -> bool {
        allocation.epoch == self.epoch
            && allocation.start <= allocation.end
            && allocation.end <= self.cursor
            && allocation.end <= self.storage.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocates_regions_and_tracks_usage() {
        let mut storage = [0_u8; 64];
        let mut arena = ScratchArena::new(&mut storage);

        let first = arena.allocate(12, 1).expect("first region");
        let second = arena.allocate(8, 8).expect("aligned region");

        assert_eq!(first.len(), 12);
        assert_eq!(arena.get(first), Some(&[0_u8; 12][..]));
        assert_eq!(arena.get(second).map(|bytes| bytes.len()), Some(8));
        assert!(arena.used() >= 20);
        assert_eq!(arena.high_water_mark(), arena.used());
    }

    #[test]
    fn aligns_the_actual_address() {
        let mut storage = [0_u8; 96];
        let mut arena = ScratchArena::new(&mut storage);
        let region = arena.allocate(16, 32).expect("aligned region");
        let bytes = arena.get(region).expect("region view");

        assert_eq!((bytes.as_ptr() as usize) % 32, 0);
        assert_eq!(bytes.len(), 16);
    }

    #[test]
    fn failed_reservation_does_not_advance_the_cursor() {
        let mut storage = [0_u8; 16];
        let mut arena = ScratchArena::new(&mut storage);

        assert_eq!(
            arena.allocate(32, 1),
            Err(ArenaError::CapacityExceeded)
        );
        assert_eq!(arena.used(), 0);
        assert_eq!(arena.allocate(8, 1).expect("small region").len(), 8);
    }

    #[test]
    fn rejects_invalid_alignment() {
        let mut storage = [0_u8; 16];
        let mut arena = ScratchArena::new(&mut storage);

        assert_eq!(arena.allocate(4, 0), Err(ArenaError::InvalidAlignment));
        assert_eq!(arena.allocate(4, 3), Err(ArenaError::InvalidAlignment));
    }

    #[test]
    fn reset_invalidates_old_handles_and_preserves_high_water_mark() {
        let mut storage = [0_u8; 32];
        let mut arena = ScratchArena::new(&mut storage);
        let old = arena.allocate(20, 1).expect("region");
        arena.reset();

        assert!(arena.get(old).is_none());
        assert_eq!(arena.used(), 0);
        assert_eq!(arena.high_water_mark(), 20);
        assert_eq!(arena.allocate(4, 1).expect("reused region").len(), 4);
    }

    #[test]
    fn reset_zeroed_clears_used_bytes() {
        let mut storage = [0_u8; 16];
        let mut arena = ScratchArena::new(&mut storage);
        let region = arena.allocate(8, 1).expect("region");
        arena.get_mut(region).expect("mutable region").fill(0xA5);
        arena.reset_zeroed();

        assert_eq!(&arena.storage[..8], &[0_u8; 8]);
        assert_eq!(arena.used(), 0);
    }

    #[test]
    fn allows_zero_length_allocations() {
        let mut storage = [0_u8; 8];
        let mut arena = ScratchArena::new(&mut storage);
        let region = arena.allocate(0, 1).expect("empty region");

        assert!(region.is_empty());
        assert_eq!(arena.get(region), Some(&b""[..]));
    }
}
