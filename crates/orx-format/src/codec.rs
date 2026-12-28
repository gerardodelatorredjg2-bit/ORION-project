//! Codificaciones compactas de ORX.
//!
//! TERNARY5 empaqueta cinco valores {-1, 0, +1} en un byte usando base 3.
//! El API escribe en buffers del llamador y no realiza asignaciones.

#![forbid(unsafe_code)]

/// Errores de codificación TERNARY5.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ternary5Error {
    /// El tamaño del buffer no coincide con el tamaño requerido.
    InvalidLength,
    /// El valor de entrada no pertenece a {-1, 0, +1}.
    InvalidValue,
    /// Un byte codificado está en el rango reservado 243..=255.
    InvalidCode,
    /// El relleno del último grupo no representa el valor neutro.
    InvalidPadding,
}

/// Calcula el número de bytes necesarios para empaquetar value_count pesos.
pub fn ternary5_encoded_len(value_count: usize) -> Option<usize> {
    value_count.checked_add(4).map(|count| count / 5)
}

/// Codifica exactamente cinco pesos ternarios por byte.
///
/// Los valores de salida válidos son -1, 0 y +1. El último grupo parcial se
/// rellena con ceros neutros. El buffer de salida debe tener el tamaño exacto
/// devuelto por ternary5_encoded_len.
pub fn encode_ternary5(values: &[i8], output: &mut [u8]) -> Result<(), Ternary5Error> {
    let expected_len = ternary5_encoded_len(values.len()).ok_or(Ternary5Error::InvalidLength)?;
    if output.len() != expected_len {
        return Err(Ternary5Error::InvalidLength);
    }

    for (group_index, group) in values.chunks(5).enumerate() {
        let mut code = 0_u16;
        let mut factor = 1_u16;

        for position in 0..5 {
            let value = group.get(position).copied().unwrap_or(0);
            let digit = match value {
                -1 => 0_u16,
                0 => 1_u16,
                1 => 2_u16,
                _ => return Err(Ternary5Error::InvalidValue),
            };
            code += digit * factor;
            factor *= 3;
        }

        output[group_index] = u8::try_from(code).map_err(|_| Ternary5Error::InvalidCode)?;
    }

    Ok(())
}

/// Decodifica TERNARY5 en un buffer i8 proporcionado por el llamador.
///
/// value_count debe representar el número original de pesos. Cuando el
/// último byte contiene posiciones de relleno, estas deben ser valores neutros.
pub fn decode_ternary5(
    input: &[u8],
    value_count: usize,
    output: &mut [i8],
) -> Result<(), Ternary5Error> {
    let expected_len = ternary5_encoded_len(value_count).ok_or(Ternary5Error::InvalidLength)?;
    if input.len() != expected_len || output.len() != value_count {
        return Err(Ternary5Error::InvalidLength);
    }

    for (group_index, code) in input.iter().copied().enumerate() {
        if code > 242 {
            return Err(Ternary5Error::InvalidCode);
        }

        let mut remaining = u16::from(code);
        for position in 0..5 {
            let digit = remaining % 3;
            remaining /= 3;
            let output_index = group_index * 5 + position;

            if output_index < value_count {
                output[output_index] = match digit {
                    0 => -1,
                    1 => 0,
                    2 => 1,
                    _ => return Err(Ternary5Error::InvalidCode),
                };
            } else if digit != 1 {
                return Err(Ternary5Error::InvalidPadding);
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encoded_length_handles_empty_and_partial_groups() {
        assert_eq!(ternary5_encoded_len(0), Some(0));
        assert_eq!(ternary5_encoded_len(1), Some(1));
        assert_eq!(ternary5_encoded_len(5), Some(1));
        assert_eq!(ternary5_encoded_len(6), Some(2));
    }

    #[test]
    fn round_trips_values_and_neutral_padding() {
        let values = [-1, 0, 1, 1, -1, 0, 1];
        let mut encoded = [0_u8; 2];
        let mut decoded = [9_i8; 7];

        encode_ternary5(&values, &mut encoded).expect("encode");
        decode_ternary5(&encoded, values.len(), &mut decoded).expect("decode");

        assert_eq!(decoded, values);
    }

    #[test]
    fn round_trips_every_possible_five_value_code() {
        for code in 0_u16..243 {
            let mut values = [0_i8; 5];
            let mut remaining = code;
            for value in &mut values {
                *value = match remaining % 3 {
                    0 => -1,
                    1 => 0,
                    _ => 1,
                };
                remaining /= 3;
            }

            let mut encoded = [0_u8; 1];
            let mut decoded = [0_i8; 5];
            encode_ternary5(&values, &mut encoded).expect("encode");
            decode_ternary5(&encoded, 5, &mut decoded).expect("decode");
            assert_eq!(decoded, values);
            assert_eq!(u16::from(encoded[0]), code);
        }
    }

    #[test]
    fn rejects_reserved_byte_values() {
        let mut output = [0_i8; 5];
        assert_eq!(
            decode_ternary5(&[243], 5, &mut output),
            Err(Ternary5Error::InvalidCode)
        );
        assert_eq!(
            decode_ternary5(&[255], 5, &mut output),
            Err(Ternary5Error::InvalidCode)
        );
    }

    #[test]
    fn rejects_non_neutral_padding() {
        let mut output = [0_i8; 1];
        // 1 ternary digit followed by padding with digit zero instead of one.
        assert_eq!(
            decode_ternary5(&[0], 1, &mut output),
            Err(Ternary5Error::InvalidPadding)
        );
    }

    #[test]
    fn rejects_invalid_input_values_and_lengths() {
        let mut encoded = [0_u8; 1];
        assert_eq!(
            encode_ternary5(&[2], &mut encoded),
            Err(Ternary5Error::InvalidValue)
        );
        assert_eq!(
            encode_ternary5(&[0], &mut []),
            Err(Ternary5Error::InvalidLength)
        );
        assert_eq!(
            decode_ternary5(&[1], 1, &mut [0_i8; 2]),
            Err(Ternary5Error::InvalidLength)
        );
    }
}
