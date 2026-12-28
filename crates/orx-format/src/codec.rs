//! Codificaciones y kernels compactos de ORX.
//!
//! TERNARY5 empaqueta cinco valores {-1, 0, +1} en un byte usando base 3.
//! Los kernels escriben en buffers del llamador y no realizan asignaciones.

#![forbid(unsafe_code)]

/// Errores de codificación y cálculo TERNARY5.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ternary5Error {
    /// El tamaño de un buffer no coincide con el tamaño requerido.
    InvalidLength,
    /// El valor de entrada no pertenece a {-1, 0, +1}.
    InvalidValue,
    /// Un byte codificado está en el rango reservado 243..=255.
    InvalidCode,
    /// El relleno del último grupo no representa el valor neutro.
    InvalidPadding,
}

/// Calcula el número de bytes necesarios para empaquetar value_count pesos.
#[inline]
pub fn ternary5_encoded_len(value_count: usize) -> Option<usize> {
    value_count.checked_add(4).map(|count| count / 5)
}

const fn build_decode_table() -> [[i8; 5]; 243] {
    let mut table = [[0_i8; 5]; 243];
    let mut code = 0_usize;

    while code < 243 {
        let mut remaining = code;
        let mut position = 0_usize;
        while position < 5 {
            table[code][position] = match remaining % 3 {
                0 => -1,
                1 => 0,
                _ => 1,
            };
            remaining /= 3;
            position += 1;
        }
        code += 1;
    }

    table
}

/// Tabla constante de decodificación. Ocupa 1 215 bytes de datos.
static TERNARY5_DECODE_TABLE: [[i8; 5]; 243] = build_decode_table();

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
        let decoded = TERNARY5_DECODE_TABLE
            .get(usize::from(code))
            .ok_or(Ternary5Error::InvalidCode)?;
        let group_start = group_index
            .checked_mul(5)
            .ok_or(Ternary5Error::InvalidLength)?;

        for (position, value) in decoded.iter().copied().enumerate() {
            let output_index = group_start
                .checked_add(position)
                .ok_or(Ternary5Error::InvalidLength)?;
            if output_index < value_count {
                output[output_index] = value;
            } else if value != 0 {
                return Err(Ternary5Error::InvalidPadding);
            }
        }
    }

    Ok(())
}

/// Multiplica una matriz de pesos TERNARY5 por un vector f32.
///
/// Los pesos se almacenan por filas, con cada fila rellenada por separado
/// hasta un múltiplo de cinco valores. El resultado de cada fila se multiplica
/// por su escala correspondiente. Todo el trabajo usa buffers del llamador:
/// no se expande la matriz completa ni se realizan asignaciones internas.
///
/// Formas:
/// - packed_weights: rows * ceil(columns / 5) bytes
/// - activations: columns valores
/// - scales: rows valores
/// - output: rows valores
pub fn ternary5_matvec_f32(
    packed_weights: &[u8],
    rows: usize,
    columns: usize,
    activations: &[f32],
    scales: &[f32],
    output: &mut [f32],
) -> Result<(), Ternary5Error> {
    if rows == 0 || columns == 0 {
        return Err(Ternary5Error::InvalidLength);
    }
    if activations.len() != columns || scales.len() != rows || output.len() != rows {
        return Err(Ternary5Error::InvalidLength);
    }

    let groups_per_row =
        ternary5_encoded_len(columns).ok_or(Ternary5Error::InvalidLength)?;
    let expected_bytes = rows
        .checked_mul(groups_per_row)
        .ok_or(Ternary5Error::InvalidLength)?;
    if packed_weights.len() != expected_bytes {
        return Err(Ternary5Error::InvalidLength);
    }

    for (row_index, output_value) in output.iter_mut().enumerate() {
        let row_start = row_index
            .checked_mul(groups_per_row)
            .ok_or(Ternary5Error::InvalidLength)?;
        let mut sum = 0.0_f32;

        for group_index in 0..groups_per_row {
            let code_index = row_start
                .checked_add(group_index)
                .ok_or(Ternary5Error::InvalidLength)?;
            let code = packed_weights[code_index];
            let decoded = TERNARY5_DECODE_TABLE
                .get(usize::from(code))
                .ok_or(Ternary5Error::InvalidCode)?;
            let column_start = group_index
                .checked_mul(5)
                .ok_or(Ternary5Error::InvalidLength)?;

            for (position, weight) in decoded.iter().copied().enumerate() {
                let column = column_start
                    .checked_add(position)
                    .ok_or(Ternary5Error::InvalidLength)?;
                if column < columns {
                    match weight {
                        -1 => sum -= activations[column],
                        0 => {}
                        1 => sum += activations[column],
                        _ => return Err(Ternary5Error::InvalidCode),
                    }
                } else if weight != 0 {
                    return Err(Ternary5Error::InvalidPadding);
                }
            }
        }

        *output_value = sum * scales[row_index];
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

    #[test]
    fn ternary_matvec_matches_hand_calculated_result() {
        let weights = [
            -1_i8, 0, 1, 0, -1,
            1_i8, 1, 0, -1, 0,
        ];
        let mut packed = [0_u8; 2];
        encode_ternary5(&weights[..5], &mut packed[..1]).expect("encode row one");
        encode_ternary5(&weights[5..], &mut packed[1..]).expect("encode row two");

        let activations = [1.0_f32, 2.0, 3.0, 4.0, 5.0];
        let scales = [0.5_f32, 2.0];
        let mut output = [0.0_f32; 2];

        ternary5_matvec_f32(
            &packed,
            2,
            5,
            &activations,
            &scales,
            &mut output,
        )
        .expect("matvec");

        assert_eq!(output, [-1.5, -2.0]);
    }

    #[test]
    fn ternary_matvec_handles_partial_rows() {
        let weights = [-1_i8, 1, 0, 1, -1, 0];
        let mut packed = [0_u8; 2];
        encode_ternary5(&weights[..3], &mut packed[..1]).expect("encode row one");
        encode_ternary5(&weights[3..], &mut packed[1..]).expect("encode row two");

        let activations = [2.0_f32, 3.0, 5.0];
        let scales = [1.0_f32, 0.5];
        let mut output = [0.0_f32; 2];

        ternary5_matvec_f32(
            &packed,
            2,
            3,
            &activations,
            &scales,
            &mut output,
        )
        .expect("matvec");

        assert_eq!(output, [1.0, 1.0]);
    }

    #[test]
    fn ternary_matvec_rejects_invalid_shapes() {
        assert_eq!(
            ternary5_matvec_f32(&[], 0, 4, &[1.0; 4], &[], &mut []),
            Err(Ternary5Error::InvalidLength)
        );
    }
}
