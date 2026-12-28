//! Kernels matemáticos CPU del runtime ORION.
//!
//! Estos kernels son referencias escalares seguras. Las futuras rutas SIMD deben
//! conservar la misma semántica y pasar las mismas pruebas de equivalencia.

#![forbid(unsafe_code)]

use orx_format::codec::{decode_ternary5_group, ternary5_encoded_len, Ternary5Error};

/// Multiplica una matriz de pesos TERNARY5 por un vector f32.
///
/// Los pesos se almacenan por filas y cada fila se rellena por separado hasta
/// un múltiplo de cinco valores. El resultado de cada fila se multiplica por
/// su escala. La matriz nunca se expande a i8 o f32 y esta función no reserva
/// memoria.
///
/// Formas:
/// - `packed_weights`: `rows * ceil(columns / 5)` bytes.
/// - `activations`: `columns` valores f32.
/// - `scales`: `rows` valores f32.
/// - `output`: `rows` valores f32.
///
/// Los pesos rellenados que queden fuera de `columns` deben ser cero.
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
            let decoded = decode_ternary5_group(packed_weights[code_index])?;
            let column_start = group_index
                .checked_mul(5)
                .ok_or(Ternary5Error::InvalidLength)?;

            for (position, weight) in decoded.into_iter().enumerate() {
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
    use orx_format::codec::encode_ternary5;

    #[test]
    fn ternary_matvec_matches_hand_calculated_result() {
        let weights = [-1_i8, 0, 1, 0, -1, 1_i8, 1, 0, -1, 0];
        let mut packed = [0_u8; 2];
        encode_ternary5(&weights[..5], &mut packed[..1]).expect("encode row one");
        encode_ternary5(&weights[5..], &mut packed[1..]).expect("encode row two");

        let activations = [1.0_f32, 2.0, 3.0, 4.0, 5.0];
        let scales = [0.5_f32, 2.0];
        let mut output = [0.0_f32; 2];

        ternary5_matvec_f32(&packed, 2, 5, &activations, &scales, &mut output)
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

        ternary5_matvec_f32(&packed, 2, 3, &activations, &scales, &mut output)
            .expect("matvec");

        assert_eq!(output, [1.0, -0.5]);
    }

    #[test]
    fn ternary_matvec_rejects_invalid_shapes() {
        assert_eq!(
            ternary5_matvec_f32(&[], 0, 4, &[1.0; 4], &[], &mut []),
            Err(Ternary5Error::InvalidLength)
        );
        assert_eq!(
            ternary5_matvec_f32(&[0], 1, 5, &[1.0; 4], &[1.0], &mut [0.0]),
            Err(Ternary5Error::InvalidLength)
        );
        assert_eq!(
            ternary5_matvec_f32(&[], 1, 5, &[1.0; 5], &[1.0], &mut [0.0]),
            Err(Ternary5Error::InvalidLength)
        );
    }

    #[test]
    fn ternary_matvec_rejects_reserved_codes() {
        assert_eq!(
            ternary5_matvec_f32(&[243], 1, 5, &[1.0; 5], &[1.0], &mut [0.0]),
            Err(Ternary5Error::InvalidCode)
        );
    }

    #[test]
    fn ternary_matvec_rejects_non_neutral_row_padding() {
        // columns=3, one packed byte; code 0 decodes to five -1 weights.
        assert_eq!(
            ternary5_matvec_f32(&[0], 1, 3, &[1.0; 3], &[1.0], &mut [0.0]),
            Err(Ternary5Error::InvalidPadding)
        );
    }
}
