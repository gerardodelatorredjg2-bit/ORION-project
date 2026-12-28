//! Kernels matemáticos CPU del runtime ORION.
//!
//! Estos kernels son referencias escalares seguras. Las futuras rutas SIMD deben
//! conservar la misma semántica y pasar las mismas pruebas de equivalencia.

#![forbid(unsafe_code)]

use orx_format::codec::{decode_ternary5_group, ternary5_encoded_len, Ternary5Error};

/// Multiplica una matriz de pesos TERNARY5 por un vector f32.
///
/// Los pesos se almacenan como un flujo row-major continuo. Los grupos de cinco
/// valores pueden cruzar un límite entre filas; no se inserta padding entre
/// filas. Solo se permite padding neutro al final del tensor completo.
///
/// Formas:
/// - packed_weights: ceil(rows * columns / 5) bytes.
/// - activations: columns valores f32.
/// - scales: rows valores f32.
/// - output: rows valores f32.
///
/// La matriz nunca se expande a i8 o f32 y esta función no reserva memoria.
/// Los buffers y las escalas pertenecen al llamador.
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

    let total_weights = rows
        .checked_mul(columns)
        .ok_or(Ternary5Error::InvalidLength)?;
    let expected_bytes = ternary5_encoded_len(total_weights).ok_or(Ternary5Error::InvalidLength)?;
    if packed_weights.len() != expected_bytes {
        return Err(Ternary5Error::InvalidLength);
    }

    // Valida una sola vez el padding final del tensor, no los límites de fila.
    let trailing_weights = total_weights % 5;
    if trailing_weights != 0 {
        let last_code = *packed_weights.last().ok_or(Ternary5Error::InvalidLength)?;
        let decoded = decode_ternary5_group(last_code)?;
        if decoded[trailing_weights..]
            .iter()
            .any(|weight| *weight != 0)
        {
            return Err(Ternary5Error::InvalidPadding);
        }
    }

    for (row_index, output_value) in output.iter_mut().enumerate() {
        let row_start = row_index
            .checked_mul(columns)
            .ok_or(Ternary5Error::InvalidLength)?;
        let mut group_index = row_start / 5;
        let mut group_position = row_start % 5;
        let mut remaining_columns = columns;
        let mut sum = 0.0_f32;

        // Un grupo puede contener pesos de dos filas contiguas. El primer grupo
        // empieza en group_position; los siguientes empiezan en la posición cero.
        while remaining_columns > 0 {
            let packed_code = *packed_weights
                .get(group_index)
                .ok_or(Ternary5Error::InvalidLength)?;
            let decoded = decode_ternary5_group(packed_code)?;
            let consumed = (5 - group_position).min(remaining_columns);

            for &weight in decoded.iter().skip(group_position).take(consumed) {
                let activation_index = columns - remaining_columns;
                match weight {
                    -1 => sum -= activations[activation_index],
                    0 => {}
                    1 => sum += activations[activation_index],
                    _ => return Err(Ternary5Error::InvalidCode),
                }
                remaining_columns -= 1;
            }

            if remaining_columns > 0 {
                group_index = group_index
                    .checked_add(1)
                    .ok_or(Ternary5Error::InvalidLength)?;
                group_position = 0;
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
        encode_ternary5(&weights, &mut packed).expect("encode flat matrix");

        let activations = [1.0_f32, 2.0, 3.0, 4.0, 5.0];
        let scales = [0.5_f32, 2.0];
        let mut output = [0.0_f32; 2];

        ternary5_matvec_f32(&packed, 2, 5, &activations, &scales, &mut output).expect("matvec");

        assert_eq!(output, [-1.5, -2.0]);
    }

    #[test]
    fn ternary_matvec_handles_rows_that_share_a_packed_group() {
        let weights = [-1_i8, 1, 0, 1, -1, 0];
        let mut packed = [0_u8; 2];
        encode_ternary5(&weights, &mut packed).expect("encode flat matrix");

        let activations = [2.0_f32, 3.0, 5.0];
        let scales = [1.0_f32, 0.5];
        let mut output = [0.0_f32; 2];

        ternary5_matvec_f32(&packed, 2, 3, &activations, &scales, &mut output).expect("matvec");

        assert_eq!(output, [1.0, -0.5]);
    }

    #[test]
    fn small_matrix_shapes_match_i8_reference_across_group_offsets() {
        for rows in 1..=4 {
            for columns in 1..=8 {
                let total_weights = rows * columns;
                let weights: Vec<i8> = (0..total_weights)
                    .map(|index| match index % 3 {
                        0 => -1,
                        1 => 0,
                        _ => 1,
                    })
                    .collect();
                let packed_len =
                    ternary5_encoded_len(total_weights).expect("packed length");
                let mut packed = vec![0_u8; packed_len];
                encode_ternary5(&weights, &mut packed).expect("encode matrix");

                let activations: Vec<f32> =
                    (0..columns).map(|column| column as f32 + 0.5).collect();
                let scales: Vec<f32> =
                    (0..rows).map(|row| row as f32 * 0.25 + 1.0).collect();
                let mut actual = vec![0.0_f32; rows];
                let mut expected = vec![0.0_f32; rows];

                ternary5_matvec_f32(
                    &packed,
                    rows,
                    columns,
                    &activations,
                    &scales,
                    &mut actual,
                )
                .expect("packed matvec");

                for (row, (expected_value, &scale)) in
                    expected.iter_mut().zip(&scales).enumerate()
                {
                    let start = row * columns;
                    let end = start + columns;
                    let sum = weights[start..end]
                        .iter()
                        .zip(&activations)
                        .fold(0.0_f32, |acc, (&weight, &activation)| {
                            acc + f32::from(weight) * activation
                        });
                    *expected_value = sum * scale;
                }

                for (actual_value, expected_value) in actual.iter().zip(&expected) {
                    assert!((actual_value - expected_value).abs() < 1.0e-5);
                }
            }
        }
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
    fn ternary_matvec_rejects_non_neutral_tensor_padding() {
        // total_weights=3, one packed byte; code 0 decodes to five -1 weights.
        assert_eq!(
            ternary5_matvec_f32(&[0], 1, 3, &[1.0; 3], &[1.0], &mut [0.0]),
            Err(Ternary5Error::InvalidPadding)
        );
    }
}
