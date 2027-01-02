//! Kernels matemáticos CPU del runtime ORION.
//!
//! Estos kernels son referencias escalares seguras, con prototipos SIMD explícitos
//! que deben conservar la misma semántica y pasar las mismas pruebas de equivalencia.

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
/// Vista inmutable de una matriz TERNARY5 cuyo contenido y padding ya se validaron.
///
/// La vista conserva los bytes packed originales; no reserva ni expande los
/// pesos. Construirla cuesta un recorrido completo del tensor, pero después
/// puede reutilizarse para cada token sin volver a validar todos los códigos.
#[derive(Debug, Clone, Copy)]
pub struct ValidatedTernary5Matrix<'a> {
    packed_weights: &'a [u8],
    rows: usize,
    columns: usize,
    row_scales: &'a [f32],
}

impl<'a> ValidatedTernary5Matrix<'a> {
    /// Valida formas, escalas, códigos reservados y padding final una sola vez.
    pub fn new(
        packed_weights: &'a [u8],
        rows: usize,
        columns: usize,
        row_scales: &'a [f32],
    ) -> Result<Self, Ternary5Error> {
        if rows == 0 || columns == 0 || row_scales.len() != rows {
            return Err(Ternary5Error::InvalidLength);
        }
        if row_scales.iter().any(|scale| !scale.is_finite()) {
            return Err(Ternary5Error::InvalidValue);
        }

        let total_weights = rows
            .checked_mul(columns)
            .ok_or(Ternary5Error::InvalidLength)?;
        let expected_bytes =
            ternary5_encoded_len(total_weights).ok_or(Ternary5Error::InvalidLength)?;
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

        // Valida todos los códigos antes de exponer la vista reutilizable.
        for &packed_code in packed_weights {
            decode_ternary5_group(packed_code)?;
        }

        Ok(Self {
            packed_weights,
            rows,
            columns,
            row_scales,
        })
    }

    /// Ejecuta una proyección con el kernel packed escalar predeterminado.
    pub fn matvec(&self, activations: &[f32], output: &mut [f32]) -> Result<(), Ternary5Error> {
        ternary5_matvec_f32_validated(
            self.packed_weights,
            self.rows,
            self.columns,
            activations,
            self.row_scales,
            output,
        )
    }

    /// Ejecuta el prototipo AVX2/NEON solo para benchmarks y comparaciones.
    pub fn matvec_simd_experimental(
        &self,
        activations: &[f32],
        output: &mut [f32],
    ) -> Result<(), Ternary5Error> {
        ternary5_matvec_f32_simd_experimental(
            self.packed_weights,
            self.rows,
            self.columns,
            activations,
            self.row_scales,
            output,
        )
    }

    /// Número de filas de salida.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Número de columnas de entrada.
    pub fn columns(&self) -> usize {
        self.columns
    }
}

/// Multiplica una matriz TERNARY5 por un vector F32 validando primero el tensor.
///
/// Para reutilizar el mismo peso en muchas iteraciones, construye una
/// [ValidatedTernary5Matrix] y llama repetidamente a `matvec`.
pub fn ternary5_matvec_f32(
    packed_weights: &[u8],
    rows: usize,
    columns: usize,
    activations: &[f32],
    scales: &[f32],
    output: &mut [f32],
) -> Result<(), Ternary5Error> {
    if activations.len() != columns || output.len() != rows {
        return Err(Ternary5Error::InvalidLength);
    }
    ValidatedTernary5Matrix::new(packed_weights, rows, columns, scales)?.matvec(activations, output)
}

const TERNARY5_SIMD_TILE_WEIGHTS: usize = 256;

/// Camino packed escalar anterior: decodifica cada grupo TERNARY5 una vez y
/// consume directamente sus valores. Se conserva como camino predeterminado
/// hasta que una ruta SIMD demuestre mejorar el throughput real.
fn ternary5_row_dot_scalar(
    packed_weights: &[u8],
    row_start: usize,
    columns: usize,
    activations: &[f32],
) -> Result<f32, Ternary5Error> {
    let mut row_offset = 0_usize;
    let mut sum = 0.0_f32;

    while row_offset < columns {
        let flat_index = row_start
            .checked_add(row_offset)
            .ok_or(Ternary5Error::InvalidLength)?;
        let group_index = flat_index / 5;
        let group_offset = flat_index % 5;
        let packed_code = *packed_weights
            .get(group_index)
            .ok_or(Ternary5Error::InvalidLength)?;
        let decoded = decode_ternary5_group(packed_code)?;
        let take = (5 - group_offset).min(columns - row_offset);
        let activation_end = row_offset
            .checked_add(take)
            .ok_or(Ternary5Error::InvalidLength)?;

        for (&weight, &activation) in decoded[group_offset..group_offset + take]
            .iter()
            .zip(&activations[row_offset..activation_end])
        {
            sum += f32::from(weight) * activation;
        }
        row_offset = activation_end;
    }

    Ok(sum)
}

/// Prototipo experimental: decodifica tiles pequeños y delega el producto
/// punto a AVX2/NEON. Las medidas actuales son inferiores al packed escalar,
/// por lo que este camino no se usa por defecto en inferencia.
fn ternary5_row_dot_simd_experimental(
    packed_weights: &[u8],
    row_start: usize,
    columns: usize,
    activations: &[f32],
) -> Result<f32, Ternary5Error> {
    let mut decoded_tile = [0_i8; TERNARY5_SIMD_TILE_WEIGHTS];
    let mut row_offset = 0_usize;
    let mut sum = 0.0_f32;

    while row_offset < columns {
        let tile_len = (columns - row_offset).min(TERNARY5_SIMD_TILE_WEIGHTS);
        let mut decoded_offset = 0_usize;

        while decoded_offset < tile_len {
            let flat_index = row_start
                .checked_add(row_offset)
                .and_then(|value| value.checked_add(decoded_offset))
                .ok_or(Ternary5Error::InvalidLength)?;
            let group_index = flat_index / 5;
            let group_offset = flat_index % 5;
            let packed_code = *packed_weights
                .get(group_index)
                .ok_or(Ternary5Error::InvalidLength)?;
            let decoded = decode_ternary5_group(packed_code)?;
            let take = (5 - group_offset).min(tile_len - decoded_offset);

            decoded_tile[decoded_offset..decoded_offset + take]
                .copy_from_slice(&decoded[group_offset..group_offset + take]);
            decoded_offset += take;
        }

        let activation_end = row_offset
            .checked_add(tile_len)
            .ok_or(Ternary5Error::InvalidLength)?;
        sum += crate::simd::ternary_dot_f32_experimental(
            &decoded_tile[..tile_len],
            &activations[row_offset..activation_end],
        );
        row_offset = activation_end;
    }

    Ok(sum)
}

fn ternary5_matvec_f32_validated_with<F>(
    packed_weights: &[u8],
    rows: usize,
    columns: usize,
    activations: &[f32],
    scales: &[f32],
    output: &mut [f32],
    row_dot: F,
) -> Result<(), Ternary5Error>
where
    F: Fn(&[u8], usize, usize, &[f32]) -> Result<f32, Ternary5Error>,
{
    if rows == 0 || columns == 0 {
        return Err(Ternary5Error::InvalidLength);
    }
    if activations.len() != columns || scales.len() != rows || output.len() != rows {
        return Err(Ternary5Error::InvalidLength);
    }
    let total_weights = rows
        .checked_mul(columns)
        .ok_or(Ternary5Error::InvalidLength)?;
    if packed_weights.len()
        != ternary5_encoded_len(total_weights).ok_or(Ternary5Error::InvalidLength)?
    {
        return Err(Ternary5Error::InvalidLength);
    }
    if activations.iter().any(|value| !value.is_finite())
        || scales.iter().any(|value| !value.is_finite())
    {
        return Err(Ternary5Error::InvalidValue);
    }

    for (row_index, output_value) in output.iter_mut().enumerate() {
        let row_start = row_index
            .checked_mul(columns)
            .ok_or(Ternary5Error::InvalidLength)?;
        let sum = row_dot(packed_weights, row_start, columns, activations)?;
        let scaled = sum * scales[row_index];
        if !scaled.is_finite() {
            return Err(Ternary5Error::InvalidValue);
        }
        *output_value = scaled;
    }
    Ok(())
}

/// Matvec de inferencia con pesos ORX ya validados durante la carga.
///
/// Mantiene el kernel packed escalar hasta que un prototipo vectorizado supere
/// esta línea base en las dimensiones y CPUs objetivo.
pub(crate) fn ternary5_matvec_f32_validated(
    packed_weights: &[u8],
    rows: usize,
    columns: usize,
    activations: &[f32],
    scales: &[f32],
    output: &mut [f32],
) -> Result<(), Ternary5Error> {
    ternary5_matvec_f32_validated_with(
        packed_weights,
        rows,
        columns,
        activations,
        scales,
        output,
        ternary5_row_dot_scalar,
    )
}

/// Ruta SIMD experimental para medir frente al camino packed escalar.
///
/// No debe seleccionarse para inferencia de producción hasta demostrar una
/// mejora repetible en hardware físico; actualmente el benchmark CI muestra
/// una ligera regresión frente al kernel packed escalar.
pub fn ternary5_matvec_f32_simd_experimental(
    packed_weights: &[u8],
    rows: usize,
    columns: usize,
    activations: &[f32],
    scales: &[f32],
    output: &mut [f32],
) -> Result<(), Ternary5Error> {
    ternary5_matvec_f32_validated_with(
        packed_weights,
        rows,
        columns,
        activations,
        scales,
        output,
        ternary5_row_dot_simd_experimental,
    )
}

const TERNARY2_SIMD_TILE_WEIGHTS: usize = 256;

/// Experimental 2-bit ternary sidecar, used only to evaluate a SIMD-friendly
/// representation. It is not an ORX format and is never created by the loader.
///
/// Values are packed four per byte: 00=0, 01=+1, 10=-1, 11=reserved.
/// It uses 25% more bytes than TERNARY5, but remains four times smaller than i8.
#[derive(Debug, Clone, Copy)]
pub struct ValidatedTernary2MatrixExperimental<'a> {
    packed_weights: &'a [u8],
    rows: usize,
    columns: usize,
    row_scales: &'a [f32],
}

fn ternary2_packed_len(value_count: usize) -> Result<usize, Ternary5Error> {
    value_count
        .checked_add(3)
        .map(|value| value / 4)
        .ok_or(Ternary5Error::InvalidLength)
}

fn ternary2_code_at(packed: &[u8], index: usize) -> Result<u8, Ternary5Error> {
    let byte = *packed.get(index / 4).ok_or(Ternary5Error::InvalidLength)?;
    Ok((byte >> ((index % 4) * 2)) & 0b11)
}

fn ternary2_decode_code(code: u8) -> Result<i8, Ternary5Error> {
    match code {
        0b00 => Ok(0),
        0b01 => Ok(1),
        0b10 => Ok(-1),
        _ => Err(Ternary5Error::InvalidCode),
    }
}

impl<'a> ValidatedTernary2MatrixExperimental<'a> {
    /// Validates the experimental sidecar. No weights are expanded or allocated.
    pub fn new(
        packed_weights: &'a [u8],
        rows: usize,
        columns: usize,
        row_scales: &'a [f32],
    ) -> Result<Self, Ternary5Error> {
        if rows == 0 || columns == 0 || row_scales.len() != rows {
            return Err(Ternary5Error::InvalidLength);
        }
        if row_scales.iter().any(|scale| !scale.is_finite()) {
            return Err(Ternary5Error::InvalidValue);
        }
        let total = rows
            .checked_mul(columns)
            .ok_or(Ternary5Error::InvalidLength)?;
        if packed_weights.len() != ternary2_packed_len(total)? {
            return Err(Ternary5Error::InvalidLength);
        }

        for index in 0..total {
            ternary2_decode_code(ternary2_code_at(packed_weights, index)?)?;
        }
        // Unused high pairs in the last byte must be neutral zero padding.
        let padded_values = packed_weights
            .len()
            .checked_mul(4)
            .ok_or(Ternary5Error::InvalidLength)?;
        for index in total..padded_values {
            if ternary2_code_at(packed_weights, index)? != 0 {
                return Err(Ternary5Error::InvalidPadding);
            }
        }

        Ok(Self {
            packed_weights,
            rows,
            columns,
            row_scales,
        })
    }

    /// Experimental AVX2/NEON projection via a bounded 256-value stack tile.
    pub fn matvec_simd_experimental(
        &self,
        activations: &[f32],
        output: &mut [f32],
    ) -> Result<(), Ternary5Error> {
        if activations.len() != self.columns || output.len() != self.rows {
            return Err(Ternary5Error::InvalidLength);
        }
        if activations.iter().any(|value| !value.is_finite()) {
            return Err(Ternary5Error::InvalidValue);
        }

        let mut decoded_tile = [0_i8; TERNARY2_SIMD_TILE_WEIGHTS];
        for (row_index, output_value) in output.iter_mut().enumerate() {
            let row_start = row_index
                .checked_mul(self.columns)
                .ok_or(Ternary5Error::InvalidLength)?;
            let mut row_offset = 0_usize;
            let mut sum = 0.0_f32;
            while row_offset < self.columns {
                let tile_len = (self.columns - row_offset).min(TERNARY2_SIMD_TILE_WEIGHTS);
                for (tile_index, decoded_value) in
                    decoded_tile.iter_mut().enumerate().take(tile_len)
                {
                    let flat_index = row_start
                        .checked_add(row_offset)
                        .and_then(|value| value.checked_add(tile_index))
                        .ok_or(Ternary5Error::InvalidLength)?;
                    *decoded_value =
                        ternary2_decode_code(ternary2_code_at(self.packed_weights, flat_index)?)?;
                }
                let tile_end = row_offset
                    .checked_add(tile_len)
                    .ok_or(Ternary5Error::InvalidLength)?;
                sum += crate::simd::ternary_dot_f32_experimental(
                    &decoded_tile[..tile_len],
                    &activations[row_offset..tile_end],
                );
                row_offset = tile_end;
            }

            let scaled = sum * self.row_scales[row_index];
            if !scaled.is_finite() {
                return Err(Ternary5Error::InvalidValue);
            }
            *output_value = scaled;
        }
        Ok(())
    }

    /// Number of bytes occupied by this packed sidecar.
    pub fn packed_bytes(&self) -> usize {
        self.packed_weights.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use orx_format::codec::encode_ternary5;

    fn encode_ternary2_for_test(values: &[i8]) -> Vec<u8> {
        let mut packed = vec![0_u8; ternary2_packed_len(values.len()).expect("length")];
        for (index, &value) in values.iter().enumerate() {
            let code = match value {
                0 => 0b00,
                1 => 0b01,
                -1 => 0b10,
                _ => panic!("invalid ternary value"),
            };
            packed[index / 4] |= code << ((index % 4) * 2);
        }
        packed
    }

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
        for rows in 1..=12 {
            for columns in 1..=17 {
                let total_weights = rows * columns;
                let weights: Vec<i8> = (0..total_weights)
                    .map(|index| match index % 3 {
                        0 => -1,
                        1 => 0,
                        _ => 1,
                    })
                    .collect();
                let packed_len = ternary5_encoded_len(total_weights).expect("packed length");
                let mut packed = vec![0_u8; packed_len];
                encode_ternary5(&weights, &mut packed).expect("encode matrix");

                let activations: Vec<f32> =
                    (0..columns).map(|column| column as f32 + 0.5).collect();
                let scales: Vec<f32> = (0..rows).map(|row| row as f32 * 0.25 + 1.0).collect();
                let mut actual = vec![0.0_f32; rows];
                let mut expected = vec![0.0_f32; rows];

                ternary5_matvec_f32(&packed, rows, columns, &activations, &scales, &mut actual)
                    .expect("packed matvec");

                for (row, (expected_value, &scale)) in expected.iter_mut().zip(&scales).enumerate()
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
    fn ternary_matvec_matches_scalar_reference_for_long_rows_and_simd_tails() {
        for rows in [1_usize, 3, 7] {
            for columns in [7_usize, 8, 39, 40, 41, 127, 255, 256, 257, 513] {
                let total = rows * columns;
                let weights: Vec<i8> = (0..total)
                    .map(|index| match (index * 17 + index / 7) % 3 {
                        0 => -1,
                        1 => 0,
                        _ => 1,
                    })
                    .collect();
                let mut packed = vec![0_u8; ternary5_encoded_len(total).expect("packed length")];
                encode_ternary5(&weights, &mut packed).expect("encode");
                let activations: Vec<f32> = (0..columns)
                    .map(|index| (index as f32 % 29.0) * 0.0625 - 0.75)
                    .collect();
                let scales: Vec<f32> = (0..rows).map(|row| 0.25 + row as f32 * 0.125).collect();
                let mut actual = vec![0.0_f32; rows];

                ternary5_matvec_f32(&packed, rows, columns, &activations, &scales, &mut actual)
                    .expect("SIMD packed matvec");

                for row in 0..rows {
                    let start = row * columns;
                    let end = start + columns;
                    let expected_sum = weights[start..end]
                        .iter()
                        .zip(&activations)
                        .fold(0.0_f32, |sum, (&weight, &activation)| {
                            sum + f32::from(weight) * activation
                        });
                    let expected = expected_sum * scales[row];
                    let tolerance = 1.0e-4 * expected.abs().max(1.0);
                    assert!(
                        (actual[row] - expected).abs() <= tolerance,
                        "rows={rows}, columns={columns}, row={row}, actual={}, expected={expected}",
                        actual[row]
                    );
                }
            }
        }
    }

    #[test]
    fn validated_ternary5_view_keeps_scalar_default_and_experimental_simd_equivalent() {
        let rows = 3_usize;
        let columns = 257_usize;
        let total = rows * columns;
        let logical: Vec<i8> = (0..total)
            .map(|index| match (index * 19 + index / 11) % 3 {
                0 => -1,
                1 => 0,
                _ => 1,
            })
            .collect();
        let mut packed = vec![0_u8; ternary5_encoded_len(total).expect("packed length")];
        encode_ternary5(&logical, &mut packed).expect("encode");
        let scales = [0.5_f32, 0.75, 1.25];
        let view = ValidatedTernary5Matrix::new(&packed, rows, columns, &scales)
            .expect("validated matrix");
        assert_eq!(view.rows(), rows);
        assert_eq!(view.columns(), columns);

        for seed in 0..4 {
            let activations: Vec<f32> = (0..columns)
                .map(|index| ((index * 13 + seed * 7) % 47) as f32 * 0.03125 - 0.5)
                .collect();
            let mut actual = [0.0_f32; 3];
            let mut experimental = [0.0_f32; 3];
            view.matvec(&activations, &mut actual)
                .expect("validated scalar matvec");
            view.matvec_simd_experimental(&activations, &mut experimental)
                .expect("experimental SIMD matvec");

            for row in 0..rows {
                let start = row * columns;
                let end = start + columns;
                let expected_sum = logical[start..end]
                    .iter()
                    .zip(&activations)
                    .fold(0.0_f32, |sum, (&weight, &activation)| {
                        sum + f32::from(weight) * activation
                    });
                let expected = expected_sum * scales[row];
                let tolerance = 1.0e-4 * expected.abs().max(1.0);
                assert!(
                    (actual[row] - expected).abs() <= tolerance,
                    "scalar seed={seed}, row={row}, actual={}, expected={expected}",
                    actual[row]
                );
                assert!(
                    (experimental[row] - expected).abs() <= tolerance,
                    "SIMD seed={seed}, row={row}, actual={}, expected={expected}",
                    experimental[row]
                );
            }
        }
    }

    #[test]
    fn ternary2_experimental_matrix_matches_scalar_for_shared_groups_and_tails() {
        for rows in [1_usize, 3, 7] {
            for columns in [1_usize, 7, 8, 31, 32, 33, 257, 513] {
                let total = rows * columns;
                let logical: Vec<i8> = (0..total)
                    .map(|index| match (index * 17 + index / 9) % 3 {
                        0 => -1,
                        1 => 0,
                        _ => 1,
                    })
                    .collect();
                let packed = encode_ternary2_for_test(&logical);
                let scales: Vec<f32> = (0..rows).map(|row| 0.25 + row as f32 * 0.125).collect();
                let view =
                    ValidatedTernary2MatrixExperimental::new(&packed, rows, columns, &scales)
                        .expect("validated 2-bit sidecar");

                for seed in 0..3 {
                    let activations: Vec<f32> = (0..columns)
                        .map(|index| ((index * 13 + seed * 7) % 43) as f32 * 0.03125 - 0.5)
                        .collect();
                    let mut actual = vec![0.0_f32; rows];
                    view.matvec_simd_experimental(&activations, &mut actual)
                        .expect("2-bit SIMD matvec");

                    for row in 0..rows {
                        let start = row * columns;
                        let end = start + columns;
                        let sum = logical[start..end]
                            .iter()
                            .zip(&activations)
                            .fold(0.0_f32, |acc, (&weight, &activation)| {
                                acc + f32::from(weight) * activation
                            });
                        let expected = sum * scales[row];
                        let tolerance = 1.0e-4 * expected.abs().max(1.0);
                        assert!(
                            (actual[row] - expected).abs() <= tolerance,
                            "rows={rows}, columns={columns}, row={row}, actual={}, expected={expected}",
                            actual[row]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn ternary2_experimental_matrix_rejects_nonfinite_values_and_wrong_shapes() {
        let packed = encode_ternary2_for_test(&[0, 1, -1]);
        assert!(matches!(
            ValidatedTernary2MatrixExperimental::new(&packed, 1, 3, &[f32::NAN]),
            Err(Ternary5Error::InvalidValue)
        ));
        assert!(matches!(
            ValidatedTernary2MatrixExperimental::new(&packed, 1, 3, &[f32::INFINITY]),
            Err(Ternary5Error::InvalidValue)
        ));

        let view =
            ValidatedTernary2MatrixExperimental::new(&packed, 1, 3, &[1.0])
                .expect("valid experimental sidecar");
        let mut output = [42.0_f32];
        assert!(matches!(
            view.matvec_simd_experimental(&[0.5, f32::NAN, 0.25], &mut output),
            Err(Ternary5Error::InvalidValue)
        ));
        assert_eq!(output, [42.0]);
        assert!(matches!(
            view.matvec_simd_experimental(&[0.5, 0.25], &mut output),
            Err(Ternary5Error::InvalidLength)
        ));
        assert_eq!(output, [42.0]);
        assert!(matches!(
            view.matvec_simd_experimental(&[0.5, 0.25, 0.75], &mut []),
            Err(Ternary5Error::InvalidLength)
        ));
    }

    #[test]
    fn ternary2_experimental_matrix_rejects_reserved_codes_and_nonzero_padding() {
        assert!(matches!(
            ValidatedTernary2MatrixExperimental::new(&[0b11], 1, 1, &[1.0]),
            Err(Ternary5Error::InvalidCode)
        ));
        assert!(matches!(
            ValidatedTernary2MatrixExperimental::new(&[0b0000_0100], 1, 1, &[1.0]),
            Err(Ternary5Error::InvalidPadding)
        ));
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
    fn ternary_matvec_validates_all_codes_before_writing_output() {
        let mut output = [17.0_f32, 19.0];
        assert_eq!(
            ternary5_matvec_f32(&[0, 243], 2, 5, &[1.0; 5], &[1.0; 2], &mut output),
            Err(Ternary5Error::InvalidCode)
        );
        assert_eq!(output, [17.0, 19.0]);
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
