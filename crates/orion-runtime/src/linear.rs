//! Kernel CPU de proyección lineal densa para ORION.
//!
//! Los pesos se almacenan row-major como [rows, columns]. La función usa
//! acumulación f64 para obtener una referencia numéricamente estable y escribe
//! el resultado en un slice del llamador. No reserva memoria ni usa unsafe.

#![forbid(unsafe_code)]

use crate::kernels::{ternary5_matvec_f32, ternary5_matvec_f32_validated};
use orx_format::codec::{decode_ternary5_group, ternary5_encoded_len, Ternary5Error};

/// Matriz de pesos prestada para una proyección lineal.
///
/// F32 usa una matriz row-major explícita. TERNARY5 conserva el flujo compacto
/// y una escala F32 por fila, sin expandir el tensor durante la inferencia.
#[derive(Debug, Clone, Copy)]
pub enum MatrixWeights<'a> {
    /// Pesos F32 row-major.
    F32(&'a [f32]),
    /// Pesos TERNARY5 row-major y escala aprendida por cada fila.
    Ternary5 {
        /// Flujo packed de ceil(rows * columns / 5) bytes.
        packed: &'a [u8],
        /// Un factor F32 por fila de salida.
        row_scales: &'a [f32],
    },
}

/// Errores de forma y estabilidad numérica de las proyecciones lineales.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinearError {
    /// La matriz, el vector, el bias o la salida tienen dimensiones incompatibles.
    InvalidLength,
    /// Pesos, activaciones o bias contienen NaN o infinito.
    NonFiniteInput,
    /// El resultado no puede representarse como un f32 finito.
    NumericOverflow,
    /// El flujo TERNARY5 contiene un código reservado o padding no neutro.
    Ternary5(Ternary5Error),
}

impl core::fmt::Display for LinearError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for LinearError {}

/// Calcula una proyección densa row-major: output = weights × activations.
///
/// `weights` debe contener exactamente `rows * columns` valores en orden
/// row-major; cada fila produce un elemento de salida. La acumulación se hace
/// en f64 y el resultado se convierte a f32. No crea buffers temporales ni
/// realiza asignaciones.
///
/// Si se detecta un resultado fuera del rango f32, las filas anteriores pueden
/// haber sido escritas. Las dimensiones y los valores de entrada se validan
/// antes de comenzar a modificar `output`.
pub fn dense_matvec_f32(
    weights: &[f32],
    rows: usize,
    columns: usize,
    activations: &[f32],
    output: &mut [f32],
) -> Result<(), LinearError> {
    dense_matvec_impl(weights, rows, columns, activations, None, output)
}

/// Calcula una proyección densa con bias: output = weights × activations + bias.
///
/// El bias contiene un valor por fila. Se aplican las mismas reglas de layout,
/// validación, precisión y memoria que en [dense_matvec_f32].
pub fn dense_matvec_f32_with_bias(
    weights: &[f32],
    rows: usize,
    columns: usize,
    activations: &[f32],
    bias: &[f32],
    output: &mut [f32],
) -> Result<(), LinearError> {
    dense_matvec_impl(weights, rows, columns, activations, Some(bias), output)
}


/// Valida una matriz sin expandir sus pesos empaquetados.
///
/// Se ejecuta al construir el modelo, no por token. Comprueba también que el
/// último grupo TERNARY5 use solo padding neutro.
pub fn validate_matrix_weights(
    weights: MatrixWeights<'_>,
    rows: usize,
    columns: usize,
) -> Result<(), LinearError> {
    if rows == 0 || columns == 0 {
        return Err(LinearError::InvalidLength);
    }
    let elements = rows
        .checked_mul(columns)
        .ok_or(LinearError::InvalidLength)?;

    match weights {
        MatrixWeights::F32(values) => {
            if values.len() != elements {
                return Err(LinearError::InvalidLength);
            }
            if values.iter().any(|value| !value.is_finite()) {
                return Err(LinearError::NonFiniteInput);
            }
        }
        MatrixWeights::Ternary5 {
            packed,
            row_scales,
        } => {
            let expected = ternary5_encoded_len(elements).ok_or(LinearError::InvalidLength)?;
            if packed.len() != expected || row_scales.len() != rows {
                return Err(LinearError::InvalidLength);
            }
            if row_scales.iter().any(|scale| !scale.is_finite()) {
                return Err(LinearError::NonFiniteInput);
            }
            for &code in packed {
                decode_ternary5_group(code).map_err(LinearError::Ternary5)?;
            }
            let trailing = elements % 5;
            if trailing != 0 {
                let decoded = decode_ternary5_group(
                    *packed.last().ok_or(LinearError::InvalidLength)?,
                )
                .map_err(LinearError::Ternary5)?;
                if decoded[trailing..].iter().any(|value| *value != 0) {
                    return Err(LinearError::Ternary5(Ternary5Error::InvalidPadding));
                }
            }
        }
    }
    Ok(())
}

/// Proyección lineal que acepta F32 o TERNARY5 sin expandir matrices packed.
pub fn matrix_matvec_f32(
    weights: MatrixWeights<'_>,
    rows: usize,
    columns: usize,
    activations: &[f32],
    output: &mut [f32],
) -> Result<(), LinearError> {
    validate_matrix_weights(weights, rows, columns)?;
    matrix_matvec_f32_validated(weights, rows, columns, activations, output)
}

/// Variante para matrices cuya forma, finitud, códigos y padding ya se validaron
/// al cargar el modelo. Evita recorrer otra vez el almacenamiento de pesos por token.
pub(crate) fn matrix_matvec_f32_validated(
    weights: MatrixWeights<'_>,
    rows: usize,
    columns: usize,
    activations: &[f32],
    output: &mut [f32],
) -> Result<(), LinearError> {
    if rows == 0 || columns == 0 || activations.len() != columns || output.len() != rows {
        return Err(LinearError::InvalidLength);
    }
    if activations.iter().any(|value| !value.is_finite()) {
        return Err(LinearError::NonFiniteInput);
    }
    match weights {
        MatrixWeights::F32(values) => dense_matvec_f32(values, rows, columns, activations, output),
        MatrixWeights::Ternary5 {
            packed,
            row_scales,
        } => {
            if row_scales.len() != rows
                || row_scales.iter().any(|value| !value.is_finite())
            {
                return Err(LinearError::NonFiniteInput);
            }
            ternary5_matvec_f32_validated(
                packed,
                rows,
                columns,
                activations,
                row_scales,
                output,
            )
            .map_err(LinearError::Ternary5)?;
            if output.iter().any(|value| !value.is_finite()) {
                return Err(LinearError::NumericOverflow);
            }
            Ok(())
        }
    }
}

fn dense_matvec_impl(
    weights: &[f32],
    rows: usize,
    columns: usize,
    activations: &[f32],
    bias: Option<&[f32]>,
    output: &mut [f32],
) -> Result<(), LinearError> {
    if rows == 0 || columns == 0 {
        return Err(LinearError::InvalidLength);
    }
    let expected_weights = rows
        .checked_mul(columns)
        .ok_or(LinearError::InvalidLength)?;
    if weights.len() != expected_weights
        || activations.len() != columns
        || output.len() != rows
        || bias.is_some_and(|values| values.len() != rows)
    {
        return Err(LinearError::InvalidLength);
    }

    if weights.iter().any(|value| !value.is_finite())
        || activations.iter().any(|value| !value.is_finite())
        || bias.is_some_and(|values| values.iter().any(|value| !value.is_finite()))
    {
        return Err(LinearError::NonFiniteInput);
    }

    let maximum = f64::from(f32::MAX);
    for (row, output_value) in output.iter_mut().enumerate() {
        let row_start = row * columns;
        let row_end = row_start + columns;
        let mut sum = bias.map_or(0.0_f64, |values| f64::from(values[row]));

        for (&weight, &activation) in weights[row_start..row_end].iter().zip(activations) {
            sum += f64::from(weight) * f64::from(activation);
        }

        if !sum.is_finite() || sum > maximum || sum < -maximum {
            return Err(LinearError::NumericOverflow);
        }
        *output_value = sum as f32;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;


    #[test]
    fn ternary5_matrix_matches_hand_calculated_projection_without_expansion() {
        use orx_format::codec::encode_ternary5;

        let logical = [-1_i8, 0, 1, 0, -1, 1, 1, 0, -1, 0];
        let mut packed = [0_u8; 2];
        encode_ternary5(&logical, &mut packed).expect("encode");
        let scales = [0.5_f32, 2.0];
        let activations = [1.0_f32, 2.0, 3.0, 4.0, 5.0];
        let mut output = [0.0_f32; 2];

        validate_matrix_weights(
            MatrixWeights::Ternary5 {
                packed: &packed,
                row_scales: &scales,
            },
            2,
            5,
        )
        .expect("valid packed matrix");
        matrix_matvec_f32(
            MatrixWeights::Ternary5 {
                packed: &packed,
                row_scales: &scales,
            },
            2,
            5,
            &activations,
            &mut output,
        )
        .expect("ternary matvec");

        assert_eq!(output, [-1.5, -2.0]);
    }

    #[test]
    fn ternary5_matrix_rejects_reserved_codes_padding_and_non_finite_scales() {
        assert_eq!(
            validate_matrix_weights(
                MatrixWeights::Ternary5 {
                    packed: &[243],
                    row_scales: &[1.0],
                },
                1,
                5,
            ),
            Err(LinearError::Ternary5(Ternary5Error::InvalidCode))
        );
        assert_eq!(
            validate_matrix_weights(
                MatrixWeights::Ternary5 {
                    packed: &[242],
                    row_scales: &[1.0],
                },
                1,
                1,
            ),
            Err(LinearError::Ternary5(Ternary5Error::InvalidPadding))
        );
        assert_eq!(
            validate_matrix_weights(
                MatrixWeights::Ternary5 {
                    packed: &[0],
                    row_scales: &[f32::NAN],
                },
                1,
                5,
            ),
            Err(LinearError::NonFiniteInput)
        );
    }

    #[test]
    fn dense_matvec_matches_row_major_reference() {
        let weights = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let activations = [1.0_f32, 0.5, -1.0];
        let mut output = [0.0_f32; 2];

        dense_matvec_f32(&weights, 2, 3, &activations, &mut output).expect("dense matrix-vector");

        assert_eq!(output, [-1.0, 0.5]);
    }

    #[test]
    fn dense_matvec_adds_optional_bias() {
        let weights = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let activations = [1.0_f32, 0.5, -1.0];
        let bias = [0.25_f32, -0.25];
        let mut output = [0.0_f32; 2];

        dense_matvec_f32_with_bias(&weights, 2, 3, &activations, &bias, &mut output)
            .expect("dense matrix-vector with bias");

        assert_eq!(output, [-0.75, 0.25]);
    }

    #[test]
    fn rejects_incompatible_dimensions() {
        let mut output = [17.0_f32, 19.0];
        assert_eq!(
            dense_matvec_f32(&[1.0, 2.0], 2, 2, &[1.0, 2.0], &mut output),
            Err(LinearError::InvalidLength)
        );
        assert_eq!(output, [17.0, 19.0]);
    }

    #[test]
    fn rejects_non_finite_inputs_before_writing_output() {
        let mut output = [17.0_f32, 19.0];
        assert_eq!(
            dense_matvec_f32(&[1.0, 2.0, f32::NAN, 4.0], 2, 2, &[1.0, 2.0], &mut output),
            Err(LinearError::NonFiniteInput)
        );
        assert_eq!(output, [17.0, 19.0]);
    }

    #[test]
    fn rejects_non_finite_bias() {
        let mut output = [17.0_f32];
        assert_eq!(
            dense_matvec_f32_with_bias(
                &[1.0, 2.0],
                1,
                2,
                &[1.0, 2.0],
                &[f32::INFINITY],
                &mut output
            ),
            Err(LinearError::NonFiniteInput)
        );
        assert_eq!(output, [17.0]);
    }

    #[test]
    fn rejects_results_outside_f32_range() {
        let mut output = [17.0_f32];
        assert_eq!(
            dense_matvec_f32(&[f32::MAX], 1, 1, &[2.0], &mut output),
            Err(LinearError::NumericOverflow)
        );
        assert_eq!(output, [17.0]);
    }

    #[test]
    fn rejects_empty_dimensions() {
        assert_eq!(
            dense_matvec_f32(&[], 0, 2, &[1.0, 2.0], &mut []),
            Err(LinearError::InvalidLength)
        );
    }
}
