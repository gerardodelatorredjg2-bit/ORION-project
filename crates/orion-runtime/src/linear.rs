//! Kernel CPU de proyección lineal densa para ORION.
 //!
 //! Los pesos se almacenan row-major como [rows, columns]. La función usa
 //! acumulación f64 para obtener una referencia numéricamente estable y escribe
 //! el resultado en un slice del llamador. No reserva memoria ni usa unsafe.

#![forbid(unsafe_code)]

/// Errores de forma y estabilidad numérica de las proyecciones lineales.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinearError {
    /// La matriz, el vector, el bias o la salida tienen dimensiones incompatibles.
    InvalidLength,
    /// Pesos, activaciones o bias contienen NaN o infinito.
    NonFiniteInput,
    /// El resultado no puede representarse como un f32 finito.
    NumericOverflow,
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
    fn dense_matvec_matches_row_major_reference() {
        let weights = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let activations = [1.0_f32, 0.5, -1.0];
        let mut output = [0.0_f32; 2];

        dense_matvec_f32(&weights, 2, 3, &activations, &mut output)
            .expect("dense matrix-vector");

        assert_eq!(output, [-1.0, 0.5]);
    }

    #[test]
    fn dense_matvec_adds_optional_bias() {
        let weights = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let activations = [1.0_f32, 0.5, -1.0];
        let bias = [0.25_f32, -0.25];
        let mut output = [0.0_f32; 2];

        dense_matvec_f32_with_bias(
            &weights,
            2,
            3,
            &activations,
            &bias,
            &mut output,
        )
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
            dense_matvec_f32(
                &[1.0, 2.0, f32::NAN, 4.0],
                2,
                2,
                &[1.0, 2.0],
                &mut output
            ),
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
