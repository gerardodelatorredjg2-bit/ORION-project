//! KV cache de capacidad fija para el decoder ORION.
//!
//! El llamador proporciona los buffers contiguos de claves y valores. Cada capa
//! escribe su K/V en la posición pendiente; commit_token confirma la posición
//! solo cuando el forward de todas las capas ha terminado. No reserva memoria,
//! no crece y no limpia datos antiguos al resetear.

#![forbid(unsafe_code)]

/// Errores de dimensionamiento y uso de la KV cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvCacheError {
    /// Alguna dimensión es cero o el producto de tamaños desborda usize.
    InvalidDimensions,
    /// Los buffers del llamador no tienen el tamaño exacto requerido.
    BufferLengthMismatch,
    /// La secuencia alcanzó la capacidad máxima del contexto.
    ContextFull,
    /// La capa solicitada no es la siguiente capa pendiente.
    LayerOrder,
    /// No se han escrito todas las capas del token que se quiere confirmar.
    IncompleteToken,
    /// Los slices de K o V no tienen exactamente kv_heads * head_dim valores.
    TensorLengthMismatch,
    /// Una clave o valor contiene NaN o infinito.
    NonFiniteInput,
}

impl core::fmt::Display for KvCacheError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for KvCacheError {}

/// Vista de solo lectura del prefijo K/V de una capa, incluido el token actual.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KvLayerView<'a> {
    /// Claves con layout [context_len, kv_heads, head_dim].
    pub keys: &'a [f32],
    /// Valores con layout [context_len, kv_heads, head_dim].
    pub values: &'a [f32],
    /// Cantidad de posiciones visibles en ambos slices.
    pub context_len: usize,
}

/// Devuelve los elementos necesarios en cada buffer K y V.
///
/// El resultado es `layers * max_context * kv_heads * head_dim`. El espacio
/// total ocupado por K y V es el doble de este valor multiplicado por sizeof(f32).
pub fn kv_cache_required_elements(
    layers: usize,
    max_context: usize,
    kv_heads: usize,
    head_dim: usize,
) -> Result<usize, KvCacheError> {
    if layers == 0 || max_context == 0 || kv_heads == 0 || head_dim == 0 {
        return Err(KvCacheError::InvalidDimensions);
    }

    layers
        .checked_mul(max_context)
        .and_then(|count| count.checked_mul(kv_heads))
        .and_then(|count| count.checked_mul(head_dim))
        .ok_or(KvCacheError::InvalidDimensions)
}

/// Devuelve los bytes requeridos para ambos buffers K y V en F32.
pub fn kv_cache_required_bytes(
    layers: usize,
    max_context: usize,
    kv_heads: usize,
    head_dim: usize,
) -> Result<usize, KvCacheError> {
    kv_cache_required_elements(layers, max_context, kv_heads, head_dim)?
        .checked_mul(2)
        .and_then(|count| count.checked_mul(core::mem::size_of::<f32>()))
        .ok_or(KvCacheError::InvalidDimensions)
}

/// KV cache por sesión, sin asignaciones internas ni crecimiento dinámico.
///
/// Cada buffer contiene todas las capas en este layout:
/// [layer, max_context, kv_heads, head_dim]. Las escrituras de un nuevo token
/// deben llegar en orden ascendente de layer_index. Mientras las capas se
/// procesan, append_layer devuelve una vista que incluye la posición actual.
/// context_len solo aumenta tras un commit_token explícito posterior al forward completo de la última capa.
///
/// Si una inferencia falla a mitad de token, llama a discard_pending_token
/// antes de reintentar desde la primera capa. Los datos parciales no son visibles
/// al consultar una capa hasta que se vuelvan a escribir.
pub struct KvCache<'a> {
    keys: &'a mut [f32],
    values: &'a mut [f32],
    layers: usize,
    max_context: usize,
    kv_heads: usize,
    head_dim: usize,
    kv_width: usize,
    layer_stride: usize,
    context_len: usize,
    next_layer: usize,
}

impl<'a> KvCache<'a> {
    /// Crea una caché prestada sobre buffers exactamente dimensionados.
    ///
    /// No pone a cero los buffers: las posiciones fuera de context_len nunca se
    /// exponen y se sobrescriben antes de volverse visibles.
    pub fn new(
        keys: &'a mut [f32],
        values: &'a mut [f32],
        layers: usize,
        max_context: usize,
        kv_heads: usize,
        head_dim: usize,
    ) -> Result<Self, KvCacheError> {
        let required = kv_cache_required_elements(layers, max_context, kv_heads, head_dim)?;
        kv_cache_required_bytes(layers, max_context, kv_heads, head_dim)?;
        if keys.len() != required || values.len() != required {
            return Err(KvCacheError::BufferLengthMismatch);
        }
        let kv_width = kv_heads
            .checked_mul(head_dim)
            .ok_or(KvCacheError::InvalidDimensions)?;
        let layer_stride = max_context
            .checked_mul(kv_width)
            .ok_or(KvCacheError::InvalidDimensions)?;

        Ok(Self {
            keys,
            values,
            layers,
            max_context,
            kv_heads,
            head_dim,
            kv_width,
            layer_stride,
            context_len: 0,
            next_layer: 0,
        })
    }

    /// Número de posiciones completamente escritas en todas las capas.
    pub fn context_len(&self) -> usize {
        self.context_len
    }

    /// Capacidad máxima de contexto en posiciones.
    pub fn max_context(&self) -> usize {
        self.max_context
    }

    /// Número de capas de la caché.
    pub fn layer_count(&self) -> usize {
        self.layers
    }

    /// Número de cabezas de clave/valor por capa.
    pub fn kv_heads(&self) -> usize {
        self.kv_heads
    }

    /// Dimensión por cabeza de clave/valor.
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Indica si se ha escrito una o más capas del token actual.
    pub fn has_pending_token(&self) -> bool {
        self.next_layer != 0
    }

    /// Bytes ocupados por los dos buffers prestados.
    pub fn memory_bytes(&self) -> usize {
        core::mem::size_of_val(self.keys) + core::mem::size_of_val(self.values)
    }

    /// Reinicia la sesión sin borrar los buffers ni liberar capacidad.
    pub fn reset(&mut self) {
        self.context_len = 0;
        self.next_layer = 0;
    }

    /// Descarta las escrituras parciales del token actual.
    ///
    /// No es necesario poner a cero las posiciones: al reintentar, cada capa
    /// deberá sobrescribirlas antes de que la posición sea confirmada.
    pub fn discard_pending_token(&mut self) {
        self.next_layer = 0;
    }

    /// Escribe K/V de una capa para la posición actual y devuelve su prefijo.
    ///
    /// Cada slice debe contener exactamente kv_heads * head_dim valores en
    /// layout [kv_heads, head_dim]. El orden de escritura por token es 0..layers.
    /// Cada append expone el prefijo provisional de la capa. Después de que la
    /// última capa complete también atención y MLP, commit_token confirma la posición.
    pub fn append_layer(
        &mut self,
        layer_index: usize,
        key: &[f32],
        value: &[f32],
    ) -> Result<KvLayerView<'_>, KvCacheError> {
        if self.context_len == self.max_context {
            return Err(KvCacheError::ContextFull);
        }
        if layer_index >= self.layers || layer_index != self.next_layer {
            return Err(KvCacheError::LayerOrder);
        }
        if key.len() != self.kv_width || value.len() != self.kv_width {
            return Err(KvCacheError::TensorLengthMismatch);
        }
        if key.iter().any(|element| !element.is_finite())
            || value.iter().any(|element| !element.is_finite())
        {
            return Err(KvCacheError::NonFiniteInput);
        }

        let layer_base = layer_index * self.layer_stride;
        let token_start = layer_base + self.context_len * self.kv_width;
        let token_end = token_start + self.kv_width;

        self.keys[token_start..token_end].copy_from_slice(key);
        self.values[token_start..token_end].copy_from_slice(value);

        self.next_layer += 1;

        let visible_context = self.context_len + 1;
        let visible_len = visible_context * self.kv_width;
        let prefix_end = layer_base + visible_len;

        Ok(KvLayerView {
            keys: &self.keys[layer_base..prefix_end],
            values: &self.values[layer_base..prefix_end],
            context_len: visible_len / self.kv_width,
        })
    }

    /// Confirma el token actual una vez que todas las capas terminaron su forward.
    ///
    /// Debe llamarse después de que la última capa haya completado también su
    /// atención, MLP y suma residual. Ante cualquier error previo, el llamador
    /// debe usar discard_pending_token y volver a escribir las capas.
    pub fn commit_token(&mut self) -> Result<(), KvCacheError> {
        if self.next_layer != self.layers {
            return Err(KvCacheError::IncompleteToken);
        }
        self.context_len += 1;
        self.next_layer = 0;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attention::{grouped_query_attention_f32, GqaConfig};

    #[test]
    fn rejects_buffers_with_wrong_capacity() {
        assert_eq!(
            KvCache::new(&mut [0.0_f32; 3], &mut [0.0_f32; 4], 1, 1, 1, 4).err(),
            Some(KvCacheError::BufferLengthMismatch)
        );
    }

    #[test]
    fn cache_prefix_feeds_incremental_gqa() {
        let mut keys = [0.0_f32; 4];
        let mut values = [0.0_f32; 4];
        let mut cache = KvCache::new(&mut keys, &mut values, 1, 2, 1, 2).expect("cache");
        let view = cache
            .append_layer(0, &[1.0, 0.0], &[5.0, 6.0])
            .expect("K/V append");
        let mut scores = [0.0_f64; 2];
        let mut output = [0.0_f32; 2];

        grouped_query_attention_f32(
            &[1.0, 0.0],
            view.keys,
            view.values,
            GqaConfig {
                query_heads: 1,
                kv_heads: 1,
                head_dim: 2,
                context_len: view.context_len,
            },
            &mut scores,
            &mut output,
        )
        .expect("attention over cached prefix");
        assert_eq!(output, [5.0, 6.0]);
        assert_eq!(cache.context_len(), 0);
        cache.commit_token().expect("commit after forward");
        assert_eq!(cache.context_len(), 1);
    }

    #[test]
    fn required_memory_is_checked_and_exact() {
        assert_eq!(kv_cache_required_elements(2, 3, 4, 8), Ok(192));
        assert_eq!(kv_cache_required_bytes(2, 3, 4, 8), Ok(1_536));
        assert_eq!(
            kv_cache_required_elements(usize::MAX, 2, 2, 2),
            Err(KvCacheError::InvalidDimensions)
        );
        assert_eq!(
            kv_cache_required_elements(0, 1, 1, 1),
            Err(KvCacheError::InvalidDimensions)
        );
        assert_eq!(
            kv_cache_required_bytes(usize::MAX / 8 + 1, 1, 1, 1),
            Err(KvCacheError::InvalidDimensions)
        );
    }

    #[test]
    fn appends_layers_and_commits_only_after_explicit_commit() {
        let mut keys = [0.0_f32; 8];
        let mut values = [0.0_f32; 8];
        let mut cache = KvCache::new(&mut keys, &mut values, 2, 2, 1, 2).expect("cache");

        {
            let layer0 = cache
                .append_layer(0, &[1.0, 2.0], &[10.0, 20.0])
                .expect("layer 0");
            assert_eq!(layer0.context_len, 1);
            assert_eq!(layer0.keys, &[1.0, 2.0]);
            assert_eq!(layer0.values, &[10.0, 20.0]);
        }
        assert_eq!(cache.context_len(), 0);
        assert!(cache.has_pending_token());
        assert_eq!(cache.commit_token(), Err(KvCacheError::IncompleteToken));

        {
            let layer1 = cache
                .append_layer(1, &[3.0, 4.0], &[30.0, 40.0])
                .expect("layer 1");
            assert_eq!(layer1.context_len, 1);
            assert_eq!(layer1.keys, &[3.0, 4.0]);
            assert_eq!(layer1.values, &[30.0, 40.0]);
        }
        assert_eq!(cache.context_len(), 0);
        assert!(cache.has_pending_token());
        cache.commit_token().expect("commit token");
        assert_eq!(cache.context_len(), 1);
        assert!(!cache.has_pending_token());
        assert_eq!(cache.memory_bytes(), 64);
    }

    #[test]
    fn second_token_extends_each_layer_prefix() {
        let mut keys = [0.0_f32; 8];
        let mut values = [0.0_f32; 8];
        let mut cache = KvCache::new(&mut keys, &mut values, 2, 2, 1, 2).expect("cache");

        cache
            .append_layer(0, &[1.0, 2.0], &[10.0, 20.0])
            .expect("l0 t0");
        cache
            .append_layer(1, &[3.0, 4.0], &[30.0, 40.0])
            .expect("l1 t0");
        cache.commit_token().expect("commit t0");
        {
            let layer0 = cache
                .append_layer(0, &[5.0, 6.0], &[50.0, 60.0])
                .expect("l0 t1");
            assert_eq!(layer0.context_len, 2);
            assert_eq!(layer0.keys, &[1.0, 2.0, 5.0, 6.0]);
            assert_eq!(layer0.values, &[10.0, 20.0, 50.0, 60.0]);
        }
        {
            let layer1 = cache
                .append_layer(1, &[7.0, 8.0], &[70.0, 80.0])
                .expect("l1 t1");
            assert_eq!(layer1.context_len, 2);
            assert_eq!(layer1.keys, &[3.0, 4.0, 7.0, 8.0]);
            assert_eq!(layer1.values, &[30.0, 40.0, 70.0, 80.0]);
        }
        cache.commit_token().expect("commit t1");
        assert_eq!(cache.context_len(), 2);
    }

    #[test]
    fn rejects_out_of_order_layers_without_writing() {
        let mut keys = [99.0_f32; 8];
        let mut values = [88.0_f32; 8];
        let mut cache = KvCache::new(&mut keys, &mut values, 2, 2, 1, 2).expect("cache");

        assert_eq!(
            cache.append_layer(1, &[1.0, 2.0], &[3.0, 4.0]),
            Err(KvCacheError::LayerOrder)
        );
        assert_eq!(cache.context_len(), 0);
        assert!(!cache.has_pending_token());
    }

    #[test]
    fn validates_lengths_and_finite_values_before_writing() {
        let mut keys = [99.0_f32; 4];
        let mut values = [88.0_f32; 4];
        let mut cache = KvCache::new(&mut keys, &mut values, 1, 2, 1, 2).expect("cache");

        assert_eq!(
            cache.append_layer(0, &[1.0], &[3.0]),
            Err(KvCacheError::TensorLengthMismatch)
        );
        assert_eq!(
            cache.append_layer(0, &[1.0, f32::NAN], &[3.0, 4.0]),
            Err(KvCacheError::NonFiniteInput)
        );
        assert_eq!(cache.context_len(), 0);
        assert!(!cache.has_pending_token());
    }

    #[test]
    fn discards_partial_token_and_reuses_same_position() {
        let mut keys = [0.0_f32; 8];
        let mut values = [0.0_f32; 8];
        let mut cache = KvCache::new(&mut keys, &mut values, 2, 2, 1, 2).expect("cache");

        cache
            .append_layer(0, &[1.0, 2.0], &[10.0, 20.0])
            .expect("partial");
        assert!(cache.has_pending_token());
        cache.discard_pending_token();
        assert!(!cache.has_pending_token());
        assert_eq!(cache.context_len(), 0);
        cache
            .append_layer(0, &[5.0, 6.0], &[50.0, 60.0])
            .expect("retry layer 0");
        cache
            .append_layer(1, &[7.0, 8.0], &[70.0, 80.0])
            .expect("finish layer 1");
        cache.commit_token().expect("commit after retry");
        assert_eq!(cache.context_len(), 1);
    }

    #[test]
    fn reset_reuses_capacity_and_hides_old_positions() {
        let mut keys = [0.0_f32; 4];
        let mut values = [0.0_f32; 4];
        let mut cache = KvCache::new(&mut keys, &mut values, 1, 2, 1, 2).expect("cache");
        cache
            .append_layer(0, &[1.0, 2.0], &[3.0, 4.0])
            .expect("token");
        assert_eq!(cache.context_len(), 0);
        cache.commit_token().expect("commit");
        assert_eq!(cache.context_len(), 1);
        cache.reset();
        assert_eq!(cache.context_len(), 0);
        assert!(!cache.has_pending_token());
        let view = cache
            .append_layer(0, &[5.0, 6.0], &[7.0, 8.0])
            .expect("new token");
        assert_eq!(view.keys, &[5.0, 6.0]);
        assert_eq!(view.values, &[7.0, 8.0]);
        cache.commit_token().expect("commit new token");
    }

    #[test]
    fn rejects_context_overflow() {
        let mut keys = [0.0_f32; 2];
        let mut values = [0.0_f32; 2];
        let mut cache = KvCache::new(&mut keys, &mut values, 1, 1, 1, 2).expect("cache");
        cache
            .append_layer(0, &[1.0, 2.0], &[3.0, 4.0])
            .expect("token");
        cache.commit_token().expect("commit token");
        assert_eq!(
            cache.append_layer(0, &[5.0, 6.0], &[7.0, 8.0]),
            Err(KvCacheError::ContextFull)
        );
        assert_eq!(cache.context_len(), 1);
    }
}
