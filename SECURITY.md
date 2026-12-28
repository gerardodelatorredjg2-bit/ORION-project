# Seguridad y manejo de datos

- Nunca subas tokens de acceso, claves privadas, contraseñas, archivos .env ni credenciales.
- No subas datos personales o conjuntos de entrenamiento sin autorización y derechos suficientes.
- Trata cualquier archivo ORX de origen desconocido como entrada no confiable.
- Valida tamaños, offsets, límites y checksums antes de procesar los bloques.
- No uses longitudes declaradas por el archivo para reservar memoria sin límites configurables.
- Los checksums detectan corrupción; no prueban quién creó el modelo.
- Los modelos y paquetes de conocimiento deberán documentar procedencia, licencia y fecha de corte.

Para reportar un problema de seguridad, abre un aviso privado al propietario del repositorio en GitHub en lugar de publicar detalles explotables en una issue.
