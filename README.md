# Pipeline de corrección afín dual-view (verde / rojo)

Herramientas para calibrar y corregir imágenes de dos canales adquiridas lado a
lado en el mismo chip (verde a la izquierda, rojo a la derecha).

Todo vive en esta carpeta. Cada `.bat` se auto-localiza (`%~dp0`), así que podés
mover la carpeta entera sin romper nada. Al ejecutar, cada `.bat` instala las
dependencias (`tifffile numpy scipy matplotlib`) y lanza su script.

---

## Flujo de trabajo

### Paso -1 (solo si el ROI de cámara no coincide) — Adaptar una calibración a otro ROI
`run_match_calibration_roi.bat` → `match_calibration_roi.py`

Si el archivo a corregir fue adquirido con un ROI de cámara distinto al usado
para calibrar (tamaños de frame distintos), la matriz/crop_region de esa
calibración **no son directamente aplicables** — hay que recalibrar con una
imagen de beads que comparta el mismo campo de visión físico.

Este script lee el campo `ROI` (`"x-y-width-height"`, offset real dentro del
sensor completo) que MicroManager graba en el metadata de cada `.tif`, calcula
el offset relativo entre el ROI de calibración y el del archivo objetivo, y
recorta el TIFF de calibración (todos los frames) exactamente a esa ventana —
sin asumir que los ROIs están centrados entre sí.

Verificado con datos reales de la sesión `9.6.2026`: `cal3D_1` (ROI
`420-1268-1368-316`) recortado al ROI de `WT Ad ROI1_1` (`432-1284-1344-296`,
offset dx=12, dy=16) da un stack de 81 frames × 296×1344 — mismo campo de
visión físico que la adquisición real.

**Input:** (i) el TIFF de calibración **original** (sin recortes previos) y
(ii) cualquier archivo del stack objetivo (solo se lee su metadata, no sus
50 000 frames). **Output:** `<calibración>_matched_to_<carpeta_objetivo>.tif`
+ `..._roi_match_metadata.json` (offset y ROIs usados, para trazabilidad).

Usá ese archivo de salida como input del Paso 0 / Paso 1, igual que cualquier
otro TIFF de calibración.

### Paso 0 (opcional) — Recortar el negro central
`run_cropper.bat` → `crop_tiff_tool.py`

Para el TIFF de calibración (pocos frames), elimina la banda negra central entre
los dos canales para achicar el archivo. Podés marcar los límites a mano o
reutilizar el recorte de otro archivo (carga `*_crop_metadata.json`).
Genera `*_crop.tif` + `*_crop_metadata.json`.

> `apply_crop_to_files.py` aplica el mismo recorte en lote a varios archivos.

### Paso 1 — Generar la matriz afín

Hay **dos motores** para este paso; ambos leen el mismo TIFF de beads y
producen los mismos 3 archivos (`affine_calibration.npz`, `.json`,
`crop_region.json`), así que el Paso 2 no cambia sea cual sea el que uses.

#### 1a. Híbrido (recomendado) — `run_hybrid_calibrator.bat` → `hybrid_calibrator.py`

Combina lo mejor de dos mundos:
- **Detección** (esta interfaz): GUI interactiva, thresholds por canal,
  ajuste de **gaussiana elíptica** (tolera astigmatismo de lente cilíndrica),
  clic para borrar beads falsos, deshacer.
- **Estimación** (motor de [`smlm-affine-calibrator`](../../Codigo/smlm-affine-calibrator)):
  matching por KD-tree con *mutual nearest-neighbor* + ratio test, **RANSAC**
  para descartar outliers automáticamente, ajuste ponderado por mínimos
  cuadrados, y validación cruzada **TRE leave-one-out** + AIC/BIC — mucho más
  robusto que el emparejamiento simple del motor casero.

Requiere tener el repo `smlm-affine-calibrator` instalado en modo editable
(el `.bat` lo hace automáticamente si existe en
`C:\Users\nicol\OneDrive\Doctorado\Codigo\smlm-affine-calibrator`).

Internamente: exporta los beads curados a HDF5 formato Picasso, corre el
motor de estimación, convierte su matriz (convención x,y, 3×3 homogénea) a
la convención de este proyecto (fila,col, 2×3) y calcula la región de recorte
a partir de los *inliers* que sobrevivieron el RANSAC.

Validado cruzando ambos motores sobre `cal3D_1`: la matriz resultante
coincide con la del motor casero a menos de 0.5 px de traslación, con
`TRE leave-one-out ≈ 0.38 px`.

#### 1b. Casero (standalone) — `run_calibrator.bat` → `affine_calibrator.py`

1. Elegís el TIFF de calibración (beads). Suma todos los frames para mejorar SNR.
2. Divide en el medio (verde / rojo).
3. Interfaz interactiva: ajustás thresholds por canal, se detectan beads con
   ajuste de **gaussiana elíptica** (tolera astigmatismo). Podés borrar beads
   con clic y deshacer.
4. Empareja beads por vecino más cercano (NND) y calcula la matriz afín 2×3.
5. Calcula la **región de recorte** (bounding box de los beads emparejados, ya
   alineados) y valida que el bead #0 coincide en ambos canales tras el recorte.

No requiere el repo `smlm-affine-calibrator`; útil si no está disponible o
para comparar contra el resultado híbrido.

Genera, junto al TIFF elegido (cualquiera de los dos motores):
- `affine_calibration.npz` — matriz + beads + residuales
- `affine_calibration.json` — resumen legible
- `crop_region.json` — límites de recorte (`y_min/y_max/x_min/x_max`)

### Paso 2 — Aplicar la corrección (BIG DATA)
`run_apply_calibration.bat` → `apply_affine_calibration.py`

Elegís (i) el `affine_calibration.npz` y (ii) el TIFF crudo a corregir.
Divide en verde/rojo, corrige el rojo con la matriz, recorta ambos a la región
guardada y escribe dos videos **perfectamente superponibles**:
- `<base>_verde.tif`
- `<base>_rojo.tif`
- `<base>_calibrated_metadata.json`

### Depuración
`run_debug.bat` → `debug_affine.py` — verifica numéricamente que la matriz mapea
bien los beads (errores directo e inverso).

---

## Optimización para big data (decenas de miles de frames)

El script de aplicación fue reescrito en modo **streaming**:

- **Memoria plana:** los frames se leen de a uno desde un *memory-map* en disco y
  se escriben de a uno con `TiffWriter`. El stack completo nunca entra en RAM.
  (La versión anterior cargaba todo a `float32` y hacía varias copias → se
  quedaba sin memoria con stacks grandes.)
- **Mapa de coordenadas precomputado:** la grilla de interpolación es idéntica en
  todos los frames, así que se calcula **una sola vez** en vez de por frame.
- **Interpolación en C:** `scipy.ndimage.map_coordinates` (bilineal).
- **BigTIFF automático** cuando la salida supera ~3.8 GB.
- **Sin compresión por defecto** (máxima velocidad de escritura). Para achicar
  los archivos, poné `OUTPUT_COMPRESSION = "zlib"` arriba de
  `apply_affine_calibration.py`.

### Requisitos / límites a tener en cuenta
- El *memory-map* funciona con TIFF **sin comprimir y contiguo** (típico de
  MicroManager MMStack). Si el archivo está comprimido, cae automáticamente a
  lectura por página (más lenta pero sin usar RAM extra).
- Salida sin comprimir: `n_frames × alto × ancho × 2 bytes` por canal. Ej.:
  50 000 × 300 × 300 × 2 ≈ 9 GB por canal → asegurate de tener espacio en disco.
- La velocidad queda dominada por el disco (lectura + escritura). Guardar en un
  SSD local en vez de OneDrive acelera mucho; OneDrive además intentará
  sincronizar archivos gigantes.

### Adquisiciones fraccionadas en varios archivos (`_MMStack.ome.tif`, `_1.ome.tif`, `_2.ome.tif`, ...)

Cuando una adquisición supera el límite de tamaño por archivo de
MicroManager (~4 GB), MicroManager la parte en varios `.ome.tif` que
`tifffile` reconoce como **una sola serie lógica** con solo abrir el primero.
`LazyStack` lo maneja así:

- Primero intenta `tifffile.memmap()` (rápido). Con series multi-archivo esto
  falla (`ValueError: image data are not memory-mappable`) y cae al modo
  "pages", que sí soporta leer a través de todos los archivos.
- **Importante:** en modo "pages" hay que usar `tif.series[0].pages` (todas
  las páginas de la serie, cruzando archivos), **no** `tif.pages` (que solo
  devuelve las páginas físicamente guardadas en el archivo que abriste — para
  una adquisición partida en 10 archivos, eso trunca silenciosamente el stack
  al ~10% de los frames reales). El código valida que el conteo de páginas
  coincida con `series.shape[0]` y aborta si no, para que un futuro cambio no
  reintroduzca este bug en silencio.
- Verificado en una adquisición real de 50 000 frames repartida en 10
  archivos (296×1344 px): ~700–1400 fps en modo "pages", incluso al cruzar el
  límite entre archivos.

---

## Contenido de la carpeta

| Archivo | Rol |
|---|---|
| `match_calibration_roi.py` / `run_match_calibration_roi.bat` | Paso -1: adaptar calibración a otro ROI de cámara |
| `crop_tiff_tool.py` / `run_cropper.bat` | Paso 0: recortar negro central |
| `apply_crop_to_files.py` | Paso 0 en lote |
| `affine_calibrator.py` / `run_calibrator.bat` | Paso 1b: generar matriz (motor casero, NND) |
| `hybrid_calibrator.py` / `run_hybrid_calibrator.bat` | Paso 1a: generar matriz (detección propia + motor RANSAC de smlm-affine-calibrator) |
| `apply_affine_calibration.py` / `run_apply_calibration.bat` | Paso 2: aplicar (streaming) |
| `debug_affine.py` / `run_debug.bat` | Verificación de la matriz |

## Otros hallazgos relevantes de la sesión 9.6.2026

Explorando la carpeta de resultados `9.6.2026` (para reproducir este pipeline
sobre `WT Ad`) aparecieron artefactos de trabajo previo que **no forman parte
de este pipeline** pero vale la pena tener presentes:

- `calibration/calibration_matrix.json` y `calibration/cal3D_N_MMStack_dualview/`
  — una calibración "master" generada directamente con `smlm-affine-calibrator`
  (CLI), independiente de esta carpeta.
- `KO Ad/.../phase1_detect_boundaries.py` + `phase2_split_channels.py` — un
  enfoque alternativo de split que detecta la banda negra central
  **automáticamente** (perfil de intensidad + umbral) en vez de con clic
  manual, con un paso de control de calidad (figura QC) antes de aplicar a
  los 50 000 frames. Interesante como referencia si el recorte manual
  (Paso 0) resulta tedioso en muchos archivos.
- Carpetas `corrected/`, `cropped/`, `corrected_parallel/` (KO Ad) — anchos de
  recorte que cambian por chunk; parecen pertenecer a una etapa posterior de
  análisis de localización, no al split + corrección geométrica de este
  pipeline.
- **Los ROIs de cámara no son intercambiables entre sesiones/carpetas**: p.ej.
  `WT Ad ROI1_1` (296×1344) y `cal3D_1..4` (316×1368) tienen tamaños
  distintos, y `WT Ad ROI2_1` coincide en tamaño con `KO Ad ROI1_1`
  (260×1340) pero no con `WT Ad ROI1_1`. Antes de aplicar una calibración a
  un archivo nuevo, confirmá que el ROI de cámara coincide con el usado para
  calibrar. Si no coincide, usá `match_calibration_roi.py` (Paso -1) en vez
  de descartar la calibración existente o asumir un centrado arbitrario —
  MicroManager graba el offset real del ROI en el metadata de cada TIFF.
