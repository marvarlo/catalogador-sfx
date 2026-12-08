# SFX Catalog Intelligence

Sistema 100% local para catalogar, analizar acústicamente, clasificar semánticamente y buscar efectos de sonido (**SFX**), diseñado como motor inteligente de selección sonora para pipelines de automatización de vídeo y contenido con IA.

---

## Características Principales

- **Base de Datos SQLite + FTS5 (`data/sfx.db`)**:
  - Indexación de metadatos en convención **UCS** (*Universal Category System*) y lectura binaria ultrarrápida de cabeceras RIFF/WAVE (16/24/32-bit PCM e IEEE Float).
  - Búsqueda de texto completo con tokenizador `porter unicode61` y sincronización automática por triggers.
  - **Backups automáticos** en `data/backups/` antes de cualquier operación de escritura.
- **Arquitectura Híbrida Acústico-Semántica (GPU AMD ROCm 7.2.1)**:
  - **CLAP Multimodal (`laion/clap-htsat-unfused`)**: Corre nativamente sobre la iGPU **AMD Radeon 890M (`gfx1150`)** vía PyTorch ROCm 7.2.1 para extraer **embeddings de audio de 512 dimensiones** (`sfx_embeddings`) y **etiquetas Zero-Shot de diseño sonoro** escuchando el audio real.
  - **Análisis Acústico DSP (`src/audio/analyzer.py`)**: Calcula energía RMS (`rms_energy`), centroide espectral (`spectral_centroid`), `spectral_rolloff`, densidad de transitorios (`transients_per_sec`) y perfil de envolvente (`rising-envelope` vs `decaying-impact-envelope`).
- **Clasificación Jerárquica + LLM Local (Gemma 4)**:
  - Prioriza estrictamente: **1. Función sonora** (*Riser, Impact, Whoosh, Drone, Transition*) > **2. Diseño de sonido** > **3. Procesamiento** > **4. Fuente original**.
  - Conecta con **Lemonade Server (`http://localhost:13305/v1`)** usando `gemma4-it-e4b-FLM` / `gemma4-it-12b-FLM` consumiendo metadatos textuales y etiquetas acústicas reales.
- **SDK y API REST para Pipelines de Vídeo IA (Fase 6)**:
  - Selección inteligente por escena con control de duración (`min_duration`, `max_duration`, `target_duration`), prevención de sonidos repetidos (`avoid_repeats`), preparación de archivos WAV por proyecto y generación automática de filtros `adelay`/`amix` para **FFmpeg**.

---

## Estructura del Proyecto

```text
catalogador-sfx/
├── README.md                  # Guía de uso e integración (este documento)
├── pyproject.toml             # Configuración del proyecto Python >= 3.12
├── data/
│   ├── sfx.db                 # Base de datos principal SQLite + FTS5 + Embeddings CLAP
│   ├── catalog.json           # Exportación JSON del catálogo completo
│   └── backups/               # Respaldos automáticos previos a modificaciones
├── src/
│   ├── config.py              # Rutas centralizadas y configuración de logging
│   ├── database/
│   │   └── db.py              # SFXDatabase y SFXRecord (SQLite, FTS5, Embeddings, Backups)
│   ├── audio/
│   │   ├── metadata.py        # Parser de nombres UCS y cabeceras RIFF/WAVE
│   │   ├── analyzer.py        # Extractor DSP (RMS, centroide, rolloff, transitorios)
│   │   └── clap_engine.py     # Motor CLAP (512-d embeddings + Zero-Shot Audio Tagging)
│   ├── classifiers/
│   │   └── sfx_classifier.py  # Clasificador por función sonora + lotes con Gemma
│   ├── llm/
│   │   └── gemma_client.py    # Cliente HTTP para Lemonade Server (localhost:13305)
│   ├── exporters/
│   │   └── json_exporter.py   # Exportación/importación entre SQLite y catalog.json
│   └── api/
│       ├── video_sfx.py       # SDK Python para pipelines de vídeo IA (SFXVideoSelector)
│       ├── upload.py          # Procesamiento CLAP/DSP y catalogación de cargas locales
│       └── http_server.py     # Servidor HTTP REST local sin dependencias externas
├── scripts/
│   ├── scan_library.py        # Escaneo inicial/incremental de la biblioteca de sonidos
│   ├── index_clap.py          # Indexación GPU con CLAP + análisis acústico DSP
│   ├── analyze_audio.py       # Cálculo standalone de métricas acústicas DSP
│   ├── classify_sfx.py        # Clasificación y refinamiento con Gemma o reglas
│   ├── search_sfx.py          # Buscador CLI (FTS5, Semántico CLAP e Híbrido RRF)
│   ├── resolve_timeline.py    # Resuelve guiones JSON de vídeo hacia WAVs + filtro FFmpeg
│   └── serve_api.py           # Inicia el servidor HTTP REST en localhost:8765
├── logs/
│   └── sfx_catalog.log        # Registro detallado de operaciones
└── tests/
    └── test_core.py           # Suite de tests unitarios e integrales
```

---

## 1. Uso desde Línea de Comandos (CLI)

### Escaneo e Indexación de la Biblioteca

```powershell
# 1. Escanear biblioteca de audio y poblar SQLite + FTS5 + catalog.json
.\.venv\Scripts\python.exe scripts/scan_library.py --library-path "E:\IA\THE_ULTIMATE_SOUND_FX_BUNDLE"

# 2. Extraer embeddings CLAP (512-d), etiquetas Zero-Shot y métricas DSP en la GPU Radeon 890M
.\.venv\Scripts\python.exe scripts/index_clap.py --batch-size 16

# 3. Refinar clasificaciones por lotes usando Gemma 4 en Lemonade Server (localhost:13305)
.\.venv\Scripts\python.exe scripts/classify_sfx.py --mode gemma --refine-rules --limit 50 --batch-size 10
```

El escaneo y la importación omiten registros sin una duración positiva; las búsquedas también excluyen registros antiguos con duración inválida sin borrarlos de SQLite. Los efectos válidos menores de un segundo muestran su duración fraccionaria en la interfaz.

### Búsqueda de Efectos de Sonido (`scripts/search_sfx.py`)

El buscador soporta tres modos: **FTS5 léxico** (por defecto), **Semántico CLAP (`--semantic`)** y **Híbrido FTS5 + CLAP (`--hybrid`)**:

```powershell
# Ver estadísticas generales del catálogo
.\.venv\Scripts\python.exe scripts/search_sfx.py --stats

# Búsqueda Híbrida (Texto FTS5 + Similitud Acústica CLAP)
.\.venv\Scripts\python.exe scripts/search_sfx.py "futuristic mechanical spaceship riser" --hybrid --limit 5

# Búsqueda Híbrida con filtro de duración máxima (< 3 segundos) y categoría
.\.venv\Scripts\python.exe scripts/search_sfx.py "deep cinematic bass impact boom" --hybrid --max-duration 3.0 --limit 5

# Salida en formato JSON para consumo por otros scripts
.\.venv\Scripts\python.exe scripts/search_sfx.py "eerie dark horror drone" --hybrid --limit 3 --json

# Búsqueda Audio-a-Audio acoplada: "¿A qué sonidos del catálogo se parece este archivo?"
.\.venv\Scripts\python.exe scripts/search_sfx.py --similar-to "E:\IA\SFX\SCIEnrg-Massive_dark_purple_-Elevenlabs.wav" --limit 5
```

### Inspección Profunda y Catalogación de un Audio Individual (`scripts/inspect_audio.py`)

Si tienes un archivo externo (por ejemplo, generado con ElevenLabs o descargado suelto) y quieres saber **qué es acústicamente**, **a qué sonidos de tu biblioteca se parece**, obtener **posibles descripciones en español e inglés** y opcionalmente agregarlo al catálogo:

```powershell
# 1. Inspección rápida (DSP + CLAP Zero-Shot + Top-5 sonidos más parecidos en tu biblioteca)
.\.venv\Scripts\python.exe scripts/inspect_audio.py "E:\IA\SFX\SCIEnrg-Massive_dark_purple_-Elevenlabs.wav"

# 2. Inspección enriquecida con Gemma 4 (redacta descripciones en ES/EN y sugiere nombre estándar UCS)
.\.venv\Scripts\python.exe scripts/inspect_audio.py "E:\IA\SFX\SCIEnrg-Massive_dark_purple_-Elevenlabs.wav" --gemma

# 3. Inspeccionar y guardar/indexar directamente el archivo en data/sfx.db + sfx_embeddings
.\.venv\Scripts\python.exe scripts/inspect_audio.py "E:\IA\SFX\SCIEnrg-Massive_dark_purple_-Elevenlabs.wav" --gemma --save
```

---

## 2. Integración con Pipelines de Vídeo IA (Fase 6)

Puedes integrar el catálogo en tus generadores automáticos de vídeo de **tres formas**:

### Opción A: SDK Python Directo (`src.api.SFXVideoSelector`)

Ideal para scripts en Python (MoviePy, FFmpeg, ComfyUI, historias automatizadas). Mantiene el modelo CLAP cargado en la GPU Radeon 890M para resolver decenas de escenas en milisegundos:

```python
from src.api import SFXVideoSelector, SceneCue

# Inicializar selector (preload_clap=True mantiene CLAP listo en la Radeon 890M)
selector = SFXVideoSelector(preload_clap=True)

# 1. Buscar un efecto puntual para una escena
hits = selector.select_sfx(
    prompt="futuristic mechanical spaceship riser",
    max_duration=8.0,
    target_duration=5.0,
    mode="hybrid",
    limit=3,
)
print("Mejor coincidencia:", hits[0]["path"], "| Duración:", hits[0]["duration_secs"])

# 2. Resolver toda la línea de tiempo de un vídeo evitando repetir sonidos
timeline_cues = [
    SceneCue(
        cue_id="intro_atmos",
        prompt="dark eerie horror atmospheric drone",
        timestamp_secs=0.0,
        min_duration=8.0,
        volume=0.6,
    ),
    SceneCue(
        cue_id="spaceship_pass",
        prompt="futuristic mechanical spaceship riser launch",
        timestamp_secs=3.5,
        max_duration=7.0,
        volume=0.9,
    ),
    SceneCue(
        cue_id="title_drop",
        prompt="deep sub bass cinematic impact boom",
        timestamp_secs=9.8,
        max_duration=3.0,
        volume=1.0,
    ),
]

resolved = selector.resolve_timeline(timeline_cues, avoid_repeats=True)

# 3. Copiar los WAV seleccionados a la carpeta del proyecto y generar timeline_manifest.json + filtro FFmpeg
manifest_path = selector.stage_assets_for_project(
    resolved_cues=resolved,
    output_dir="output/mi_video_ia/sfx",
    copy_files=True,
)
print("Manifiesto y filtro FFmpeg listos en:", manifest_path)
```

---

### Opción B: Resolución de Guiones por CLI (`scripts/resolve_timeline.py`)

Si tu generador de guiones (por ejemplo, un LLM) produce un archivo JSON con los momentos sonoros del vídeo (`cues.json`):

```json
{
  "cues": [
    {
      "cue_id": "escena_01_bosque",
      "prompt": "fantasy mystical forest ambience wind",
      "timestamp_secs": 0.0,
      "min_duration": 10.0,
      "volume": 0.5,
      "mode": "hybrid"
    },
    {
      "cue_id": "escena_02_hechizo",
      "prompt": "magic spell elemental cast chime",
      "timestamp_secs": 4.2,
      "max_duration": 4.0,
      "volume": 0.9,
      "mode": "hybrid"
    },
    {
      "cue_id": "escena_03_espada",
      "prompt": "metallic sword blade slash combat",
      "timestamp_secs": 7.5,
      "max_duration": 2.5,
      "volume": 1.0,
      "mode": "hybrid"
    }
  ]
}
```

Ejecuta:

```powershell
.\.venv\Scripts\python.exe scripts/resolve_timeline.py --input-cues cues.json --output-dir output/escena_sfx
```

Esto copia los archivos `.wav` numerados por timestamp a `output/escena_sfx/` y genera `timeline_manifest.json` incluyendo la cadena `ffmpeg_filter_complex` (`volume` + `adelay` + `amix`) lista para mezclar en tu vídeo.

---

### Opción C: Servidor HTTP REST Local (`scripts/serve_api.py`)

Para conectar herramientas externas (Node.js, n8n, PowerShell, Remotion, aplicaciones web locales):

```powershell
# Inicia el servidor en http://127.0.0.1:8765 con CLAP precargado en GPU
.\.venv\Scripts\python.exe scripts/serve_api.py --port 8765
```

#### Endpoints Disponibles:

- **`GET /health`**: Estado del servidor.
- **`GET /stats`**: Estadísticas del catálogo (`total_files`, `clap_embedded_files`, conteo por categoría).
- **`GET /search`**:
  ```powershell
  Invoke-RestMethod "http://127.0.0.1:8765/search?q=spaceship+riser&mode=hybrid&max_duration=6.0&limit=3"
  ```
- **`POST /timeline`**:
  ```powershell
  $body = @{
    avoid_repeats = $true
    cues = @(
      @{ cue_id = "hit_1"; prompt = "deep cinematic bass impact"; timestamp_secs = 1.5; max_duration = 3.0 }
    )
  } | ConvertTo-Json -Depth 4

  Invoke-RestMethod -Uri "http://127.0.0.1:8765/timeline" -Method Post -Body $body -ContentType "application/json"
  ```
- **`POST /upload`** (solo loopback): recibe `multipart/form-data` con el campo `file`, procesa audio hasta 2 GB y responde con el nombre UCS, la ruta y las etiquetas. La interfaz web ofrece este flujo en **Agregar sonidos**.

### Interfaz web: buscar, escuchar y agregar sonidos

El servidor incluye una interfaz local para buscar, reproducir y agregar sonidos. La búsqueda usa similitud semántica CLAP, acepta consultas en español e inglés y muestra el score coseno de cada resultado (no es un porcentaje de probabilidad). El modelo CLAP se carga bajo demanda en la primera búsqueda; al agregar un archivo también se utiliza para analizarlo.

```powershell
.\.venv\Scripts\python.exe scripts/serve_api.py --no-preload-clap
```

Abre [http://127.0.0.1:8765/app](http://127.0.0.1:8765/app). La interfaz consulta SQLite y transmite únicamente los archivos registrados, con soporte de rangos para buscar dentro de la reproducción. Cada resultado permite mostrar y copiar su ruta completa.

En **Agregar sonidos**, selecciona un archivo WAV, MP3, FLAC o AIFF (máximo 2 GB). El servidor analiza sus características DSP, genera etiquetas y embeddings CLAP, clasifica por reglas y, si Gemma local está disponible, utiliza sus sugerencias UCS/categoría válidas. Si Gemma no está disponible, se usa CLAP y las reglas locales.

El destino predeterminado es `E:\IA\SFX\<categoría>\<subcategoría>`; las carpetas se crean automáticamente y los nombres duplicados reciben un sufijo sin sobrescribir archivos. Para cambiar el destino:

```powershell
.\.venv\Scripts\python.exe scripts/serve_api.py --no-preload-clap --upload-root "D:\Audio\SFX"
```

La carga solo acepta conexiones loopback, guarda el registro y el embedding en SQLite tras crear el backup previo, y mantiene temporalmente los archivos incompletos en una carpeta excluida del escaneo.

---

## 3. Ejecución de Pruebas Unitarias

Para validar todos los módulos (base de datos, backups automáticos, FTS5, parser WAV/UCS, análisis acústico, embeddings CLAP y selector de vídeo):

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

