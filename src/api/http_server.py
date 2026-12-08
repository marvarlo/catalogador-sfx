"""Servidor HTTP REST local sin dependencias externas para pipelines de vídeo IA."""

from __future__ import annotations

import ipaddress
import json
import mimetypes
import re
import tempfile
import threading
from email import message_from_bytes, message_from_string
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlparse

from src.api.upload import UploadValidationError, process_uploaded_audio
from src.api.video_sfx import SFXVideoSelector
from src.config import DEFAULT_UPLOAD_ROOT, PROJECT_ROOT, SUPPORTED_AUDIO_EXTENSIONS, setup_logging
from src.llm.gemma_client import GemmaClient

logger = setup_logging("sfx_catalog.api.http")
WEB_APP_PATH = PROJECT_ROOT / "web" / "index.html"
MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024
MAX_MULTIPART_OVERHEAD = 64 * 1024


class UploadTooLargeError(ValueError):
    """Raised when the file payload exceeds the configured upload limit."""


def _safe_upload_filename(raw_name: str) -> str:
    filename = Path(raw_name.replace("\\", "/")).name
    filename = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", filename).strip(" .")
    if not filename:
        raise UploadValidationError("No se recibió un nombre de archivo válido.")

    extension = Path(filename).suffix
    stem = filename[: -len(extension)] if extension else filename
    if len(filename) > 200:
        if len(extension) > 16:
            filename = filename[:200]
            extension = Path(filename).suffix
            stem = filename[: -len(extension)] if extension else filename
        else:
            stem = stem[: 200 - len(extension)]
        filename = f"{stem}{extension}"
    if stem.upper() in {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{index}" for index in range(1, 10)),
        *(f"LPT{index}" for index in range(1, 10)),
    }:
        filename = f"_{filename}"
    return filename


def create_handler(
    selector: SFXVideoSelector,
    upload_root: Path | str = DEFAULT_UPLOAD_ROOT,
    gemma_client: GemmaClient | None = None,
) -> type[BaseHTTPRequestHandler]:
    """Crea la clase manejadora HTTP enlazada a una instancia de SFXVideoSelector."""
    upload_root = Path(upload_root)
    upload_lock = threading.Lock()

    class SFXAPIRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_audio(self, raw_sfx_id: str) -> None:
            try:
                sfx_id = int(raw_sfx_id)
            except ValueError:
                self._send_json(404, {"error": "Sonido no encontrado."})
                return

            sound = selector.db.get_by_id(sfx_id)
            if sound is None:
                self._send_json(404, {"error": "Sonido no encontrado."})
                return

            audio_path = Path(sound["path"])
            try:
                audio_file = audio_path.open("rb")
            except OSError:
                self._send_json(404, {"error": "El archivo de audio no está disponible."})
                return

            with audio_file:
                audio_file.seek(0, 2)
                size = audio_file.tell()
                start = 0
                end = size - 1
                status_code = 200
                range_header = self.headers.get("Range")

                if range_header:
                    try:
                        unit, range_spec = range_header.split("=", 1)
                        if unit != "bytes" or "," in range_spec:
                            raise ValueError
                        first, last = range_spec.split("-", 1)
                        if first:
                            start = int(first)
                            end = int(last) if last else size - 1
                        else:
                            suffix_length = int(last)
                            if suffix_length <= 0:
                                raise ValueError
                            start = max(size - suffix_length, 0)
                        if size == 0 or start >= size or end < start:
                            raise ValueError
                        end = min(end, size - 1)
                    except ValueError:
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{size}")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    status_code = 206

                content_type = mimetypes.guess_type(audio_path.name)[0] or "application/octet-stream"
                content_length = max(0, end - start + 1)
                self.send_response(status_code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(content_length))
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header(
                    "Content-Disposition",
                    f"inline; filename*=UTF-8''{quote(audio_path.name)}",
                )
                if status_code == 206:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.end_headers()

                audio_file.seek(start)
                remaining = content_length
                while remaining:
                    chunk = audio_file.read(min(64 * 1024, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)

        def log_message(self, format_str: str, *args: Any) -> None:
            logger.info("%s - %s", self.address_string(), format_str % args)

        def _receive_multipart_upload(
            self,
            staging_dir: Path,
            content_length: int,
            content_type: str,
        ) -> tuple[Path, str]:
            content_type_header = message_from_string(f"Content-Type: {content_type}\n\n")
            boundary = content_type_header.get_param("boundary", header="content-type")
            if not isinstance(boundary, str) or not boundary or len(boundary) > 70:
                raise UploadValidationError("El formulario de carga no contiene un límite multipart válido.")
            try:
                boundary_bytes = boundary.encode("ascii")
            except UnicodeEncodeError as exc:
                raise UploadValidationError("El límite multipart no es válido.") from exc

            remaining = content_length

            def read_line(max_length: int = 8192) -> bytes:
                nonlocal remaining
                if remaining <= 0:
                    raise UploadValidationError("El formulario de carga está incompleto.")
                line = self.rfile.readline(min(max_length, remaining))
                if not line:
                    raise UploadValidationError("El formulario de carga está incompleto.")
                remaining -= len(line)
                return line

            if read_line(1024) != b"--" + boundary_bytes + b"\r\n":
                raise UploadValidationError("El formulario multipart no tiene un inicio válido.")

            headers: list[bytes] = []
            header_bytes = 0
            while True:
                line = read_line()
                header_bytes += len(line)
                if header_bytes > 16 * 1024:
                    raise UploadValidationError("Los encabezados del archivo son demasiado grandes.")
                if line == b"\r\n":
                    break
                headers.append(line)

            parsed_headers = message_from_bytes(b"".join(headers) + b"\r\n")
            if (
                parsed_headers.get_content_disposition() != "form-data"
                or parsed_headers.get_param("name", header="content-disposition") != "file"
            ):
                raise UploadValidationError("El formulario no contiene el campo de archivo esperado.")
            raw_filename = parsed_headers.get_filename()
            if not raw_filename:
                raise UploadValidationError("No se recibió un archivo en el formulario.")
            filename = _safe_upload_filename(raw_filename)
            upload_path = staging_dir / filename
            marker = b"\r\n--" + boundary_bytes
            buffer = bytearray()
            bytes_written = 0

            with upload_path.open("xb") as uploaded_file:
                while True:
                    marker_index = buffer.find(marker)
                    if marker_index >= 0:
                        chunk_to_write = buffer[:marker_index]
                        bytes_written += len(chunk_to_write)
                        if bytes_written > MAX_UPLOAD_BYTES:
                            raise UploadTooLargeError("El archivo supera el límite de 2 GB.")
                        uploaded_file.write(chunk_to_write)
                        remainder = buffer[marker_index + len(marker) :]
                        while len(remainder) < 2 and remaining:
                            chunk = self.rfile.read(min(128 * 1024, remaining))
                            if not chunk:
                                raise UploadValidationError("La carga del archivo quedó incompleta.")
                            remaining -= len(chunk)
                            remainder.extend(chunk)
                        if remainder[:2] != b"--":
                            raise UploadValidationError("Solo se permite cargar un archivo por solicitud.")
                        while remaining:
                            chunk = self.rfile.read(min(128 * 1024, remaining))
                            if not chunk:
                                raise UploadValidationError("El formulario de carga está incompleto.")
                            remaining -= len(chunk)
                        return upload_path, filename

                    if remaining <= 0:
                        raise UploadValidationError("No se encontró el cierre del formulario multipart.")
                    chunk = self.rfile.read(min(128 * 1024, remaining))
                    if not chunk:
                        raise UploadValidationError("La carga del archivo quedó incompleta.")
                    remaining -= len(chunk)
                    buffer.extend(chunk)
                    keep = len(marker) + 4
                    if len(buffer) > keep:
                        safe_length = len(buffer) - keep
                        bytes_written += safe_length
                        if bytes_written > MAX_UPLOAD_BYTES:
                            raise UploadTooLargeError("El archivo supera el límite de 2 GB.")
                        uploaded_file.write(buffer[:safe_length])
                        del buffer[:safe_length]

        def _handle_upload(self) -> None:
            try:
                client_ip = ipaddress.ip_address(self.client_address[0])
            except ValueError:
                client_ip = None
            if client_ip is None or not client_ip.is_loopback:
                self.close_connection = True
                self._send_json(403, {"error": "La carga de archivos solo está disponible desde este equipo."})
                return

            fetch_site = self.headers.get("Sec-Fetch-Site")
            if fetch_site and fetch_site not in ("same-origin", "none"):
                self.close_connection = True
                self._send_json(403, {"error": "La solicitud de carga debe originarse en esta aplicación local."})
                return
            origin = self.headers.get("Origin")
            if origin:
                origin_url = urlparse(origin)
                try:
                    origin_ip = ipaddress.ip_address(origin_url.hostname or "")
                    origin_is_loopback = origin_ip.is_loopback
                except ValueError:
                    origin_is_loopback = (origin_url.hostname or "").casefold() == "localhost"
                if (
                    origin_url.scheme != "http"
                    or origin_url.netloc.casefold() != self.headers.get("Host", "").casefold()
                    or not origin_is_loopback
                ):
                    self.close_connection = True
                    self._send_json(403, {"error": "La solicitud de carga debe originarse en esta aplicación local."})
                    return

            try:
                content_length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                self.close_connection = True
                self._send_json(411, {"error": "Se requiere Content-Length para cargar el archivo."})
                return
            if content_length <= 0:
                self.close_connection = True
                self._send_json(400, {"error": "El archivo está vacío o no se recibió."})
                return
            content_type = self.headers.get("Content-Type", "")
            is_multipart = content_type.lower().startswith("multipart/form-data")
            request_limit = MAX_UPLOAD_BYTES + (MAX_MULTIPART_OVERHEAD if is_multipart else 0)
            if content_length > request_limit:
                self.close_connection = True
                self._send_json(413, {"error": "El archivo supera el límite de 2 GB."})
                return

            try:
                incoming_root = upload_root / ".incoming"
                incoming_root.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(prefix="upload-", dir=incoming_root) as staging_dir:
                    if is_multipart:
                        try:
                            uploaded_path, filename = self._receive_multipart_upload(
                                Path(staging_dir),
                                content_length,
                                content_type,
                            )
                        except UploadTooLargeError as exc:
                            self.close_connection = True
                            self._send_json(413, {"error": str(exc)})
                            return
                        except UploadValidationError as exc:
                            self.close_connection = True
                            self._send_json(400, {"error": str(exc)})
                            return
                    else:
                        encoded_name = self.headers.get("X-Upload-Filename", "")
                        if len(encoded_name) > 1024:
                            self.close_connection = True
                            self._send_json(400, {"error": "El nombre del archivo no es válido."})
                            return
                        try:
                            filename = _safe_upload_filename(unquote(encoded_name))
                        except UploadValidationError as exc:
                            self.close_connection = True
                            self._send_json(400, {"error": str(exc)})
                            return
                        if Path(filename).suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
                            self.close_connection = True
                            self._send_json(
                                415,
                                {"error": "Formato no compatible. Usa WAV, MP3, FLAC o AIFF."},
                            )
                            return
                        if content_length > MAX_UPLOAD_BYTES:
                            self.close_connection = True
                            self._send_json(413, {"error": "El archivo supera el límite de 2 GB."})
                            return
                        uploaded_path = Path(staging_dir) / filename
                        remaining = content_length
                        with uploaded_path.open("xb") as uploaded_file:
                            while remaining:
                                chunk = self.rfile.read(min(128 * 1024, remaining))
                                if not chunk:
                                    self.close_connection = True
                                    self._send_json(400, {"error": "La carga del archivo quedó incompleta."})
                                    return
                                uploaded_file.write(chunk)
                                remaining -= len(chunk)

                    if Path(filename).suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
                        self._send_json(
                            415,
                            {"error": "Formato no compatible. Usa WAV, MP3, FLAC o AIFF."},
                        )
                        return

                    try:
                        with upload_lock:
                            result = process_uploaded_audio(
                                upload_path=uploaded_path,
                                original_filename=filename,
                                db=selector.db,
                                clap_engine=selector.get_clap_engine(),
                                destination_root=upload_root,
                                gemma_client=gemma_client,
                            )
                    except UploadValidationError as exc:
                        self._send_json(422, {"error": str(exc)})
                        return
                    except Exception:
                        logger.exception("Error procesando el archivo cargado %s", filename)
                        self._send_json(500, {"error": "No se pudo procesar ni catalogar el archivo."})
                        return

                self._send_json(201, result)
            except OSError:
                logger.exception("Error de almacenamiento durante la carga de %s", filename)
                self._send_json(500, {"error": "No se pudo guardar el archivo en la biblioteca de sonidos."})

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            route = parsed.path.rstrip("/") or "/"
            params = parse_qs(parsed.query)

            if route == "/app":
                body = WEB_APP_PATH.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return

            if route.startswith("/audio/"):
                self._send_audio(route.removeprefix("/audio/"))
                return

            if route in ("/", "/health"):
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "service": "SFX Catalog Intelligence API",
                        "capabilities": {"upload": True},
                    },
                )
                return

            if route == "/stats":
                self._send_json(200, selector.db.get_stats())
                return

            if route == "/search":
                q = params.get("q", [""])[0].strip()
                if not q:
                    self._send_json(400, {"error": "Parámetro 'q' requerido."})
                    return

                mode = params.get("mode", ["hybrid"])[0]
                category = params.get("category", [None])[0]
                max_dur = float(params["max_duration"][0]) if "max_duration" in params else None
                min_dur = float(params["min_duration"][0]) if "min_duration" in params else None
                target_dur = float(params["target_duration"][0]) if "target_duration" in params else None
                limit = int(params.get("limit", ["10"])[0])

                results = selector.select_sfx(
                    prompt=q,
                    category=category,
                    min_duration=min_dur,
                    max_duration=max_dur,
                    target_duration=target_dur,
                    mode=mode,
                    limit=limit,
                )
                self._send_json(200, {"query": q, "mode": mode, "count": len(results), "results": results})
                return

            self._send_json(404, {"error": f"Ruta no encontrada: {route}"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            route = parsed.path.rstrip("/")

            if route == "/upload":
                self._handle_upload()
                return

            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            try:
                data = json.loads(raw_body)
            except json.JSONDecodeError:
                self._send_json(400, {"error": "Cuerpo JSON inválido."})
                return

            if route == "/timeline":
                cues = data.get("cues", [])
                avoid_repeats = bool(data.get("avoid_repeats", True))
                output_dir = data.get("output_dir")

                resolved = selector.resolve_timeline(cues=cues, avoid_repeats=avoid_repeats)
                manifest_path: str | None = None
                if output_dir:
                    m_path = selector.stage_assets_for_project(
                        resolved_cues=resolved,
                        output_dir=output_dir,
                        copy_files=bool(data.get("copy_files", True)),
                    )
                    manifest_path = str(m_path)

                self._send_json(
                    200,
                    {
                        "total_cues": len(resolved),
                        "manifest_path": manifest_path,
                        "ffmpeg_filter_complex": selector.build_ffmpeg_mix_filter(resolved),
                        "cues": [c.to_dict() for c in resolved],
                    },
                )
                return

            self._send_json(404, {"error": f"Ruta POST no encontrada: {route}"})

    return SFXAPIRequestHandler


def run_http_server(
    selector: SFXVideoSelector,
    host: str = "127.0.0.1",
    port: int = 8765,
    upload_root: Path | str = DEFAULT_UPLOAD_ROOT,
) -> None:
    """Inicia el servidor HTTP multihilo local."""
    handler_cls = create_handler(selector, upload_root=upload_root)
    server = ThreadingHTTPServer((host, port), handler_cls)
    logger.info("Servidor API SFX escuchando en http://%s:%d", host, port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Deteniendo servidor API SFX...")
    finally:
        server.server_close()

