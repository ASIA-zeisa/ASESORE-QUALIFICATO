import hashlib
import os
import json
import threading
import time
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from urllib.parse import quote

import requests
from google.auth.transport.requests import Request as GoogleAuthRequest
from google.oauth2 import service_account
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
import re
from itertools import product
from urllib.parse import urlparse

from dotenv import load_dotenv
from flask import Flask, render_template_string, request, url_for
from pinecone import Pinecone


# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX = os.getenv("PINECONE_INDEX", "asesor1")
PINECONE_NAMESPACE = os.getenv("PINECONE_NAMESPACE", "preguntas")

# STARSCREAM_RATINGS_V1: Google Sheets solo para calificaciones.
GOOGLE_SERVICE_ACCOUNT_JSON = os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON", "").strip()
GOOGLE_SHEETS_ID = os.getenv("GOOGLE_SHEETS_ID", "").strip()
GOOGLE_SHEETS_TAB = os.getenv("GOOGLE_SHEETS_TAB", "Calificaciones").strip()
RATINGS_SECRET_KEY = os.getenv("RATINGS_SECRET_KEY", "").strip()
RATINGS_ENABLED = bool(
    GOOGLE_SERVICE_ACCOUNT_JSON and GOOGLE_SHEETS_ID and RATINGS_SECRET_KEY
)

if not PINECONE_API_KEY:
    raise RuntimeError("Falta la variable de entorno PINECONE_API_KEY.")

# Conserva el control de exámenes activos del proyecto anterior.
EXAM_CONFIG = {i: "off" for i in range(1, 200)}
EXAM_CONFIG.update({
    1: "off",
    2: "off",
    3: "off",
    4: "off",
    5: "off",
    6: "off",
    7: "off",
    8: "off",
    9: "off",
    10: "off",
    11: "off",
    12: "off",
    13: "off",
    14: "off",
    15: "off",
    16: "off",
    17: "off",
    18: "off",
    19: "off",
    20: "off",
    21: "off",
    22: "off",
    23: "off",
    24: "off",
    25: "off",
    26: "off",
    27: "off",
    28: "off",
    29: "off",
    30: "off",
    31: "off",
    32: "off",
    33: "off",
    34: "off",
    35: "off",
    36: "off",
    37: "off",
    38: "off",
    39: "off",
    40: "off",
    41: "off",
    42: "off",
    43: "off",
    44: "off",
    45: "off",
    46: "off",
    47: "off",
    48: "off",
    49: "off",
    50: "off",
    51: "off",
    52: "off",
    53: "off",
    54: "off",
    55: "off",
    56: "off",
    57: "off",
    58: "off",
    59: "off",
    60: "off",
    61: "off",
    62: "off",
    63: "off",
    64: "off",
    65: "off",
    66: "off",
    67: "off",
    68: "off",
    69: "off",
    70: "off",
    71: "off",
    72: "off",
    73: "off",
    74: "off",
    75: "off",
    76: "off",
    77: "off",
    78: "off",
    79: "off",
    80: "off",
    81: "off",
    82: "off",
    83: "on",
    84: "off",
    85: "off",
    86: "off",
    87: "on",
    88: "off",
    89: "off",
    90: "off",
    91: "off",
    92: "off",
    93: "off",
    94: "off",
    95: "off",
    96: "off",
    97: "off",
    98: "off",
    99: "off",
    100: "off",
    101: "off",
    102: "off",
    103: "off",
    104: "off",
    105: "off",
    106: "off",
    107: "off",
    108: "off",
    109: "off",
    110: "off",
    111: "off",
    112: "off",
    113: "off",
    114: "off",
    115: "off",
    116: "off",
    117: "off",
    118: "off",
    119: "off",
    120: "off",
    121: "off",
    122: "off",
    123: "off",
    124: "off",
    125: "off",
    126: "off",
    127: "off",
    128: "off",
    129: "off",
    130: "off",
    131: "off",
    132: "off",
    133: "off",
    134: "off",
    135: "off",
    136: "off",
    137: "off",
    138: "off",
    139: "off",
    140: "off",
    141: "off",
    142: "off",
    143: "off",
    144: "off",
    145: "off",
    146: "off",
    147: "off",
    148: "off",
    149: "off",
    150: "off",
    151: "off",
    152: "off",
    153: "off",
    154: "off",
    155: "off",
    156: "off",
    157: "off",
    158: "off",
    159: "off",
    160: "off",
    161: "off",
    162: "off",
    163: "off",
    164: "off",
    165: "off",
    166: "off",
    167: "off",
    168: "off",
    169: "off",
    170: "off",
    171: "off",
    172: "off",
    173: "off",
    174: "off",
    175: "off",
    176: "off",
    177: "off",
    178: "off",
    179: "off",
    180: "off",
    181: "off",
    182: "off",
    183: "off",
    184: "off",
    185: "off",
    186: "off",
    187: "off",
    188: "off",
    189: "off",
    190: "off",
    191: "off",
    192: "off",
    193: "off",
    194: "off",
    195: "off",
    196: "off",
    197: "off",
    198: "off",
    199: "off",
    200: "off",
})

# El valor enviado por la interfaz es numérico, pero el backend también prueba
# los nombres anteriores para mantener compatibilidad con el Excel.
SECTION_CONFIG = {
    "1": {
        "label": "Sección 1 — Lectura",
        "limit": 45,
        "aliases": ["1", "Sección 1", "Lectura"],
    },
    "2": {
        "label": "Sección 2 — Redacción",
        "limit": 25,
        "aliases": ["2", "Sección 2", "Redacción"],
    },
    "3": {
        "label": "Sección 3 — Matemáticas",
        "limit": 55,
        "aliases": ["3", "Sección 3", "Matemáticas"],
    },
    "4": {
        "label": "Sección 4 — Variable",
        "limit": 25,
        "aliases": ["4", "Sección 4", "Variable"],
    },
}

pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(PINECONE_INDEX)
app = Flask(__name__)


# ---------------------------------------------------------------------------
# Starscream: valoraciones -> Google Sheets (sin tocar Pinecone)
# ---------------------------------------------------------------------------

RATING_TOKEN_SALT = "profebot-ratings-v1"
_GOOGLE_TOKEN_LOCK = threading.Lock()


def firmar_pregunta(examen: str, seccion: str, pregunta: str, vector_id: str) -> str:
    serializer = URLSafeTimedSerializer(RATINGS_SECRET_KEY, salt=RATING_TOKEN_SALT)
    return serializer.dumps({
        "examen": examen,
        "seccion": seccion,
        "pregunta": pregunta,
        "vector_id": vector_id,
    })


@lru_cache(maxsize=1)
def google_credentials():
    # La clave JSON se configura solo en Render, nunca se sube a GitHub.
    info = json.loads(GOOGLE_SERVICE_ACCOUNT_JSON)
    return service_account.Credentials.from_service_account_info(
        info,
        scopes=["https://www.googleapis.com/auth/spreadsheets"],
    )


def guardar_calificacion_google(datos: dict, calificacion: int) -> None:
    credentials = google_credentials()
    with _GOOGLE_TOKEN_LOCK:
        if not credentials.valid:
            credentials.refresh(GoogleAuthRequest())
        access_token = credentials.token

    fecha_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    fila = [
        fecha_utc,
        str(datos["examen"]),
        str(datos["seccion"]),
        str(datos["pregunta"]),
        int(calificacion),
        str(datos["vector_id"]),
        uuid.uuid4().hex,
    ]
    tab_escapada = GOOGLE_SHEETS_TAB.replace("'", "''")
    rango = f"'{tab_escapada}'!A:G"
    url = (
        f"https://sheets.googleapis.com/v4/spreadsheets/{quote(GOOGLE_SHEETS_ID, safe='')}"
        f"/values/{quote(rango, safe='')}:append"
    )
    parametros = {"valueInputOption": "RAW", "insertDataOption": "INSERT_ROWS"}
    cabeceras = {"Authorization": f"Bearer {access_token}"}
    cuerpo = {"majorDimension": "ROWS", "values": [fila]}

    # Reintentos cortos cuando Google informa saturación temporal.
    for intento in range(3):
        respuesta = requests.post(
            url, params=parametros, headers=cabeceras, json=cuerpo, timeout=12
        )
        if respuesta.status_code in (429, 500, 502, 503, 504) and intento < 2:
            time.sleep(1.5 * (2 ** intento))
            continue
        respuesta.raise_for_status()
        return




# ---------------------------------------------------------------------------
# Funciones compatibles con Ocelote
# ---------------------------------------------------------------------------

def crear_id(examen: str, seccion: str, pregunta: str) -> str:
    """Reproduce exactamente la ID determinista generada por Ocelote."""
    clave = f"{examen}|{seccion}|{pregunta}".casefold().strip()
    digest = hashlib.sha256(clave.encode("utf-8")).hexdigest()[:24]
    return f"pregunta-{digest}"


def valores_unicos(valores):
    resultado = []
    vistos = set()

    for valor in valores:
        texto = str(valor).strip()
        clave = texto.casefold()
        if texto and clave not in vistos:
            vistos.add(clave)
            resultado.append(texto)

    return resultado


def variantes_examen(examen: str) -> list[str]:
    examen = str(examen).strip()
    variantes = [examen]

    if examen.isdigit():
        variantes.append(f"Examen {int(examen)}")

    return valores_unicos(variantes)


def variantes_seccion(seccion: str) -> list[str]:
    seccion = str(seccion).strip()
    variantes = [seccion]

    config = SECTION_CONFIG.get(seccion)
    if config:
        variantes.extend(config["aliases"])

    if seccion.isdigit():
        variantes.append(f"Sección {int(seccion)}")

    return valores_unicos(variantes)


def variantes_pregunta(pregunta: str) -> list[str]:
    pregunta = str(pregunta).strip()
    variantes = [pregunta]

    if pregunta.isdigit():
        variantes.append(str(int(pregunta)))
        variantes.append(f"Pregunta {int(pregunta)}")

    return valores_unicos(variantes)


def ids_candidatas(examen: str, seccion: str, pregunta: str) -> list[str]:
    """
    Genera varias ID posibles para tolerar valores como:
      1 / Examen 1
      1 / Sección 1 / Lectura
      1 / Pregunta 1
    """
    combinaciones = product(
        variantes_examen(examen),
        variantes_seccion(seccion),
        variantes_pregunta(pregunta),
    )

    return valores_unicos(
        crear_id(ex, sec, preg)
        for ex, sec, preg in combinaciones
    )


def extraer_vectores(resultado) -> dict:
    if isinstance(resultado, dict):
        return resultado.get("vectors", {}) or {}

    return getattr(resultado, "vectors", {}) or {}


def extraer_metadata(registro) -> dict:
    if isinstance(registro, dict):
        return registro.get("metadata", {}) or {}

    return getattr(registro, "metadata", {}) or {}


def buscar_pregunta(
    examen: str,
    seccion: str,
    pregunta: str,
) -> tuple[dict | None, str | None]:
    """
    Recupera el registro exacto mediante fetch dentro del namespace utilizado
    por Ocelote. No genera embeddings y no llama a OpenAI.
    """
    candidatas = ids_candidatas(examen, seccion, pregunta)

    resultado = index.fetch(
        ids=candidatas,
        namespace=PINECONE_NAMESPACE,
    )
    vectores = extraer_vectores(resultado)

    for vector_id in candidatas:
        registro = vectores.get(vector_id)
        if registro is not None:
            return extraer_metadata(registro), vector_id

    return None, None


def dividir_referencias_imagenes(texto: str) -> list[str]:
    if not texto:
        return []

    partes = re.split(r"[\n|]+", str(texto))
    return [parte.strip() for parte in partes if parte.strip()]


def es_url_directa(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def obtener_urls_imagenes(metadata: dict) -> list[str]:
    urls = []

    # Opción principal:
    # Una o varias URL en la columna imagen_url, separadas por salto de línea o por |
    for referencia in dividir_referencias_imagenes(metadata.get("imagen_url", "")):
        if es_url_directa(referencia):
            urls.append(referencia)

    # Compatibilidad opcional: imagen_url_1, imagen_url_2, imagen_url_3...
    for key in sorted(metadata.keys()):
        if re.fullmatch(r"imagen_url_\d+", str(key)):
            referencia = str(metadata.get(key) or "").strip()
            if referencia and es_url_directa(referencia):
                urls.append(referencia)

    # Opción local:
    # Una o varias imágenes dentro de static/, separadas por salto de línea o por |
        if urls:
        return valores_unicos(urls)

    for referencia in dividir_referencias_imagenes(metadata.get("imagen_archivo", "")):
        ruta = referencia.replace("\\", "/").lstrip("/")

        if ruta.startswith("static/"):
            ruta = ruta[len("static/"):]

        if ruta:
            urls.append(url_for("static", filename=ruta))

    # Compatibilidad opcional: imagen_archivo_1, imagen_archivo_2...
    for key in sorted(metadata.keys()):
        if re.fullmatch(r"imagen_archivo_\d+", str(key)):
            referencia = str(metadata.get(key) or "").strip()
            if referencia:
                ruta = referencia.replace("\\", "/").lstrip("/")

                if ruta.startswith("static/"):
                    ruta = ruta[len("static/"):]

                urls.append(url_for("static", filename=ruta))

    return valores_unicos(urls)


# ---------------------------------------------------------------------------
# Interfaz
# ---------------------------------------------------------------------------

HTML = r'''<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Asesore Qualificato</title>

  <style>
    body {
      max-width: 760px;
      margin: 2rem auto;
      padding: 0 1rem;
      font: 18px/1.45 sans-serif;
      color: #222;
    }

    h1 {
      text-align: center;
      margin-bottom: 2rem;
    }

    form {
      display: flex;
      flex-direction: column;
      gap: 1rem;
    }

    .inline-selects {
      display: flex;
      gap: 1rem;
    }

    .select-group {
      display: flex;
      flex: 1;
      flex-direction: column;
    }

    .select-label {
      margin-bottom: 0.25rem;
      color: #666;
      font-size: 0.9rem;
    }

    select,
    button {
      width: 100%;
      padding: 0.65rem;
      font-size: 1rem;
    }

    button {
      border: none;
      border-radius: 4px;
      background: #1450b4;
      color: #fff;
      cursor: pointer;
    }

    button:hover {
      background: #0e3c86;
    }

    button:disabled {
      cursor: wait;
      opacity: 0.7;
    }

    #loader {
      display: none;
      margin-top: 1rem;
      font-style: italic;
    }

    .answer {
      min-height: 1rem;
      margin-top: 1.5rem;
      padding: 1rem;
      border-left: 4px solid #1450b4;
      background: #f9f9f9;
    }

    .answer-section {
      margin-bottom: 1.25rem;
    }

    .answer-text {
      white-space: pre-wrap;
    }


    /* Soundwave: presentación enriquecida de las explicaciones */
    .answer-text.markdown-rendered {
      white-space: normal;
      overflow-wrap: anywhere;
      line-height: 1.55;
    }

    .answer-text.markdown-rendered > :first-child { margin-top: 0; }
    .answer-text.markdown-rendered > :last-child { margin-bottom: 0; }
    .answer-text.markdown-rendered p { margin: 0.5rem 0; }
    .answer-text.markdown-rendered h1,
    .answer-text.markdown-rendered h2,
    .answer-text.markdown-rendered h3 {
      margin: 1rem 0 0.5rem;
      line-height: 1.25;
    }
    .answer-text.markdown-rendered h1 { font-size: 1.4rem; }
    .answer-text.markdown-rendered h2 { font-size: 1.2rem; }
    .answer-text.markdown-rendered h3 { font-size: 1.08rem; }
    .answer-text.markdown-rendered ul,
    .answer-text.markdown-rendered ol { padding-left: 1.5rem; }
    .answer-text.markdown-rendered pre {
      white-space: pre;
      overflow-x: auto;
      padding: 0.75rem;
      background: #eef1f6;
      border-radius: 6px;
    }
    .answer-text.markdown-rendered code {
      overflow-wrap: normal;
      font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
      font-size: 0.92em;
    }
    .answer-text.markdown-rendered img {
      display: block;
      max-width: 100%;
      height: auto;
      margin: 1rem auto;
      border-radius: 6px;
    }
    .answer-text.markdown-rendered table {
      display: block;
      max-width: 100%;
      overflow-x: auto;
      border-collapse: collapse;
      margin: 0.75rem 0;
    }
    .answer-text.markdown-rendered th,
    .answer-text.markdown-rendered td {
      border: 1px solid #d4d9e2;
      padding: 0.4rem 0.55rem;
    }
    .answer-text.markdown-rendered .mermaid {
      display: block;
      max-width: 100%;
      overflow-x: auto;
      margin: 0.75rem 0;
      text-align: center;
    }
    .answer-text.markdown-rendered .mermaid svg {
      max-width: 100%;
      height: auto;
    }
    .answer-text.markdown-rendered .mermaid.mermaid-fallback {
      white-space: pre-wrap;
      text-align: left;
      font-family: ui-monospace, Consolas, monospace;
      font-size: 0.85rem;
      padding: 0.75rem;
      background: #fff3f1;
      border-radius: 6px;
    }

    .answer-image {
      display: block;
      max-width: 100%;
      height: auto;
      margin: 1rem auto 0;
      border-radius: 6px;
    }


    /* Starscream: calificador visual de 1 a 10 estrellas */
    .rating-widget { margin-top: 1.5rem; padding-top: 1.25rem; border-top: 1px solid #d4d9e2; }
    .rating-question { font-weight: 600; text-align: center; margin: 0.4rem 0 0.8rem; }
    .rating-stars { display: grid; grid-template-columns: repeat(10, minmax(0, 1fr)); gap: 2px; }
    .rating-star {
      background: transparent; border: 0; color: #bbc2cb; padding: 4px 0;
      font-size: clamp(1.25rem, 4vw, 2rem); line-height: 1.2;
      border-radius: 4px; cursor: pointer;
    }
    .rating-star.active { color: #e3a300; }
    .rating-star:hover:not(:disabled), .rating-star:focus-visible { background: #fff2c8; }
    .rating-star:disabled { cursor: default; opacity: 0.85; }
    .rating-status { text-align: center; color: #555; font-size: 0.88rem; min-height: 1.4em; }
    .rating-send { display: block; max-width: 260px; margin: 0.5rem auto 0; }

    .error {
      color: #9f1d1d;
    }

    footer {
      margin-top: 2rem;
      color: #666;
      text-align: center;
      font-size: 0.9rem;
    }

    @media (max-width: 680px) {
      .inline-selects {
        flex-direction: column;
      }
    }
  </style>


  <!-- Soundwave: Markdown, saneamiento HTML y diagramas Mermaid -->
  <script src="https://cdnjs.cloudflare.com/ajax/libs/marked/15.0.12/marked.min.js" defer></script>
  <script src="https://cdn.jsdelivr.net/npm/dompurify@3.2.6/dist/purify.min.js" defer></script>
  <script type="module">
    window.profeBotMermaidReady = import('https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs')
      .then((module) => {
        const mermaid = module.default;
        mermaid.initialize({ startOnLoad: false, securityLevel: 'strict', theme: 'default' });
        return mermaid;
      });
  </script>

  <script>
    window.MathJax = {
      tex: {
        inlineMath: [['$', '$'], ['\\(', '\\)']],
        displayMath: [['$$', '$$'], ['\\[', '\\]']]
      },
      svg: { fontCache: 'global' }
    };
  </script>
  <script
    src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"
    async>
  </script>
</head>

<body>
  <h1>Asesore Qualificato 🤌</h1>

  <form id="qform">
    <div class="inline-selects">
      <div class="select-group">
        <label class="select-label" for="examen">Examen</label>
        <select id="examen" name="examen" required>
          <option value="">Selecciona un examen</option>
          {% for num, status in exam_config.items()|sort %}
            {% if status == "on" %}
              <option value="{{ num }}">Examen {{ num }}</option>
            {% endif %}
          {% endfor %}
        </select>
      </div>

      <div class="select-group">
        <label class="select-label" for="seccion">Sección</label>
        <select id="seccion" name="seccion" required>
          <option value="">Selecciona una sección</option>
          {% for value, config in section_config.items() %}
            <option value="{{ value }}">{{ config.label }}</option>
          {% endfor %}
        </select>
      </div>

      <div class="select-group">
        <label class="select-label" for="pregunta">Pregunta</label>
        <select id="pregunta" name="pregunta" required disabled>
          <option value="">Selecciona una pregunta</option>
        </select>
      </div>
    </div>

    <button id="submitButton" type="submit">Enviar</button>
  </form>

  <div id="loader">⌛ Buscando la respuesta...</div>
  <div class="answer" id="answer"></div>


  <script>
    const form = document.getElementById('qform');
    const seccionEl = document.getElementById('seccion');
    const preguntaEl = document.getElementById('pregunta');
    const loader = document.getElementById('loader');
    const answer = document.getElementById('answer');
    const submitButton = document.getElementById('submitButton');

    const preguntaLimits = {{ pregunta_limits | tojson }};

    seccionEl.addEventListener('change', () => {
      const limit = Number(preguntaLimits[seccionEl.value] || 0);

      preguntaEl.innerHTML =
        '<option value="">Selecciona una pregunta</option>';

      for (let i = 1; i <= limit; i += 1) {
        const option = document.createElement('option');
        option.value = String(i);
        option.textContent = `Pregunta ${i}`;
        preguntaEl.appendChild(option);
      }

      preguntaEl.disabled = limit === 0;
    });


    // Soundwave: los textos del Excel siguen llegando sin transformar desde Flask.
    // Esta función interpreta Markdown exclusivamente en el navegador.
    function renderMarkdownBlocks(root) {
      if (!window.marked || !window.DOMPurify) {
        console.warn('No se pudo cargar Marked o DOMPurify; se conserva el texto original.');
        return;
      }

      for (const element of root.querySelectorAll('.answer-text')) {
        const original = element.textContent;
        const mathPieces = [];
        // Protege LaTeX para que Markdown no elimine las barras de \\( y \\[.
        const protectedText = original.replace(
          /(\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\]|\\\([\s\S]*?\\\)|\$[^\n$]+\$)/g,
          (piece) => {
            const token = `PROFEBOTMATHTOKEN${mathPieces.length}ENDTOKEN`;
            mathPieces.push(piece);
            return token;
          }
        );

        const html = window.marked.parse(protectedText, { gfm: true, breaks: true });
        element.innerHTML = window.DOMPurify.sanitize(html);

        // Restaura las fórmulas como texto, sin permitir que se inyecte HTML.
        const walker = document.createTreeWalker(element, NodeFilter.SHOW_TEXT);
        let node;
        while ((node = walker.nextNode())) {
          node.textContent = node.textContent.replace(
            /PROFEBOTMATHTOKEN(\d+)ENDTOKEN/g,
            (whole, number) => mathPieces[Number(number)] ?? whole
          );
        }
        element.classList.add('markdown-rendered');
      }
    }

    async function renderMermaidDiagrams(root) {
      const diagrams = [];
      for (const code of root.querySelectorAll('pre > code.language-mermaid, pre > code.lang-mermaid')) {
        const pre = code.parentElement;
        const diagram = document.createElement('div');
        const source = code.textContent;
        diagram.className = 'mermaid';
        diagram.textContent = source;
        pre.replaceWith(diagram);
        diagrams.push({ element: diagram, source });
      }
      if (!diagrams.length) return;

      try {
        const mermaid = await window.profeBotMermaidReady;
        await mermaid.run({ nodes: diagrams.map((item) => item.element) });
      } catch (error) {
        console.error('No se pudo dibujar un diagrama Mermaid:', error);
        for (const item of diagrams) {
          if (!item.element.querySelector('svg')) {
            item.element.classList.add('mermaid-fallback');
            item.element.textContent = item.source;
          }
        }
      }
    }

    async function renderRichAnswer(root) {
      renderMarkdownBlocks(root);
      await renderMermaidDiagrams(root);
      // MathJax ya estaba disponible; conservamos su renderizado dinámico.
      if (window.MathJax && window.MathJax.typesetPromise) {
        await window.MathJax.typesetPromise([root]);
      }
    }


    // Starscream: el navegador muestra las estrellas; Render envía las valoraciones.
    function prepararCalificador(root) {
      const widget = root.querySelector('.rating-widget');
      if (!widget) return;

      const estrellas = [...widget.querySelectorAll('.rating-star')];
      const enviar = widget.querySelector('.rating-send');
      const mensaje = widget.querySelector('.rating-status');
      const clave = `profebot-calificada:${widget.dataset.questionId}`;
      let seleccion = 0;
      let enviando = false;

      function mostrarSeleccion(valor) {
        estrellas.forEach((estrella, i) => {
          const activa = i < valor;
          estrella.classList.toggle('active', activa);
          estrella.textContent = activa ? '★' : '☆';
          estrella.setAttribute('aria-pressed', String(i + 1 === valor));
        });
      }

      try {
        if (window.localStorage.getItem(clave) === '1') {
          estrellas.forEach(estrella => estrella.disabled = true);
          enviar.disabled = true;
          mensaje.textContent = 'Ya calificaste esta explicación desde este navegador.';
          return;
        }
      } catch (_e) { /* El navegador puede bloquear localStorage. */ }

      estrellas.forEach(estrella => {
        estrella.addEventListener('click', () => {
          if (enviando) return;
          seleccion = Number(estrella.dataset.score);
          mostrarSeleccion(seleccion);
          enviar.disabled = false;
          mensaje.textContent = `${seleccion} de 10 estrellas`;
        });
      });

      enviar.addEventListener('click', async () => {
        if (!seleccion || enviando) return;
        enviando = true;
        enviar.disabled = true;
        mensaje.textContent = 'Guardando tu calificación...';
        try {
          const respuesta = await fetch('/calificar', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ token: widget.dataset.ratingToken, calificacion: seleccion })
          });
          const datos = await respuesta.json().catch(() => ({}));
          if (!respuesta.ok) throw new Error(datos.error || 'No se pudo guardar la calificación.');

          try { window.localStorage.setItem(clave, '1'); } catch (_e) {}
          estrellas.forEach(estrella => estrella.disabled = true);
          mensaje.textContent = '¡Gracias! Tu calificación quedó registrada.';
        } catch (error) {
          mensaje.textContent = error.message || 'Error al guardar. Inténtalo nuevamente.';
          enviar.disabled = false;
        } finally {
          enviando = false;
        }
      });
    }

    form.addEventListener('submit', async event => {
      event.preventDefault();

      answer.innerHTML = '';
      loader.style.display = 'block';
      submitButton.disabled = true;

      try {
        const response = await fetch('/preguntar', {
          method: 'POST',
          body: new FormData(form)
        });

        const body = await response.text();

        if (!response.ok) {
          answer.innerHTML = `<p class="error">${body}</p>`;
          return;
        }

        answer.innerHTML = body;
        prepararCalificador(answer);

        await renderRichAnswer(answer);
      } catch (error) {
        answer.innerHTML =
          '<p class="error">No fue posible comunicarse con el servidor.</p>';
      } finally {
        loader.style.display = 'none';
        submitButton.disabled = false;
      }
    });
  </script>
</body>
</html>'''


ANSWER_FRAGMENT = r'''
{% if metadata.get("enunciado") %}
  <div class="answer-section">
    <strong>Enunciado</strong>
    <div class="answer-text">{{ metadata.get("enunciado") }}</div>
  </div>
{% endif %}

{% if metadata.get("opciones") %}
  <div class="answer-section">
    <strong>Opciones</strong>
    <div class="answer-text">{{ metadata.get("opciones") }}</div>
  </div>
{% endif %}

{% if metadata.get("respuesta") %}
  <div class="answer-section">
    <strong>Respuesta</strong>
    <div class="answer-text">{{ metadata.get("respuesta") }}</div>
  </div>
{% endif %}

{% if metadata.get("explicacion") %}
  <div class="answer-section">
    <strong>Explicación</strong>
    <div class="answer-text">{{ metadata.get("explicacion") }}</div>
  </div>
{% endif %}

{% for imagen_url in imagenes_url %}
  <div class="answer-section">
    <img
      class="answer-image"
      src="{{ imagen_url }}"
      alt="Imagen explicativa {{ loop.index }}">
  </div>
{% endfor %}

{% if rating_token %}
  <section class="rating-widget"
           data-rating-token="{{ rating_token }}"
           data-question-id="{{ vector_id }}">
    <p class="rating-question">¿Qué tan útil te resultó esta explicación?</p>
    <div class="rating-stars" role="group" aria-label="Calificación de 1 a 10 estrellas">
      {% for puntuacion in range(1, 11) %}
        <button type="button" class="rating-star" data-score="{{ puntuacion }}"
                aria-label="{{ puntuacion }} de 10 estrellas" aria-pressed="false">☆</button>
      {% endfor %}
    </div>
    <p class="rating-status" role="status">Selecciona de 1 a 10 estrellas.</p>
    <button type="button" class="rating-send" disabled>Enviar calificación</button>
  </section>
{% endif %}
'''


# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------

@app.route("/", methods=["GET"])
def home():
    pregunta_limits = {
        key: config["limit"]
        for key, config in SECTION_CONFIG.items()
    }

    return render_template_string(
        HTML,
        exam_config=EXAM_CONFIG,
        section_config=SECTION_CONFIG,
        pregunta_limits=pregunta_limits,
    )


@app.route("/preguntar", methods=["POST"])
def preguntar():
    examen = str(request.form.get("examen") or "").strip()
    seccion = str(request.form.get("seccion") or "").strip()
    pregunta_num = str(request.form.get("pregunta") or "").strip()

    if not examen or not seccion or not pregunta_num:
        return "Debes seleccionar el examen, la sección y la pregunta.", 400

    try:
        metadata, _vector_id = buscar_pregunta(
            examen=examen,
            seccion=seccion,
            pregunta=pregunta_num,
        )
    except Exception:
        app.logger.exception("Error consultando Pinecone")
        return (
            "No fue posible consultar Pinecone. "
            "Revisa el índice, el namespace y la API key.",
            500,
        )

    if metadata is None:
        return (
            "No se encontró esa combinación de examen, sección y pregunta "
            "en el índice.",
            404,
        )

    if not metadata.get("respuesta") and not metadata.get("explicacion"):
        return (
            "El registro existe, pero no contiene respuesta ni explicación.",
            500,
        )

    imagenes_url = obtener_urls_imagenes(metadata)

    return render_template_string(
        ANSWER_FRAGMENT,
        metadata=metadata,
        imagenes_url=imagenes_url,
        rating_token=(
            firmar_pregunta(examen, seccion, pregunta_num, _vector_id)
            if RATINGS_ENABLED else None
        ),
        vector_id=_vector_id,
    )




@app.route("/calificar", methods=["POST"])
def calificar():
    if not RATINGS_ENABLED:
        return {"error": "La recepción de calificaciones no está configurada."}, 503

    if not request.is_json or request.content_length is not None and request.content_length > 4096:
        return {"error": "Solicitud no válida."}, 400

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return {"error": "Solicitud no válida."}, 400

    token = payload.get("token")
    valor = payload.get("calificacion")
    if not isinstance(token, str) or not isinstance(valor, int) or isinstance(valor, bool):
        return {"error": "Datos de calificación no válidos."}, 400
    if valor < 1 or valor > 10:
        return {"error": "La calificación debe estar entre 1 y 10."}, 400

    try:
        datos = URLSafeTimedSerializer(
            RATINGS_SECRET_KEY, salt=RATING_TOKEN_SALT
        ).loads(token, max_age=3600)
    except (BadSignature, SignatureExpired):
        return {"error": "La consulta venció. Abre la pregunta nuevamente."}, 400

    if not isinstance(datos, dict) or not all(
        isinstance(datos.get(k), str) and datos[k]
        for k in ("examen", "seccion", "pregunta", "vector_id")
    ):
        return {"error": "Identificador de pregunta no válido."}, 400

    try:
        guardar_calificacion_google(datos, valor)
    except Exception:
        app.logger.exception("No se pudo guardar la calificación en Google Sheets")
        return {"error": "No se pudo registrar la calificación. Inténtalo de nuevo."}, 503

    return {"ok": True}, 200


# ---------------------------------------------------------------------------
# Ejecución local
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
        debug=False,
    )
