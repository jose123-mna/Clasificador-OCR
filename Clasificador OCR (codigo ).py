###!/usr/bin/env python3
### -*- coding: utf-8 -*-
##"""
##CLASIFICADOR OCR LOCAL
##======================
##Lee el contenido de imágenes con OCR local (Tesseract), las clasifica por
##palabras clave y las organiza en carpetas, descartando duplicados.
##
##Flujo por cada archivo:
##  1. Hash exacto (SHA-256)      -> duplicado binario
##  2. Hash perceptual (dHash)    -> misma imagen recomprimida / redimensionada
##  3. Similitud de texto OCR     -> mismo documento escaneado dos veces
##  4. Puntuación de categorías   -> carpeta destino
##  5. Movimiento + reporte CSV
##
##Requisitos:
##  pip install pytesseract pillow imagehash
##  + binario de Tesseract instalado en el sistema
##
##Uso:
##  python clasificador_ocr.py -e ./entrada -s ./salida --dry-run
##  python clasificador_ocr.py -e ./entrada -s ./salida
##"""

from __future__ import annotations

import argparse
import csv
import difflib
import hashlib
import logging
import re
import shutil
import unicodedata
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import imagehash
import pytesseract
from PIL import Image, ImageOps

# --------------------------------------------------------------------------
# CONFIGURACIÓN
# --------------------------------------------------------------------------

EXTENSIONES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
IDIOMA_OCR = "spa+eng"          # ajusta a "eng" si no usas español
UMBRAL_PHASH = 6                 # 0 = idénticas; <=6 tolera recomprimir
UMBRAL_TEXTO = 0.90              # similitud mínima de texto para duplicado
MIN_CARACTERES = 25              # texto más corto no se usa para comparar
LONGITUD_MAX_OCR = 4000          # recorte para comparaciones rápidas

# Cada categoría: nombre de carpeta -> lista de patrones (regex, sin acentos)
CATEGORIAS: dict[str, list[str]] = {
    "01_Facturas": [
        r"\bfactura\b", r"\binvoice\b", r"\biva\b", r"\bsubtotal\b",
        r"\btotal a pagar\b", r"\bn[°º]\s*factura\b", r"\bcufe\b",
    ],
    "02_Recibos": [
        r"\brecibo\b", r"\breceipt\b", r"\bcomprobante\b", r"\bpagado\b",
        r"\btransaccion\b", r"\bcaja\b", r"\bcambio\b",
    ],
    "03_Contratos": [
        r"\bcontrato\b", r"\bclausula\b", r"\bpartes\b", r"\bvigenci[ao]\b",
        r"\bobligaciones\b", r"\bterminacion\b", r"\bcedula\b.*\bfirma\b",
    ],
    "04_Identidad": [
        r"\brepublica de\b", r"\bc[eé]dula de ciudadania\b", r"\bpasaporte\b",
        r"\blicencia de conducir\b", r"\bfecha de nacimiento\b", r"\bfecha de expiracion\b",
    ],
    "05_Salud": [
        r"\bformula medica\b", r"\breceta\b", r"\bdiagnostico\b", r"\beps\b",
        r"\bmedicamento\b", r"\bexamen(es)? de laboratorio\b", r"\bhistoria clinica\b",
    ],
    "06_Bancario": [
        r"\bestado de cuenta\b", r"\bbanco\b", r"\bsaldo\b", r"\btransferencia\b",
        r"\bcuenta de ahorros\b", r"\bcuenta corriente\b", r"\bmovimientos\b",
    ],
    "07_Educacion": [
        r"\bcertificado\b", r"\bdiploma\b", r"\bnotas\b", r"\buniversidad\b",
        r"\bperiodo academico\b", r"\bmatricula\b",
    ],
    "08_Correspondencia": [
        r"\bcordial saludo\b", r"\bestimad[oa]\b", r"\batentamente\b",
        r"\breferencia\b", r"\basunto\b",
    ],
}
CATEGORIA_FALLBACK = "99_Sin_clasificar"

# --------------------------------------------------------------------------
# UTILIDADES DE TEXTO
# --------------------------------------------------------------------------

def normalizar(texto: str) -> str:
    """Minúsculas, sin acentos, espacios colapsados: comparación estable."""
    texto = unicodedata.normalize("NFKD", texto)
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    texto = texto.lower()
    texto = re.sub(r"[^a-z0-9\s]", " ", texto)
    return re.sub(r"\s+", " ", texto).strip()


def hash_archivo(ruta: Path) -> str:
    h = hashlib.sha256()
    with ruta.open("rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def distancia_hamming(a: imagehash.ImageHash, b: imagehash.ImageHash) -> int:
    return a - b


# --------------------------------------------------------------------------
# OCR
# --------------------------------------------------------------------------

def preprocesar(img: Image.Image) -> Image.Image:
    """Escala de grises + autocontraste + escalado: mejora la tasa de acierto."""
    img = img.convert("L")
    img = ImageOps.autocontrast(img)
    if max(img.size) < 1600:
        factor = 1600 / max(img.size)
        img = img.resize((int(img.width * factor), int(img.height * factor)),
                         Image.LANCZOS)
    return img


def extraer_texto(ruta: Path) -> str:
    """OCR local. Devuelve texto plano ('' si no hay texto legible)."""
    try:
        with Image.open(ruta) as img:
            # respeta orientación EXIF de fotos de móvil
            img = ImageOps.exif_transpose(img)
            texto = pytesseract.image_to_string(
                preprocesar(img), lang=IDIOMA_OCR, config="--psm 3"
            )
        return texto.strip()
    except Exception as exc:  # imagen corrupta, PDF renombrado, etc.
        logging.warning("OCR falló en %s: %s", ruta.name, exc)
        return ""


def huella_perceptual(ruta: Path) -> imagehash.ImageHash | None:
    try:
        with Image.open(ruta) as img:
            return imagehash.phash(ImageOps.exif_transpose(img))
    except Exception:
        return None


# --------------------------------------------------------------------------
# CLASIFICACIÓN
# --------------------------------------------------------------------------

@dataclass
class Resultado:
    categoria: str
    puntaje: int
    coincidencias: list[str]


def clasificar(texto_normalizado: str) -> Resultado:
    """Puntúa cada categoría y devuelve la ganadora (o el fallback)."""
    mejor, mejor_puntaje, mejores_hits = CATEGORIA_FALLBACK, 0, []

    for categoria, patrones in CATEGORIAS.items():
        hits = [p for p in patrones if re.search(p, texto_normalizado)]
        # más peso a categorías con varias coincidencias, premia diversidad
        puntaje = len(hits) * 10 + (5 if len(hits) >= 3 else 0)
        if puntaje > mejor_puntaje:
            mejor, mejor_puntaje, mejores_hits = categoria, puntaje, hits

    return Resultado(mejor, mejor_puntaje, mejores_hits)


# --------------------------------------------------------------------------
# PIPELINE
# --------------------------------------------------------------------------

@dataclass
class Registro:
    archivo: str
    estado: str          # movido | duplicado | sin_texto | error
    categoria: str
    detalle: str
    destino: str


class ClasificadorOCR:
    def __init__(self, entrada: Path, salida: Path, modo: str = "mover",
                 dry_run: bool = False):
        self.entrada = entrada
        self.salida = salida
        self.modo = modo            # "mover" | "copiar"
        self.dry_run = dry_run
        self.registros: list[Registro] = []

        # índices de duplicados
        self.vistos_sha: dict[str, Path] = {}
        self.vistos_phash: list[tuple[imagehash.ImageHash, Path]] = []
        self.vistos_texto: list[tuple[str, Path]] = []

    # -- duplicados ---------------------------------------------------------
    def es_duplicado(self, ruta: Path, sha: str,
                     phash: imagehash.ImageHash | None,
                     texto_norm: str) -> tuple[bool, str]:
        if sha in self.vistos_sha:
            return True, f"hash idéntico de {self.vistos_sha[sha].name}"

        if phash is not None:
            for otro, origen in self.vistos_phash:
                if distancia_hamming(phash, otro) <= UMBRAL_PHASH:
                    return True, f"imagen casi idéntica a {origen.name}"

        if len(texto_norm) >= MIN_CARACTERES:
            recorte = texto_norm[:LONGITUD_MAX_OCR]
            for otro, origen in self.vistos_texto:
                ratio = difflib.SequenceMatcher(None, recorte, otro).ratio()
                if ratio >= UMBRAL_TEXTO:
                    return True, f"texto {ratio:.0%} similar a {origen.name}"

        return False, ""

    def registrar_visto(self, ruta: Path, sha: str,
                        phash: imagehash.ImageHash | None,
                        texto_norm: str) -> None:
        self.vistos_sha[sha] = ruta
        if phash is not None:
            self.vistos_phash.append((phash, ruta))
        if len(texto_norm) >= MIN_CARACTERES:
            self.vistos_texto.append((texto_norm[:LONGITUD_MAX_OCR], ruta))

    # -- movimiento ---------------------------------------------------------
    def entregar(self, ruta: Path, categoria: str, nombre: str) -> Path:
        destino_dir = self.salida / categoria
        destino_dir.mkdir(parents=True, exist_ok=True)
        destino = destino_dir / nombre

        # evita sobrescribir: sufijo _1, _2, ...
        contador = 1
        while destino.exists():
            destino = destino_dir / f"{ruta.stem}_{contador}{ruta.suffix}"
            contador += 1

        if not self.dry_run:
            if self.modo == "copiar":
                shutil.copy2(ruta, destino)
            else:
                shutil.move(str(ruta), str(destino))
        return destino

    # -- bucle principal ----------------------------------------------------
    def ejecutar(self) -> None:
        archivos = sorted(
            p for p in self.entrada.rglob("*")
            if p.is_file() and p.suffix.lower() in EXTENSIONES
        )
        logging.info("Archivos encontrados: %d", len(archivos))

        for i, ruta in enumerate(archivos, 1):
            logging.info("[%d/%d] %s", i, len(archivos), ruta.name)
            try:
                sha = hash_archivo(ruta)
                phash = huella_perceptual(ruta)
                texto = extraer_texto(ruta)
                texto_norm = normalizar(texto)

                # 1) duplicado
                dup, motivo = self.es_duplicado(ruta, sha, phash, texto_norm)
                if dup:
                    destino = self.salida / "_Duplicados" / ruta.name
                    if not self.dry_run:
                        destino.parent.mkdir(parents=True, exist_ok=True)
                        if self.modo == "mover":
                            shutil.move(str(ruta), str(destino))
                    self.registros.append(
                        Registro(ruta.name, "duplicado", "-", motivo, str(destino)))
                    continue

                # 2) clasificación
                if len(texto_norm) < MIN_CARACTERES:
                    categoria, detalle = CATEGORIA_FALLBACK, "sin texto legible"
                    estado = "sin_texto"
                else:
                    res = clasificar(texto_norm)
                    categoria = res.categoria
                    estado = "movido"
                    detalle = (f"puntaje={res.puntaje} hits={','.join(res.coincidencias)}"
                               if res.coincidencias else "sin coincidencias")

                destino = self.entregar(ruta, categoria, ruta.name)
                self.registrar_visto(ruta, sha, phash, texto_norm)
                self.registros.append(
                    Registro(ruta.name, estado, categoria, detalle, str(destino)))

            except Exception as exc:
                logging.error("Error con %s: %s", ruta.name, exc)
                self.registros.append(
                    Registro(ruta.name, "error", "-", str(exc), "-"))

        self.escribir_reporte()

    # -- reporte ------------------------------------------------------------
    def escribir_reporte(self) -> None:
        marca = datetime.now().strftime("%Y%m%d_%H%M%S")
        ruta_csv = self.salida / f"reporte_ocr_{marca}.csv"
        if self.dry_run:
            ruta_csv = self.salida / f"reporte_ocr_{marca}_SIMULACION.csv"

        self.salida.mkdir(parents=True, exist_ok=True)
        with ruta_csv.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(["archivo", "estado", "categoria", "detalle", "destino"])
            for r in self.registros:
                w.writerow([r.archivo, r.estado, r.categoria, r.detalle, r.destino])

        conteo: dict[str, int] = {}
        for r in self.registros:
            conteo[r.estado] = conteo.get(r.estado, 0) + 1
        logging.info("Reporte: %s", ruta_csv)
        for estado, n in sorted(conteo.items()):
            logging.info("  %-10s %d", estado, n)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Clasificador OCR local de imágenes con detección de duplicados")
    ap.add_argument("-e", "--entrada", required=True, type=Path,
                    help="carpeta con las imágenes a procesar")
    ap.add_argument("-s", "--salida", required=True, type=Path,
                    help="carpeta raíz donde se crean las categorías")
    ap.add_argument("--modo", choices=["mover", "copiar"], default="mover",
                    help="mover (por defecto) o copiar los archivos")
    ap.add_argument("--dry-run", action="store_true",
                    help="simula sin mover ni copiar nada")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s | %(message)s",
    )

    if not args.entrada.is_dir():
        ap.error(f"La carpeta de entrada no existe: {args.entrada}")

    args.salida.mkdir(parents=True, exist_ok=True)
    ClasificadorOCR(args.entrada, args.salida, args.modo, args.dry_run).ejecutar()


if __name__ == "__main__":
    main()
