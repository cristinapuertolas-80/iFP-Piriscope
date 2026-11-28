"""Orquestador único de Piriscope (apartado 5.8 del diseño técnico).

Encadena ingesta → Silver → Gold → entrenamiento/inferencia, sin editar código (HU-11).
Etapas: ``ingesta`` (``src/ingest``), ``silver`` (``src/silver``), ``gold`` (``src/features``) y
``ml`` (``src/ml``: entrenamiento con ``experimento.py`` e inferencia con ``inferir.py``).

``--desde`` y ``--hasta`` delimitan la ingesta y Silver. Gold y ML trabajan sobre todo el histórico
disponible; la inferencia predice el último día disponible salvo que se indique ``--inferir-desde/--inferir-hasta``.

Si una etapa de Silver, Gold o ML falla, el pipeline se detiene (``--continuar`` lo evita).

``--reproducir`` levanta el producto desde cero con los datos archivados en Hugging Face (apartado «6 bis» del README):
Bronze archivado -> Silver, Silver -> Gold, modelo v1 -> predicciones y verificación, y el dashboard sobre la Gold
generada. Solo necesita ``HF_TOKEN`` de lectura en ``.env``.

Ejemplos::

    python run_pipeline.py --desde 2020-01-01 --hasta 2024-12-31 --etapas ingesta silver
    python run_pipeline.py --desde 2024-01-01 --hasta 2024-12-31 --fuentes aemet effis --subir-hf
    python run_pipeline.py --etapas gold ml                                  # Gold + predicciones del último día (modelo v1)
    python run_pipeline.py --etapas ml --descargar-modelos                   # baja v1 de Hugging Face y predice
    python run_pipeline.py --etapas ml --inferir-desde 2026-09-01 --inferir-hasta 2026-10-20
    python run_pipeline.py --etapas gold ml --ml-acciones entrenar inferir --version-modelo v2   # reentrenar
    python run_pipeline.py --etapas ml --subir-hf          # predecir, verificar y publicar las predicciones en Hugging Face
    python run_pipeline.py --reproducir                    # todo desde los datos archivados y abre el dashboard
    python run_pipeline.py --reproducir --sin-dashboard --inferir-desde 2026-11-01
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from datetime import date
from pathlib import Path

from src.ingest.common import configurar_logging, fecha_argumento

log = logging.getLogger("piriscope.pipeline")

ETAPAS = ("ingesta", "silver", "gold", "ml")
FUENTES = ("ine_cnig", "egif", "aemet", "effis")
ACCIONES_ML = ("entrenar", "inferir")
BLOQUEANTES = {"silver", "gold", "ml"}          # si fallan, las siguientes etapas no tienen sentido

# Configuración del modelo elegida (DEC-47). Cambiarla aquí cambia el nombre del modelo guardado.
ALGORITMO = "xgboost"
VARIANTES = ("con_fwi", "sin_fwi")              # principal y respaldo (DEC-48)
ANIO_DESDE = "2009"
EXCLUIR = ("viento",)
PARAMETROS = ("scale_pos_weight=1",)

#: Primer día D que predice `--reproducir` si no se indica `--inferir-desde` (el mismo que el README y evidencias.yml).
INFERIR_DESDE_REPRODUCIR = date(2026, 10, 1)


def etapa_ingesta(desde: date, hasta: date, fuentes: list[str], subir_hf: bool) -> bool:
    from src.ingest import aemet, effis, egif, hf_hub, ine_cnig

    ok = True
    for fuente in fuentes:
        log.info("=== Ingesta %s ===", fuente)
        try:
            if fuente == "aemet":
                run = aemet.ingestar(desde, hasta)
            elif fuente == "effis":
                run = effis.ingestar(desde, hasta)
            elif fuente == "egif":
                if not egif.localizar_ficheros():
                    log.warning("EGIF: no hay exportaciones en data/landing/egif/; se omite")
                    continue
                run = egif.ingestar()
            elif fuente == "ine_cnig":
                run = ine_cnig.ingestar(anio=hasta.year)
            else:  # pragma: no cover
                raise ValueError(fuente)
        except Exception:  # noqa: BLE001 - una fuente caída no debe parar las demás
            log.exception("La ingesta de %s ha fallado", fuente)
            ok = False
            continue
        log.info("%s: %s, %d ficheros, %d incidencias", fuente, run.estado,
                 len(run.ficheros), len(run.incidencias))
        if subir_hf:
            hf_hub.subir_ejecucion(run.dir)
    return ok


def etapa_silver(desde: date, hasta: date, subir_hf: bool) -> bool:
    from src.silver import hf_hub, pipeline, validacion

    try:
        pipeline.ejecutar(desde, hasta)
        v = validacion.validar()
        log.info("Validación Silver: %d comprobaciones, %d errores, %d avisos",
                 len(v.resultados), len(v.errores), len(v.avisos))
        if v.errores:
            log.error("Las tablas Silver no cumplen el modelo de datos (data/silver/informes/validacion.json)")
            return False
        if subir_hf:
            hf_hub.subir_silver()
    except Exception:  # noqa: BLE001 - se informa y el orquestador devuelve error
        log.exception("La etapa Silver ha fallado")
        return False
    return True


def etapa_gold() -> bool:
    """Variables derivadas y datasets de Gold (`python -m src.features`)."""
    from src.ml import config

    log.info("=== Gold: python -m src.features ===")
    r = subprocess.run([sys.executable, "-m", "src.features"], check=False)
    if r.returncode != 0:
        log.error("La etapa Gold ha fallado (código %d)", r.returncode)
        return False
    esperados = [config.DATASET_ENTRENAMIENTO, config.GOLD_DIR / "dataset_municipio_dia.parquet"]
    faltan = [str(p) for p in esperados if not Path(p).exists()]
    if faltan:
        log.error("Gold no ha generado: %s", ", ".join(faltan))
        return False
    return True


def resolver_modelos(models_dir: Path, version: str, principal: str | None, respaldo: str | None) -> tuple[str, str]:
    """Ids del modelo principal (con FWI) y de respaldo (sin FWI) de una versión guardada en `models_dir`."""
    from src.ml import inferir

    ids = [i for i in inferir.listar_modelos(models_dir) if i.startswith(f"{version}_")]

    def elegir(rol: str, explicito: str | None, marca: str) -> str:
        if explicito:
            return explicito
        candidatos = [i for i in ids if marca in i]
        if len(candidatos) != 1:
            raise ValueError(f"No encuentro un único modelo {rol} de la versión {version} en {models_dir} "
                             f"(candidatos: {candidatos or 'ninguno'}); indícalo con --modelo / --modelo-respaldo")
        return candidatos[0]

    return elegir("principal", principal, "_con_fwi"), elegir("de respaldo", respaldo, "_sin_fwi")


#: Script de verificación de las salidas de Gold (se movió de `src/ml/` a `scripts/`).
SCRIPT_VERIFICAR = Path(__file__).resolve().parent / "scripts" / "verificar_salidas.py"


def verificar_salidas(principal: str, respaldo: str) -> bool:
    """Ejecuta `scripts/verificar_salidas.py` sobre las salidas de Gold.

    Si el script no existe, la etapa falla: omitir la verificación en silencio dejaría pasar salidas sin comprobar
    (se puede desactivar a propósito con `--sin-verificar`).
    """
    from src.ml import config

    script = SCRIPT_VERIFICAR
    if not script.exists():
        log.error("No existe %s; no se pueden verificar las salidas (usa --sin-verificar para omitirlo)", script)
        return False
    cmd = [sys.executable, str(script), "--pred", str(config.PREDICCIONES_PARQUET),
           "--expl", str(config.EXPLICACIONES_PARQUET), "--dataset", str(config.GOLD_DIR / "dataset_municipio_dia.parquet"),
           "--models-dir", str(config.MODELS_DIR), "--modelo", principal, "--respaldo", respaldo]
    return subprocess.run(cmd, check=False).returncode == 0


def etapa_ml(acciones: list[str], version: str, principal: str | None, respaldo: str | None,
             sobrescribir_modelo: bool, inferir_desde: date | None, inferir_hasta: date | None,
             reemplazar: bool, ejemplo_dir: Path | None, verificar: bool, subir_hf: bool = False,
             descargar_modelos: bool = False) -> bool:
    from src.ml import config, experimento, hf_hub, inferir

    models_dir = Path(config.MODELS_DIR)
    if "entrenar" in acciones:
        log.info("=== ML: entrenamiento (%s, fase de desarrollo; no toca el test) ===", version)
        existentes = sorted(models_dir.glob(f"{version}_*.joblib"))
        if existentes and not sobrescribir_modelo:
            log.error("Ya existen modelos de la versión %s (%s). Usa otra --version-modelo o --sobrescribir-modelo",
                      version, ", ".join(p.name for p in existentes))
            return False
        argv = ["--algoritmo", ALGORITMO, "--variantes", *VARIANTES, "--anio-desde", ANIO_DESDE,
                "--excluir", *EXCLUIR, "--param", *PARAMETROS, "--version", version, "--guardar",
                "--models-dir", str(models_dir),
                "--salida", str(config.GOLD_DIR / f"informe_desarrollo_{version}.csv")]
        if experimento.main(argv) != 0:
            log.error("El entrenamiento ha fallado")
            return False
    if "inferir" in acciones:
        log.info("=== ML: inferencia batch D+1 y SHAP ===")
        if descargar_modelos:
            from src.ml import modelos_hf
            try:
                modelos_hf.descargar_modelos(version, models_dir)
            except Exception:  # noqa: BLE001 - se informa y la etapa falla
                log.exception("No se pudieron descargar de Hugging Face los modelos %s", version)
                return False
        try:
            modelo, modelo_respaldo = resolver_modelos(models_dir, version, principal, respaldo)
        except ValueError as e:
            log.error("%s", e)
            return False
        argv = ["--modelo", modelo, "--modelo-respaldo", modelo_respaldo, "--models-dir", str(models_dir)]
        if inferir_desde:
            argv += ["--desde", inferir_desde.isoformat()]
        if inferir_hasta:
            argv += ["--hasta", inferir_hasta.isoformat()]
        if reemplazar:
            argv.append("--reemplazar")
        if ejemplo_dir:
            argv += ["--ejemplo-dir", str(ejemplo_dir)]
        if inferir.main(argv) != 0:
            log.error("La inferencia ha fallado (revisa los mensajes anteriores)")
            return False
        if verificar and not verificar_salidas(modelo, modelo_respaldo):
            log.error("La verificación de las salidas ha encontrado problemas")
            return False
        if subir_hf:
            log.info("=== ML: publicación de las predicciones en Hugging Face ===")
            try:
                url = hf_hub.subir_gold()
            except Exception as e:  # noqa: BLE001 - se informa y la etapa devuelve error
                log.error("No se pudo publicar Gold en Hugging Face: %s", e)
                return False
            log.info("Gold publicado: %s", url)
    return True


def hay_token(escritura: bool = False) -> bool:
    """Comprueba el token de Hugging Face antes de empezar, para no fallar a mitad del pipeline."""
    from src.ingest import hf_hub

    try:
        hf_hub.exigir_token(escritura)
    except RuntimeError as e:
        log.error("%s", e)
        return False
    return True


def silver_desde_hf() -> bool:
    """Paso 1 de `--reproducir`: Bronze archivado en Hugging Face (raw/) -> Silver (`python -m src.silver --descargar-hf`)."""
    log.info("=== Silver: python -m src.silver --descargar-hf ===")
    r = subprocess.run([sys.executable, "-m", "src.silver", "--descargar-hf"], check=False)
    if r.returncode != 0:
        log.error("La etapa Silver ha fallado (código %d)", r.returncode)
        return False
    return True


#: Lanzador del dashboard (paso 4 de `--reproducir`).
SCRIPT_DASHBOARD = Path(__file__).resolve().parent / "run_dashboard.py"


def lanzar_dashboard() -> int:
    """Paso 4 de `--reproducir`: `run_dashboard.py --local` sobre la Gold generada. Se queda abierto hasta Ctrl+C."""
    log.info("=== Dashboard: run_dashboard.py --local (Ctrl+C para cerrarlo) ===")
    try:
        return subprocess.run([sys.executable, str(SCRIPT_DASHBOARD), "--local"], check=False).returncode
    except KeyboardInterrupt:
        log.info("Dashboard cerrado")
        return 0


def reproducir(args: argparse.Namespace) -> int:
    """Encadena los 4 pasos del apartado «6 bis» del README; se detiene en el primero que falle."""
    if not silver_desde_hf():
        return 1
    if not etapa_gold():
        return 1
    if not etapa_ml(["inferir"], args.version_modelo, args.modelo, args.modelo_respaldo, False,
                    args.inferir_desde or INFERIR_DESDE_REPRODUCIR, args.inferir_hasta,
                    args.reemplazar_predicciones, args.ejemplo_dir, not args.sin_verificar, descargar_modelos=True):
        return 1
    log.info("Pipeline reproducido: predicciones en data/gold/")
    if args.sin_dashboard:
        return 0
    return lanzar_dashboard()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Pipeline de Piriscope")
    p.add_argument("--desde", type=fecha_argumento, help="inicio de la ingesta y Silver")
    p.add_argument("--hasta", type=fecha_argumento, help="fin de la ingesta y Silver")
    p.add_argument("--etapas", nargs="+", choices=ETAPAS, help="por defecto, todas")
    p.add_argument("--fuentes", nargs="+", choices=FUENTES, default=list(FUENTES))
    p.add_argument("--subir-hf", action="store_true",
                   help="Subir a Hugging Face los originales (ingesta), data/silver (Silver) y las predicciones de Gold (ml)")
    ml = p.add_argument_group("etapa ml")
    ml.add_argument("--ml-acciones", nargs="+", choices=ACCIONES_ML, default=["inferir"],
                    help="por defecto solo inferir; añade `entrenar` para reentrenar y guardar un modelo nuevo")
    ml.add_argument("--version-modelo", default="v1", help="versión de los modelos a entrenar o a usar (por defecto v1)")
    ml.add_argument("--modelo", default=None, help="id del modelo principal (por defecto, el `con_fwi` de la versión)")
    ml.add_argument("--modelo-respaldo", default=None, help="id del modelo de respaldo (por defecto, el `sin_fwi`)")
    ml.add_argument("--sobrescribir-modelo", action="store_true",
                    help="permite entrenar encima de una versión de modelo que ya existe")
    ml.add_argument("--inferir-desde", type=fecha_argumento, help="primer día D a predecir (por defecto, el último disponible)")
    ml.add_argument("--inferir-hasta", type=fecha_argumento, help="último día D a predecir")
    ml.add_argument("--reemplazar-predicciones", action="store_true",
                    help="empieza de cero: descarta TODO el contenido anterior de predicciones y explicaciones")
    ml.add_argument("--ejemplo-dir", type=Path, default=None, help="carpeta para las figuras SHAP de ejemplo")
    ml.add_argument("--sin-verificar", action="store_true", help="no ejecutar verificar_salidas.py tras la inferencia")
    ml.add_argument("--descargar-modelos", action="store_true",
                    help="bajar antes de Hugging Face los modelos de --version-modelo a models/ (no hace falta reentrenar)")
    p.add_argument("--continuar", action="store_true", help="seguir con las etapas siguientes aunque falle Silver, Gold o ML")
    rep = p.add_argument_group("reproducir (apartado «6 bis» del README)")
    rep.add_argument("--reproducir", action="store_true",
                     help="todo desde los datos archivados en Hugging Face: Silver, Gold, predicciones con el modelo "
                          f"descargado (desde {INFERIR_DESDE_REPRODUCIR} salvo --inferir-desde) y el dashboard")
    rep.add_argument("--sin-dashboard", action="store_true", help="con --reproducir, no abrir el dashboard al terminar")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    configurar_logging(logging.DEBUG if args.verbose else logging.INFO)

    if args.reproducir:
        incompatibles = {"--etapas": args.etapas, "--desde": args.desde, "--hasta": args.hasta,
                         "--subir-hf": args.subir_hf, "--continuar": args.continuar,
                         "--sobrescribir-modelo": args.sobrescribir_modelo,
                         "--ml-acciones entrenar": "entrenar" in args.ml_acciones}
        usadas = [o for o, v in incompatibles.items() if v]
        if usadas:
            p.error(f"--reproducir no admite {', '.join(usadas)}: reproduce con los datos archivados, sin reentrenar ni publicar")
    elif args.sin_dashboard:
        p.error("--sin-dashboard solo tiene sentido con --reproducir")

    if args.inferir_desde and args.inferir_hasta and args.inferir_hasta < args.inferir_desde:
        p.error("--inferir-hasta debe ser posterior a --inferir-desde")
    if args.reproducir:
        return reproducir(args) if hay_token() else 2

    etapas = [e for e in ETAPAS if e in (args.etapas or ETAPAS)]          # siempre en el orden del pipeline
    if {"ingesta", "silver"} & set(etapas) and not (args.desde and args.hasta):
        p.error("--desde y --hasta son obligatorios para las etapas ingesta y silver")
    if args.desde and args.hasta and args.hasta < args.desde:
        p.error("--hasta debe ser posterior a --desde")

    infiere = "ml" in etapas and "inferir" in args.ml_acciones
    if args.subir_hf and ({"ingesta", "silver"} & set(etapas) or infiere) and not hay_token(escritura=True):
        return 2
    if args.descargar_modelos and infiere and not hay_token():
        return 2

    ok = True
    for etapa in etapas:
        if etapa == "ingesta":
            exito = etapa_ingesta(args.desde, args.hasta, args.fuentes, args.subir_hf)
        elif etapa == "silver":
            exito = etapa_silver(args.desde, args.hasta, args.subir_hf)
        elif etapa == "gold":
            exito = etapa_gold()
        else:
            exito = etapa_ml(args.ml_acciones, args.version_modelo, args.modelo, args.modelo_respaldo,
                             args.sobrescribir_modelo, args.inferir_desde, args.inferir_hasta,
                             args.reemplazar_predicciones, args.ejemplo_dir, not args.sin_verificar,
                             subir_hf=args.subir_hf, descargar_modelos=args.descargar_modelos)
        ok &= exito
        if not exito and etapa in BLOQUEANTES and not args.continuar:
            log.error("La etapa %s ha fallado: se detiene el pipeline (usa --continuar para seguir)", etapa)
            break
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
