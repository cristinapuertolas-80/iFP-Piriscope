"""Tests del orquestador: orden y parada de etapas, etapa Gold y etapa ML (entrenar / inferir).

No ejecutan nada real: sustituyen las etapas, el entrenamiento, la inferencia y los subprocesos.
"""
from types import SimpleNamespace

import pytest

import run_pipeline as rp
from src.ml import config, experimento, hf_hub, inferir


@pytest.fixture(autouse=True)
def token(monkeypatch):
    """Los tests no dependen de que el equipo tenga token (en CI no lo hay)."""
    monkeypatch.setenv("HF_TOKEN", "hf_prueba")


@pytest.fixture
def etapas(monkeypatch):
    """Sustituye las cuatro etapas por funciones que registran la llamada y devuelven `resultado[nombre]`."""
    llamadas, resultado = [], {"ingesta": True, "silver": True, "gold": True, "ml": True}

    def falsa(nombre):
        def f(*a, **k):
            llamadas.append(nombre)
            return resultado[nombre]
        return f

    for nombre in resultado:
        monkeypatch.setattr(rp, f"etapa_{nombre}", falsa(nombre))
    return llamadas, resultado


def test_las_etapas_se_ejecutan_en_el_orden_del_pipeline(etapas):
    llamadas, _ = etapas
    assert rp.main(["--etapas", "ml", "gold"]) == 0
    assert llamadas == ["gold", "ml"]


def test_las_fechas_solo_son_obligatorias_para_ingesta_y_silver(etapas):
    assert rp.main(["--etapas", "gold", "ml"]) == 0
    for e in ("ingesta", "silver"):
        with pytest.raises(SystemExit) as exc:
            rp.main(["--etapas", e])
        assert exc.value.code == 2


def test_si_falla_gold_no_se_ejecuta_ml_salvo_con_continuar(etapas):
    llamadas, resultado = etapas
    resultado["gold"] = False
    assert rp.main(["--etapas", "gold", "ml"]) == 1
    assert llamadas == ["gold"]
    llamadas.clear()
    assert rp.main(["--etapas", "gold", "ml", "--continuar"]) == 1
    assert llamadas == ["gold", "ml"]


def test_una_ingesta_fallida_no_detiene_silver(etapas):
    llamadas, resultado = etapas
    resultado["ingesta"] = False
    assert rp.main(["--desde", "2024-01-01", "--hasta", "2024-01-31", "--etapas", "ingesta", "silver"]) == 1
    assert llamadas == ["ingesta", "silver"]


def test_rangos_de_fechas_incoherentes(etapas):
    with pytest.raises(SystemExit):
        rp.main(["--desde", "2024-02-01", "--hasta", "2024-01-01", "--etapas", "silver"])
    with pytest.raises(SystemExit):
        rp.main(["--etapas", "ml", "--inferir-desde", "2024-02-01", "--inferir-hasta", "2024-01-01"])


# --- etapa gold ------------------------------------------------------------------------------------
def test_gold_exige_que_existan_los_dos_datasets(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "GOLD_DIR", tmp_path)
    monkeypatch.setattr(config, "DATASET_ENTRENAMIENTO", tmp_path / "dataset_entrenamiento.parquet")
    monkeypatch.setattr(rp.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0))
    assert rp.etapa_gold() is False                                   # no se ha generado nada
    (tmp_path / "dataset_entrenamiento.parquet").write_text("x")
    assert rp.etapa_gold() is False                                   # falta el dataset municipio-día
    (tmp_path / "dataset_municipio_dia.parquet").write_text("x")
    assert rp.etapa_gold() is True


def test_gold_falla_si_el_subproceso_falla(monkeypatch):
    monkeypatch.setattr(rp.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=3))
    assert rp.etapa_gold() is False


# --- etapa ml --------------------------------------------------------------------------------------
@pytest.fixture
def ml(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(config, "GOLD_DIR", tmp_path)
    reg = {"entrenar": [], "inferir": [], "verificar": [], "subidas": [], "verificacion_ok": True}

    def guardar_modelos(version):
        for variante in ("con_fwi", "sin_fwi"):
            mid = f"{version}_xgboost_{variante}-sin_viento-desde2009"
            (tmp_path / f"{mid}.joblib").write_text("x")
            (tmp_path / f"{mid}_umbrales.json").write_text("{}")

    def entrenar(argv):
        reg["entrenar"].append(argv)
        guardar_modelos(argv[argv.index("--version") + 1])
        return 0

    reg["guardar_modelos"] = guardar_modelos
    reg["codigo_inferir"] = 0
    monkeypatch.setattr(experimento, "main", entrenar)
    monkeypatch.setattr(inferir, "main", lambda argv: reg["inferir"].append(argv) or reg["codigo_inferir"])
    monkeypatch.setattr(rp, "verificar_salidas", lambda *a: reg["verificar"].append(a) or reg["verificacion_ok"])
    monkeypatch.setattr(hf_hub, "subir_gold", lambda **k: reg["subidas"].append(k) or "https://hf.co/commit/x")
    return reg


def valor(argv, opcion):
    return argv[argv.index(opcion) + 1]


def test_entrenar_usa_la_configuracion_de_dec47_y_no_toca_el_test(ml):
    assert rp.main(["--etapas", "ml", "--ml-acciones", "entrenar", "--version-modelo", "v2"]) == 0
    argv = ml["entrenar"][0]
    assert "--final" not in argv and "--guardar" in argv
    assert valor(argv, "--version") == "v2" and valor(argv, "--anio-desde") == "2009"
    assert "viento" in argv and "scale_pos_weight=1" in argv
    assert argv[argv.index("--variantes") + 1: argv.index("--variantes") + 3] == ["con_fwi", "sin_fwi"]
    assert valor(argv, "--salida").endswith("informe_desarrollo_v2.csv")      # no pisa el informe de desarrollo actual
    assert ml["inferir"] == []                                               # por defecto solo entrena lo pedido


def test_no_sobrescribe_modelos_existentes_salvo_que_se_pida(ml):
    ml["guardar_modelos"]("v2")
    assert rp.main(["--etapas", "ml", "--ml-acciones", "entrenar", "--version-modelo", "v2"]) == 1
    assert ml["entrenar"] == []
    assert rp.main(["--etapas", "ml", "--ml-acciones", "entrenar", "--version-modelo", "v2",
                    "--sobrescribir-modelo"]) == 0
    assert len(ml["entrenar"]) == 1


def test_inferir_resuelve_el_principal_y_el_respaldo(ml):
    ml["guardar_modelos"]("v1")
    assert rp.main(["--etapas", "ml"]) == 0
    argv = ml["inferir"][0]
    assert valor(argv, "--modelo") == "v1_xgboost_con_fwi-sin_viento-desde2009"
    assert valor(argv, "--modelo-respaldo") == "v1_xgboost_sin_fwi-sin_viento-desde2009"
    assert "--desde" not in argv and "--hasta" not in argv and "--reemplazar" not in argv   # último día


def test_inferir_pasa_el_rango_y_las_opciones(ml, tmp_path):
    ml["guardar_modelos"]("v1")
    assert rp.main(["--etapas", "ml", "--inferir-desde", "2026-09-01", "--inferir-hasta", "2026-10-20",
                    "--reemplazar-predicciones", "--ejemplo-dir", str(tmp_path / "ej")]) == 0
    argv = ml["inferir"][0]
    assert valor(argv, "--desde") == "2026-09-01" and valor(argv, "--hasta") == "2026-10-20"
    assert "--reemplazar" in argv and valor(argv, "--ejemplo-dir") == str(tmp_path / "ej")


def test_inferir_sin_modelos_falla_con_mensaje_claro(ml):
    assert rp.main(["--etapas", "ml"]) == 1
    assert ml["inferir"] == []
    with pytest.raises(ValueError, match="No encuentro un único modelo"):
        rp.resolver_modelos(config.MODELS_DIR, "v1", None, None)


def test_modelo_explicito_tiene_prioridad(ml):
    ml["guardar_modelos"]("v1")
    assert rp.main(["--etapas", "ml", "--modelo", "mio", "--modelo-respaldo", "suyo"]) == 0
    assert valor(ml["inferir"][0], "--modelo") == "mio" and valor(ml["inferir"][0], "--modelo-respaldo") == "suyo"


def test_entrenar_e_inferir_usan_el_modelo_recien_guardado(ml):
    assert rp.main(["--etapas", "ml", "--ml-acciones", "entrenar", "inferir", "--version-modelo", "v3"]) == 0
    assert valor(ml["inferir"][0], "--modelo").startswith("v3_")


def test_una_inferencia_con_codigo_distinto_de_cero_falla_y_no_verifica(ml):
    ml["guardar_modelos"]("v1")
    ml["codigo_inferir"] = 2
    assert rp.main(["--etapas", "ml"]) == 1
    assert ml["verificar"] == []


def test_la_verificacion_se_puede_omitir(ml):
    ml["guardar_modelos"]("v1")
    assert rp.main(["--etapas", "ml"]) == 0 and len(ml["verificar"]) == 1
    assert rp.main(["--etapas", "ml", "--sin-verificar"]) == 0 and len(ml["verificar"]) == 1


# --- publicación de Gold (DEC-52) ------------------------------------------------------------------
def test_subir_hf_publica_gold_despues_de_verificar(ml):
    ml["guardar_modelos"]("v1")
    assert rp.main(["--etapas", "ml", "--subir-hf"]) == 0
    assert len(ml["verificar"]) == 1 and len(ml["subidas"]) == 1


def test_sin_subir_hf_no_se_publica(ml):
    ml["guardar_modelos"]("v1")
    assert rp.main(["--etapas", "ml"]) == 0
    assert ml["subidas"] == []


def test_no_se_publica_si_falla_la_verificacion(ml):
    ml["guardar_modelos"]("v1")
    ml["verificacion_ok"] = False
    assert rp.main(["--etapas", "ml", "--subir-hf"]) == 1
    assert ml["subidas"] == []


def test_no_se_publica_si_falla_la_inferencia(ml):
    ml["guardar_modelos"]("v1")
    ml["codigo_inferir"] = 2
    assert rp.main(["--etapas", "ml", "--subir-hf"]) == 1
    assert ml["subidas"] == []


def test_no_se_publica_si_solo_se_entrena(ml):
    assert rp.main(["--etapas", "ml", "--ml-acciones", "entrenar", "--version-modelo", "v2", "--subir-hf"]) == 0
    assert ml["subidas"] == []


def test_un_fallo_de_la_subida_hace_fallar_la_etapa(ml, monkeypatch):
    ml["guardar_modelos"]("v1")

    def falla(**k):
        raise RuntimeError("acceso denegado")

    monkeypatch.setattr(hf_hub, "subir_gold", falla)
    assert rp.main(["--etapas", "ml", "--subir-hf"]) == 1


def test_con_sin_verificar_se_puede_publicar(ml):
    ml["guardar_modelos"]("v1")
    assert rp.main(["--etapas", "ml", "--subir-hf", "--sin-verificar"]) == 0
    assert ml["verificar"] == [] and len(ml["subidas"]) == 1
def test_el_script_de_verificacion_existe():
    # Se movió de src/ml/ a scripts/: si la ruta no existe, la verificación nunca llega a ejecutarse
    assert rp.SCRIPT_VERIFICAR.is_file()
    assert rp.SCRIPT_VERIFICAR.parent.name == "scripts"


def test_verificar_salidas_ejecuta_el_script_y_respeta_su_codigo(monkeypatch):
    llamadas = []

    def run(cmd, check=False):
        llamadas.append(cmd)
        return SimpleNamespace(returncode=resultado["codigo"])

    resultado = {"codigo": 0}
    monkeypatch.setattr(rp.subprocess, "run", run)
    assert rp.verificar_salidas("v1_a_con_fwi", "v1_a_sin_fwi") is True
    cmd = llamadas[0]
    assert cmd[1] == str(rp.SCRIPT_VERIFICAR)
    assert cmd[cmd.index("--modelo") + 1] == "v1_a_con_fwi" and cmd[cmd.index("--respaldo") + 1] == "v1_a_sin_fwi"
    resultado["codigo"] = 1
    assert rp.verificar_salidas("v1_a_con_fwi", "v1_a_sin_fwi") is False


def test_sin_script_de_verificacion_la_etapa_falla(monkeypatch, tmp_path):
    monkeypatch.setattr(rp, "SCRIPT_VERIFICAR", tmp_path / "no_existe.py")
    monkeypatch.setattr(rp.subprocess, "run", lambda *a, **k: pytest.fail("no debe ejecutarse"))
    assert rp.verificar_salidas("m", "r") is False


def test_descargar_modelos_antes_de_inferir(ml, monkeypatch):
    from src.ml import modelos_hf

    pedidas = []

    def descargar(version, destino):
        pedidas.append((version, destino))
        ml["guardar_modelos"](version)

    monkeypatch.setattr(modelos_hf, "descargar_modelos", descargar)
    assert rp.main(["--etapas", "ml", "--descargar-modelos"]) == 0
    assert pedidas and pedidas[0][0] == "v1"
    assert valor(ml["inferir"][0], "--modelo").startswith("v1_")


def test_si_falla_la_descarga_de_modelos_no_se_infiere(ml, monkeypatch):
    from src.ml import modelos_hf

    def falla(*a, **k):
        raise FileNotFoundError("sin modelos en el dataset")

    monkeypatch.setattr(modelos_hf, "descargar_modelos", falla)
    assert rp.main(["--etapas", "ml", "--descargar-modelos"]) == 1
    assert ml["inferir"] == []


# --- --reproducir (apartado «6 bis» del README) ----------------------------------------------------
@pytest.fixture
def pasos(monkeypatch):
    """Sustituye los 4 pasos de `--reproducir`; registra cada llamada y devuelve `resultado[paso]`."""
    llamadas, resultado = [], {"silver": True, "gold": True, "ml": True, "dashboard": 0}

    def falso(nombre):
        def f(*a, **k):
            llamadas.append((nombre, a, k))
            return resultado[nombre]
        return f

    monkeypatch.setattr(rp, "silver_desde_hf", falso("silver"))
    monkeypatch.setattr(rp, "etapa_gold", falso("gold"))
    monkeypatch.setattr(rp, "etapa_ml", falso("ml"))
    monkeypatch.setattr(rp, "lanzar_dashboard", falso("dashboard"))
    return llamadas, resultado


def test_reproducir_encadena_los_cuatro_pasos_en_orden(pasos):
    llamadas, _ = pasos
    assert rp.main(["--reproducir"]) == 0
    assert [n for n, *_ in llamadas] == ["silver", "gold", "ml", "dashboard"]
    _, a, k = llamadas[2]
    assert a[0] == ["inferir"] and a[1] == "v1"                     # solo inferir, con el modelo v1
    assert a[5] == rp.INFERIR_DESDE_REPRODUCIR and a[9] is True      # desde la fecha del README y verificando
    assert k == {"descargar_modelos": True}                          # baja el modelo y no publica


def test_reproducir_respeta_inferir_desde_y_sin_dashboard(pasos):
    llamadas, _ = pasos
    assert rp.main(["--reproducir", "--sin-dashboard", "--inferir-desde", "2026-11-01"]) == 0
    assert [n for n, *_ in llamadas] == ["silver", "gold", "ml"]
    assert str(llamadas[2][1][5]) == "2026-11-01"


@pytest.mark.parametrize("falla", ["silver", "gold", "ml"])
def test_reproducir_se_detiene_en_el_primer_paso_que_falla(pasos, falla):
    llamadas, resultado = pasos
    resultado[falla] = False
    assert rp.main(["--reproducir"]) == 1
    orden = ["silver", "gold", "ml"]
    assert [n for n, *_ in llamadas] == orden[: orden.index(falla) + 1]


def test_reproducir_devuelve_el_codigo_del_dashboard(pasos):
    _, resultado = pasos
    resultado["dashboard"] = 2
    assert rp.main(["--reproducir"]) == 2


@pytest.mark.parametrize("extra", [["--etapas", "gold"], ["--desde", "2024-01-01"], ["--subir-hf"], ["--continuar"],
                                   ["--ml-acciones", "entrenar", "inferir"], ["--sobrescribir-modelo"]])
def test_reproducir_rechaza_opciones_incompatibles(pasos, extra):
    with pytest.raises(SystemExit) as exc:
        rp.main(["--reproducir", *extra])
    assert exc.value.code == 2
    assert pasos[0] == []


def test_sin_dashboard_exige_reproducir(pasos):
    with pytest.raises(SystemExit) as exc:
        rp.main(["--etapas", "gold", "--sin-dashboard"])
    assert exc.value.code == 2


def test_silver_desde_hf_ejecuta_la_cli_de_silver_y_respeta_su_codigo(monkeypatch):
    cmds = []
    codigo = {"valor": 0}

    def run(cmd, **k):
        cmds.append(cmd)
        return SimpleNamespace(returncode=codigo["valor"])

    monkeypatch.setattr(rp.subprocess, "run", run)
    assert rp.silver_desde_hf() is True
    assert cmds[0][1:] == ["-m", "src.silver", "--descargar-hf"]
    codigo["valor"] = 3
    assert rp.silver_desde_hf() is False


def test_lanzar_dashboard_usa_la_gold_local(monkeypatch):
    cmds = []
    monkeypatch.setattr(rp.subprocess, "run", lambda cmd, **k: cmds.append(cmd) or SimpleNamespace(returncode=0))
    assert rp.lanzar_dashboard() == 0
    assert cmds[0][1:] == [str(rp.SCRIPT_DASHBOARD), "--local"]
    assert rp.SCRIPT_DASHBOARD.exists()


def test_cerrar_el_dashboard_con_ctrl_c_no_es_un_error(monkeypatch):
    def run(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(rp.subprocess, "run", run)
    assert rp.lanzar_dashboard() == 0


# --- validación de entradas ------------------------------------------------------------------------
@pytest.fixture
def sin_token(monkeypatch):
    import huggingface_hub

    monkeypatch.setenv("HF_TOKEN", "")
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: None)


@pytest.mark.parametrize("opcion", ["--desde", "--hasta", "--inferir-desde", "--inferir-hasta"])
@pytest.mark.parametrize("fecha, motivo", [("2024-02-31", "no existe"), ("2024-13-01", "no existe"),
                                           ("31/12/2024", "no es válida"), ("ayer", "no es válida")])
def test_fecha_imposible_da_un_mensaje_claro(etapas, capsys, opcion, fecha, motivo):
    with pytest.raises(SystemExit) as exc:
        rp.main(["--etapas", "gold", opcion, fecha])
    assert exc.value.code == 2
    assert (f"La fecha «{fecha}» {motivo}. Introduce una fecha real con el formato AAAA-MM-DD."
            in capsys.readouterr().err)
    assert etapas[0] == []


@pytest.mark.parametrize("argv", [["--reproducir"], ["--etapas", "ml", "--descargar-modelos"],
                                  ["--etapas", "ml", "--subir-hf"],
                                  ["--etapas", "silver", "--desde", "2024-01-01", "--hasta", "2024-01-31", "--subir-hf"]])
def test_sin_token_no_se_ejecuta_nada(etapas, pasos, sin_token, caplog, argv):
    assert rp.main(argv) == 2
    assert etapas[0] == [] and pasos[0] == []
    assert "Falta HF_TOKEN" in caplog.text


def test_el_token_solo_se_exige_si_hace_falta(etapas, sin_token):
    assert rp.main(["--etapas", "gold", "ml"]) == 0
    assert rp.main(["--etapas", "gold", "--subir-hf", "--descargar-modelos"]) == 0     # Gold no usa Hugging Face


def test_la_sesion_de_hugging_face_vale_para_leer_pero_no_para_subir(etapas, sin_token, monkeypatch):
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "get_token", lambda: "hf_sesion")
    assert rp.main(["--etapas", "ml", "--descargar-modelos"]) == 0
    assert rp.main(["--etapas", "ml", "--subir-hf"]) == 2


@pytest.mark.parametrize("opcion", ["--descargar-hf", "--subir-hf"])
def test_silver_sin_token_falla_antes_de_procesar(sin_token, monkeypatch, caplog, opcion):
    from src.silver import __main__ as silver
    from src.silver import hf_hub as silver_hf
    from src.silver import pipeline

    llamadas = []
    monkeypatch.setattr(silver_hf, "descargar_bronze", lambda *a: llamadas.append("descargar"))
    monkeypatch.setattr(pipeline, "ejecutar", lambda *a: llamadas.append("ejecutar"))
    assert silver.main([opcion]) == 2
    assert llamadas == [] and "Falta HF_TOKEN" in caplog.text


@pytest.mark.parametrize("argv", [["--desde", "2024-02-31"], ["--hasta", "ayer"]])
def test_silver_rechaza_fechas_imposibles(capsys, argv):
    from src.silver import __main__ as silver

    with pytest.raises(SystemExit):
        silver.main(argv)
    assert "Introduce una fecha real" in capsys.readouterr().err
