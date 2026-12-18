import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""

    """)


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Cargado y preprocesamiento de los datos
    ### 1.1. Inspeccion de EXIST 2021 y 2022

    Se puede observar que para la subtarea 1.1 de 2025, los datos disponibles de 2021 y 2022 son identicos ya que ambos datasets contienen los mismos archivos de 2021, verificable con el hash de los archivos. Es por ello que solo se cargara los datos de 2021.
    """)


@app.cell
def _():
    from pathlib import Path

    EXIST_2021 = (Path("2021 EXIST"), [Path("test") / "EXIST2021_test_labeled.tsv",
        Path("training") / "EXIST2021_training.tsv"])
 
    EXIST_2022 = (Path("2022 EXIST") / "EXIST 2022 Dataset" / "training", 
                  ["EXIST2021_test.tsv", "EXIST2021_training.tsv"])
    return EXIST_2021, EXIST_2022, Path


@app.cell
def _(EXIST_2021, EXIST_2022, Path):
    import hashlib

    def compare_sha256(f1_path: Path, f2_path: Path) -> bool:
        with open(f1_path, "rb") as f1, open(f2_path, "rb") as f2:
            f1_sha256 = hashlib.file_digest(f1, "sha256").hexdigest()
            f2_sha256 = hashlib.file_digest(f2, "sha256").hexdigest()
            return f1_sha256 == f2_sha256


    c2021 = [EXIST_2021[0] / path for path in EXIST_2021[1]]
    c2022 = [EXIST_2022[0] / path for path in EXIST_2022[1]]

    for (file2021, file2022) in zip(c2021, c2022):
        sha = compare_sha256(file2021, file2022)
        print(file2021, "<==>", file2022, ": ", sha)
    return (compare_sha256,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 1.2. Inspeccion de EXIST 2023, 2024 y 2025

    A diferencia de 2021 y 2022, cuyos archivos eran identicos byte a byte, los datos de 2023, 2024 y 2025 no coinciden a nivel de archivo ya que el esquema de anotacion evoluciona (2024 anade columnas de anotadores, 2025 divide labels_task1 en labels_task1_1/1_2/1_3). Sin embargo, los tweets son los mismos (mismos ids, idioma, texto y split), lo cual se puede comprobar con el hash de los archivos y, cuando este difiere, comparando el contenido de los tweets.
    """)


@app.cell
def _(Path):
    EXIST_2023 = (Path("2023 EXSIT"),
        [Path("test") / "EXIST2023_test_clean.json",
         Path("dev") / "EXIST2023_dev.json",
         Path("training") / "EXIST2023_training.json"])

    EXIST_2024 = (Path("2024 EXIST") / "EXIST 2024 Tweets Dataset",
        [Path("test") / "EXIST2023_test_clean.json",
         Path("dev") / "EXIST2024_dev.json",
         Path("training") / "EXIST2024_training.json"])

    EXIST_2025 = (Path("2025 EXIST") / "EXIST 2025 Tweets Dataset",
        [Path("test") / "EXIST2025_test_clean.json",
         Path("dev") / "EXIST2025_dev.json",
         Path("training") / "EXIST2025_training.json"])

    EXIST_BY_YEAR = {"2023": EXIST_2023, "2024": EXIST_2024, "2025": EXIST_2025}
    SPLITS = ["test", "dev", "training"]
    TWEET_FIELDS = ("id_EXIST", "lang", "tweet", "split")
    return EXIST_2025, EXIST_BY_YEAR, SPLITS, TWEET_FIELDS


@app.cell
def _(EXIST_BY_YEAR, Path, SPLITS, TWEET_FIELDS, compare_sha256):
    import json

    def compare_json(f1_path: Path, f2_path: Path):
        with open(f1_path, encoding="utf-8") as f1, open(f2_path, encoding="utf-8") as f2:
            f1_json = json.load(f1)
            f2_json = json.load(f2)

            if f1_json.keys() != f2_json.keys():
                return False
            return all(all(f1_json[k][field] == f2_json[k][field] 
                for field in TWEET_FIELDS) for k in f1_json)


    for year_a, year_b in [("2023", "2024"), ("2024", "2025"), ("2023", "2025")]:
        (dir_a, files_a), (dir_b, files_b) = EXIST_BY_YEAR[year_a], EXIST_BY_YEAR[year_b]

        for split, file_a, file_b in zip(SPLITS, files_a, files_b):
            path_a, path_b = dir_a / file_a, dir_b / file_b
            sha_comp = compare_sha256(path_a, path_b)
            content = compare_json(path_a, path_b)

            print(f"{year_a} vs {year_b} [{split}]: ", 
                  f"hash={sha_comp},", f"tweets={content}")
    return (json,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 1.3 Control de calidad de los datos de 2021 y 2025

    Ahora, solo cargamos 2021 y 2025 ya que 2022 es el mismo dato que 2021 y 2023,2024 tienen los mismos tuits que 2025. Antes de mezclarlos hay que limpiar 2021. Para ello, definimos `dedup_key`, que elimina URL, menciones, mayusculas y puntuacion para detectar duplicados y solapes en los datos de 2021 y 2025.
    """)


@app.cell
def _():
    import html
    import re

    def dedup_key(text: str) -> str:
        t = html.unescape(str(text)).lower()
        t = re.sub(r"(?:https?://|www\.)\S+|@\w+", " ", t)
        return re.sub(r"\W+", " ", t).strip()

    return dedup_key, html, re


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    En 2021 hay duplicados internos y 9 claves con etiquetas contradictorias: se descartan todas las copias de una clave conflictiva y se conserva la primera del resto. Ademas, cualquier texto de 2021 que aparezca en train/dev/test de 2025 se elimina: prevalece la etiqueta 2025 y asi no se filtra informacion del conjunto objetivo. Los duplicados dentro de 2025 no se tocan, porque son el dato oficial.
    """)


@app.cell
def _(EXIST_2021, EXIST_2025, dedup_key, json):
    import pandas as pd

    # cargar el dataset TSV de 2021 como un dataframe. Cargamos id 
    # como texto para no perder los ceros iniciales del formato
    df_2021 = pd.concat([pd.read_csv(EXIST_2021[0] / p, sep="\t",
        dtype={"id": str}).assign(origen=p.parent.name)
        for p in EXIST_2021[1]], ignore_index=True)

    # puesto que 2021 tiene un solo anotador, su etiqueta dura se 
    # convierte directamente en p_yes.
    df_2021["p_yes"] = (df_2021["task1"].str.strip() == "sexist").astype(float)
    df_2021["key"] = df_2021["text"].map(dedup_key)

    def load_json_frame(path):
        with open(path, encoding="utf-8") as f:
            return pd.DataFrame(json.load(f).values())

    # cargar los datos de 2025 procedentes de un JSON
    df_2025 = pd.concat([load_json_frame(EXIST_2025[0] / p)
        .assign(origen=p.parent.name) 
        for p in EXIST_2025[1]], ignore_index=True)
    df_2025["key"] = df_2025["tweet"].map(dedup_key)  

    # ahora, calculamos la misma clave que en 2021 para poder comparar
    # los datos de 2021 y 2025. Se calculan las claves con YES y NO a 
    # la vez ya que no hay etiqueta fiable
    n0 = len(df_2021)
    grp = df_2021.groupby("key").p_yes.agg(["nunique", "size"])
    conflict = set(grp[grp["nunique"] > 1].index)  
    df_2021 = df_2021[~df_2021.key.isin(conflict)].drop_duplicates("key", keep="first")
    n1 = len(df_2021)

    # finalmente obtenemos los textos de 2021 que también aparecen en 2025
    # para calcular los duplicados y fugas
    keys25 = set(df_2025["key"])
    fugas = set(df_2021.key) & keys25
    df_2021 = df_2021[~df_2021.key.isin(keys25)].reset_index(drop=True)
    n2 = len(df_2021)
    return conflict, df_2021, df_2025, fugas, n0, n1, n2, pd


@app.cell
def _(conflict, df_2021, fugas, n0, n1, n2):
    print(f"2021 inicial={n0} | sin duplicados={n1} | sin solape con 2025={n2}")
    print(f"Eliminadas: {n0 - n2} filas ({len(conflict)} claves conflictivas, {len(fugas)} claves con fuga)")
    print(df_2021.groupby(["origen"]).p_yes.agg(["size", "mean"]).round(3))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 1.4 Etiqueta blanda de 2025 y comprobacion con el gold

    La subtarea 1.1 de 2025 se evalua con etiqueta blanda, de manera que cada tweet tiene 6 anotadores y `p_yes` es la fraccion que voto ``YES``. Asi se conserva el desacuerdo (los empates 3-3 no se descartan). Comprobamos que nuestro calculo coincide con el gold blando oficial antes de usarlo.
    """)


@app.cell
def _(Path, df_2025, json):
    import numpy as np

    # el conjunto de test no tiene votos asi que se marca con 6 
    # anotadores y p_yes vacio
    votes = df_2025["labels_task1_1"]
    df_2025["n_ann"] = votes.map(lambda v: len(v) if isinstance(v, list) else 6)
    df_2025["n_yes"] = votes.map(lambda v: sum(x == "YES" for x in v) 
        if isinstance(v, list) else np.nan)
    df_2025["p_yes"] = df_2025["n_yes"] / df_2025["n_ann"]
    GOLDS25 = Path("2025 EXIST") / "evaluation" / "golds"

    for split_name in ["training", "dev"]:
        # cargar el gold standard correspondiente en JSON
        fname = f"EXIST2025_{split_name}_task1_1_gold_soft.json"
        with open(GOLDS25 / fname, encoding="utf-8") as fh:
            gold = { g["id"]: g["value"].get("YES", 0.0) 
                for g in json.load(fh) }

        # calcular diff del calculo y gold
        mask = df_2025["origen"] == split_name
        diff = (df_2025.loc[mask, "id_EXIST"].map(gold)
            - df_2025.loc[mask, "p_yes"]).abs().max()
        print(f"{split_name}: max diff vs gold blando = {diff}")
    print(df_2025.groupby(["origen", "lang"]).p_yes.agg(["size", "mean"]).round(3))
    return (np,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 1.5 Limpieza de texto para el modelo

    Antes se definio la funcion `dedup_key` para limpieza, pero solo servia para detectar solapes. El texto de entrenamiento se limpia de otra forma, conservando mayusculas, acentos y emojis, y solo se normaliza el ruido de la plataforma (entidades HTML, URLs, menciones, hashtags con camelCase, letras repetidas y frases pegadas). Las URL y `@usuario` quedan como marcadores porque que un tweet sea una respuesta o solo un enlace tambien es senal.
    """)


@app.cell
def _(re):
    import unicodedata

    # reglas de limpieza en forma de regular expressions. Se conserva lo que un 
    # tokenizer entiende y se normaliza solo ruido de plataforma (las funciones 
    # estan en la celda siguiente)
    URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.I)
    MENTION_RE = re.compile(r"@\w+")
    MENTIONS_RE = re.compile(r"(?:@usuario\s*){2,}")
    HASHTAG_RE = re.compile(r"#(\w+)")
    CAMEL_RE = re.compile(r"(?<=[a-záéíóúñü])(?=[A-ZÁÉÍÓÚÑÜ])|(?<=[A-ZÁÉÍÓÚÑÜ])(?=[A-ZÁÉÍÓÚÑÜ][a-záéíóúñü])")
    GLUED_SENT = re.compile(r"(?<=[a-záéíóúñü]{2}[.!?])(?=[A-ZÁÉÍÓÚÑ¿¡])")
    REPEAT_RE = re.compile(r"(\w)\1{3,}")
    INVISIBLE = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u200e\u200f\u2060\ufeff"), None)
    return (
        CAMEL_RE,
        GLUED_SENT,
        HASHTAG_RE,
        INVISIBLE,
        MENTIONS_RE,
        MENTION_RE,
        REPEAT_RE,
        URL_RE,
        unicodedata,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Ahora definimos la funcion de limpieza para el texto:
    """)


@app.cell
def _(
    CAMEL_RE,
    GLUED_SENT,
    HASHTAG_RE,
    INVISIBLE,
    MENTIONS_RE,
    MENTION_RE,
    REPEAT_RE,
    URL_RE,
    html,
    re,
    unicodedata,
):
    def split_hashtag(match):
        # Es importante segmentar los hashtags para obtener informacion
        # relevante. Un ejemplo de ello: #NiUnaMenos -> Ni Una Menos
        return " ".join(CAMEL_RE.sub(" ",
            match.group(1).replace("_", " ")).split())


    def clean_tweet(text):
        # La funcion realiza los siguientes pasos:
        # (1) convertir entidades HTML ("&lt;", "&gt;", "&amp;") 
        #     a sus caracteres correspondienetes ("<", ">", "&").
        # (2) unificar los acentos (NFC).
        # (3) eliminar caracteres invisibles (\u200b, \ufeff, ...)
        # (4) normalizar espacios, tabulaciones y saltos a un espacio.
        # (5) URL pasan a "http" para identificarlas.
        # (6) separar los hashtags cuando estan pegado a una palabra.
        # (7) cada mencion pasa al token "@usuario"
        # (8) una cadena de respuestas se colapsa en una sola mencion.
        # (9) normalizar hashtags a palabras.
        # (10) reinsertar el espacio perdido en frases pegadas.    
        # (11) letras repetidas 4 o mas veces se reducen a 3, 
        #      conservando enfasis de la expresion.
        # (12) colapsar espacios y recortar los extremos.
        t = html.unescape(str(text))
        t = unicodedata.normalize("NFC", t)
        t = t.translate(INVISIBLE)
        t = re.sub(r"[\r\n\t]+", " ", t)
        t = URL_RE.sub(" http ", t)
        t = re.sub(r"(?<=\w)(?=#)", " ", t)
        t = MENTION_RE.sub("@usuario", t)
        t = MENTIONS_RE.sub("@usuario ", t)
        t = HASHTAG_RE.sub(split_hashtag, t)
        t = GLUED_SENT.sub(" ", t)
        t = REPEAT_RE.sub(lambda m: m.group(1) * 3, t)
        return re.sub(r"\s+", " ", t).strip()

    return (clean_tweet,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Aplicamos la funcion de limpieza a ambos conujuntos y obtenemos datos sobre la limpieza y algunos ejemplos de antes/despues de aplcar la funcion:
    """)


@app.cell
def _(clean_tweet, df_2021, df_2025):
    df_2021["text_clean"] = df_2021["text"].map(clean_tweet)
    df_2025["text_clean"] = df_2025["tweet"].map(clean_tweet)


@app.cell
def _(GLUED_SENT, clean_tweet, df_2021, df_2025, pd):
    # estadisticas para justificar cada regla de limpieza.
    all_raw = pd.concat([df_2021["text"], df_2025["tweet"]], ignore_index=True)
    print("con &amp;/&gt;/&lt;:", all_raw.str.contains(r"&(?:amp|gt|lt);").mean().round(3))
    print("con URL:", all_raw.str.contains(r"https?://").mean().round(3))
    print("con @mencion:", all_raw.str.contains("@").mean().round(3))
    print("con hashtag:", all_raw.str.contains("#").mean().round(3))
    print("frases pegadas 2021:", df_2021["text"].str.contains(GLUED_SENT).mean().round(3))
    print("frases pegadas 2025:", df_2025["tweet"].str.contains(GLUED_SENT).mean().round(3))
    print("vacíos tras limpiar:", int((df_2021["text_clean"] == "").sum() + (df_2025["text_clean"] == "").sum()), "\n")

    # mostrar ejemplos de la limpieza sobre datos reales
    demo_raw = list(df_2021.loc[df_2021.language == "es", "text"].sample(2, random_state=3))
    demo_raw += list(df_2025.loc[df_2025.lang == "es", "tweet"].sample(2, random_state=3))
    for raw in demo_raw:
        print("RAW  :", str(raw)[:160].replace("\n", " "))
        print("CLEAN:", clean_tweet(raw)[:160], "\n")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 1.6 Inspeccion visual: desacuerdo entre anotadores

    A diferencia de 2021 que hay un solo anotador y etiqueta dura, en 2025 cada tweet tiene 6 votos. Resulta interesante visualizar por tanto cuanto discrepan dichos anotadores con dos graficos diferentes sobre el conjunto train de 2025.
    """)


@app.cell
def _(df_2025):
    import matplotlib.pyplot as plt

    # Solo train de 2025: dev se usa solo para informar y el test no tiene votos.
    train25 = df_2025[df_2025["origen"] == "training"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))

    # Panel izquierdo: numero de anotadores que dijeron YES (son 6 por tweet).
    for lang, c in [("es", "#393E46"), ("en", "#948979")]:
        x = (train25.loc[train25.lang == lang, "p_yes"].mul(6).round().astype(int)
             .value_counts(normalize=True).sort_index())
        # Las barras de EN se desplazan para que no tapen a las de ES.
        ax[0].bar(x.index + (0.2 if lang == "en" else -0.2), x.values,
                  width=0.4, label=lang.upper(), color=c)

    ax[0].set(xlabel="anotadores que dicen YES", ylabel="proporcion de tweets",
        title="EXIST 2025 train: votos por tweet")
    ax[0].legend()

    # Panel derecho: con 6 anotadores hay 4 combinaciones: 3-3, 4-2, 5-1 y 6-0.
    votos_yes = train25.p_yes.mul(6).round().astype(int)
    mayoria = votos_yes.map(lambda v: max(v, 6 - v))
    etiquetas = {3: "3-3", 4: "4-2", 5: "5-1", 6: "6-0"}
    conteos = mayoria.map(etiquetas).value_counts().reindex(["3-3", "4-2", "5-1", "6-0"])
    ax[1].bar(conteos.index, conteos.values, width=0.6, color="#393E46")
    ax[1].set(xlabel="votos (mayoria-minoria)", ylabel="tweets",
              title="Nivel de acuerdo entre anotadores")
    plt.tight_layout()
    fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    El primer grafico, que se muestra a la izquierda, muestra el numero de anotadores (de 0 a 6) que dicen YES, separado por idioma. Si la etiqueta dura resumiera bien el dato, la distribucion estaria muy concentrada en los extremos (0 o 6), pero vemos que no es asi. Por otro lado, para el segundo grafico que se muestra a la derecha se muestra el nivel de acuerdo, que es la frecuencia de distribuciones de votos (mayoria-minoria) de los votos de los 6 anotadores.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 1.7 Etiqueta blanda, etiqueta dura y folds

    Como sabemos, de los 6 anotadores sale `p_yes` (fraccion de YES) y la etiqueta dura `hard` es YES si `p_yes > 0.5`, NO si `< 0.5`, y queda vacia en el empate 3-3. El problema es que el **12,4 % del train** son empates 3-3 (como se comprueba en la siguiente celda). Si entrenaramos solo con `hard`, perderiamos justo los tweets mas ambiguos, que son los que mas informacion dan sobre el desacuerdo. Por eso el modelo entrena con `p_yes`, que conserva el 100 % del train, mientras que `hard` se guarda solo como referencia.

    Por otro lado, al separar train para validar, un tweet repetido o una variante suya podia quedar en entrenamiento y en validacion a la vez, lo cual filtra informacion y da una estimacion optimista. Ademas, un reparto al azar cambia la proporcion de idiomas y de ``NO/empate/YES`` en cada parte.

    Para arreglar esto, usamos `StratifiedGroupKFold`, de modo que estratifica por `idioma (NO / empate / YES)`, para que cada fold tenga la misma mezcla y agrupa por `key` (la `dedup_key` de 1.3), para que un duplicado nunca este a los dos lados. Como nota, Fold 0 queda reservado para la validacion de los transformers y los folds se reutilizan despues en la validacion cruzada del baseline.
    """)


@app.cell
def _(df_2021, df_2025, np):
    from sklearn.model_selection import StratifiedGroupKFold

    # hard se establece cuando existe mayoria, los empates se dejan vacios.
    # p_yes los conserva para entrenar con etiqueta blanda. Luego, el numero
    # de anotadores de 2021 se pone a 1 por compatibilidad.
    for frame in (df_2021, df_2025):
        frame["hard"] = np.where(frame["p_yes"] > 0.5, "YES",
            np.where(frame["p_yes"] < 0.5, "NO", None))
    df_2021["n_ann"] = 1

    # Ahora, estratificamos por idioma (NO/empate/YES) 
    # mantiniendo la mezcla de clases e idiomas en cada fold.
    train_mask = df_2025["origen"] == "training"
    strata = (df_2025.loc[train_mask, "lang"] + "_"
        + np.sign(df_2025.loc[train_mask, "p_yes"] - 0.5).astype(int).astype(str))

    # ahora agrupamos por key evitando que un duplicado detectado 
    # en 1.3 caiga en train y validacion a la vez.
    df_2025["fold"] = -1
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)
    it = sgkf.split(df_2025[train_mask], strata,
        groups=df_2025.loc[train_mask, "key"])

    for fold_i, (_, idx) in enumerate(it):
        df_2025.loc[df_2025[train_mask].index[idx], "fold"] = fold_i
    pc = (df_2025.loc[train_mask, "p_yes"] == 0.5).mean().round(3)
    print(f"Empates 3-3 en train: {pc*100}%")
    return (train_mask,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 1.8 Guardado de los datasets procesados

    Los cuatro CSV se escriben en `data/processed/` con el esquema que leen `solved/02_baseline.py` y `solved/03_transformers.py`: `id`, `lang`, `text` (el texto limpio de 1.5), `text_raw` (el original), `p_yes`, `n_ann`, `hard` y, solo en train, `fold`.

    - `train25.csv`: train de 2025 con su fold.
    - `dev25.csv`: dev de 2025; solo sirve para informar, no para elegir epocas.
    - `test25.csv`: test de 2025 sin etiquetas (no existen).
    - `extra21.csv`: 2021 despues de quitar duplicados y fugas en 1.3; conserva `platform` para la ablacion Twitter vs Gab.
    """)


@app.cell
def _(Path, df_2021, df_2025, pd, train_mask):
    def to_guide(frame, fold=False):
        # renombrar las columnas a un formato mas limpio
        out = frame.rename(columns={"id_EXIST": "id", 
            "text_clean": "text", "tweet": "text_raw"})
        cols = ["id", "lang", "text", "text_raw", "p_yes", "n_ann", "hard"]
        return out[cols + (["fold"] if fold else [])]

    # crear directorio y renombrar columnas
    # despues exportar datos 2025 a CSV
    OUT = Path("data/processed")
    OUT.mkdir(parents=True, exist_ok=True)
    to_guide(df_2025[train_mask], fold=True).to_csv(OUT / "train25.csv", index=False)
    to_guide(df_2025[df_2025["origen"] == "dev"]).to_csv(OUT / "dev25.csv", index=False)
    to_guide(df_2025[df_2025["origen"] == "test"])[["id", "lang", "text",
        "text_raw"]].to_csv(OUT / "test25.csv", index=False)

    # cambiar nomre de columnas a los datos de 2021 y exportarlos a CSV
    extra = df_2021.rename(columns={"source": "platform", "language": "lang"})
    extra["text"] = extra["text_clean"]
    extra[["id", "lang", "platform", "text", "p_yes", "n_ann", "hard"]].to_csv(
        OUT / "extra21.csv", index=False)
    print({p.name: len(pd.read_csv(p)) for p in sorted(OUT.glob("*.csv"))})


if __name__ == "__main__":
    app.run()
