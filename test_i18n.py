"""Unit: el diccionario I18N del HUD tiene las MISMAS claves en es/en/zh.
Un hueco en zh no rompe nada (cae a es) pero la UI queda a medias."""
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from pathlib import Path

src = (Path(__file__).parent / "hud.py").read_text(encoding="utf-8")

# cada bloque de idioma cierra con "}," al inicio de línea (los internos
# van indentados, así el primer \n}, cierra el bloque de nivel superior)
def bloque(lang: str) -> str:
    m = re.search(rf"\n{lang}: \{{(.*?)\n\}},", src, re.S)
    assert m, f"bloque {lang} no encontrado en hud.py"
    return m.group(1)

def claves(texto: str) -> set:
    return set(re.findall(r"^\s*(\w+):", texto, re.M))

es, en, zh = claves(bloque("es")), claves(bloque("en")), claves(bloque("zh"))
assert es == en, f"es vs en: {es ^ en}"
assert es == zh, f"es vs zh: {es ^ zh}"
assert "estados" in es and "grupos" in es and "btnGuardar" in es

# sub-claves de estados/grupos también calzadas
for sub in ("estados", "grupos"):
    def subclaves(lang):
        m = re.search(rf"\n\s*{sub}: \{{(.*?)\n  \}},", bloque(lang), re.S)
        assert m, f"{sub} en {lang}"
        return set(re.findall(r"^\s*(\w+):", m.group(1), re.M))
    s_es = subclaves("es")
    assert s_es == subclaves("en"), f"{sub} es vs en"
    assert s_es == subclaves("zh"), f"{sub} es vs zh"

# el selector de idioma ofrece los tres
assert 'value="zh"' in src and "中文" in src
assert src.count("option value=") >= 3

print("test_i18n: OK", f"({len(es)} claves x 3 idiomas)")
