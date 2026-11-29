"""Unit: frases de comando zh + gates CJK sin importar kloom entero
(extrae los helpers por AST: kloom importa pygame/sounddevice/etc.).

Verifica que la estrategia anti-falso-disparo se mantiene en chino:
el conteo de "palabras" distingue frases cortas/largas aunque el
texto CJK no tenga espacios.
"""
import ast
import re
import sys
import unicodedata
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ---------------------------------------------------------- extraer por AST
src = (Path(__file__).parent / "kloom.py").read_text(encoding="utf-8")
arbol = ast.parse(src)
ns: dict = {"re": re, "unicodedata": unicodedata}
nodos = []
for n in arbol.body:
    if isinstance(n, ast.FunctionDef) and n.name in (
            "sin_tildes", "_n_palabras", "_frases_a_regex"):
        nodos.append(n)
    elif isinstance(n, ast.Assign):
        nombres = [t.id for t in n.targets if isinstance(t, ast.Name)]
        if any(x in nombres for x in ("_CJK_RE", "DEFAULT_COMANDOS",
                                      "MUSICA_DIRECTAS", "MUSICA_CEREBRO_RE",
                                      "_PEDIR_PLAYLIST_RE")):
            nodos.append(n)
assert len(nodos) >= 7, [ast.dump(n)[:60] for n in nodos]
exec(compile(ast.Module(body=nodos, type_ignores=[]), "kloom", "exec"), ns)

sin_tildes = ns["sin_tildes"]
_n_palabras = ns["_n_palabras"]
_frases_a_regex = ns["_frases_a_regex"]
DEFAULT_COMANDOS = ns["DEFAULT_COMANDOS"]
MUSICA_DIRECTAS = ns["MUSICA_DIRECTAS"]
MUSICA_CEREBRO_RE = ns["MUSICA_CEREBRO_RE"]

# ---------------------------------------------------------- _n_palabras
assert _n_palabras("hola") == 1
assert _n_palabras("modo charla") == 2
assert _n_palabras("好了") == 1
assert _n_palabras("打开浏览器") == 3
assert _n_palabras("modo charla por favor") == 4
# frase china larga = varias "palabras": el gate la frena
larga = "今天天气不错我们出去玩吧然后一起吃饭回家"
assert _n_palabras(larga) > 6, _n_palabras(larga)
assert _n_palabras("新对话") <= 6

# ---------------------------------------------------------- _frases_a_regex
re_chat = _frases_a_regex(DEFAULT_COMANDOS["charla"])
re_salir = _frases_a_regex(DEFAULT_COMANDOS["salir"])
re_priv = _frases_a_regex(DEFAULT_COMANDOS["privacidad"])
re_reset = _frases_a_regex(DEFAULT_COMANDOS["reiniciar"])
re_coach = _frases_a_regex(DEFAULT_COMANDOS["coach"])
re_redac = _frases_a_regex(DEFAULT_COMANDOS["redactor"])

# zh funciona suelto y dentro de una frase
assert re_chat.search(sin_tildes("聊天模式"))
assert re_chat.search(sin_tildes("打开聊天模式吧"))
assert re_salir.search(sin_tildes("好了，不说了"))
assert re_salir.search(sin_tildes("说完了"))
assert re_priv.search(sin_tildes("隐私"))
assert re_priv.search(sin_tildes("关麦克风"))
assert re_reset.search(sin_tildes("新对话"))
assert re_coach.search(sin_tildes("教练模式"))
assert re_redac.search(sin_tildes("开始记录"))

# es sigue igual (lookaround no rompió nada)
assert re_chat.search(sin_tildes("modo charla"))
assert re_salir.search(sin_tildes("listo señor"))
assert re_priv.search(sin_tildes("apagá el micrófono"))
assert re_reset.search(sin_tildes("conversación nueva"))
# "listo" dentro de "listozzo" no matchea (borde de palabra)
assert not re_salir.search(sin_tildes("listozzo"))

# estrategia anti-falso-disparo: charla NO entra al conjunto de
# frases que valen sin wake (eso vive en el dispatch, pero el regex
# de chat existe y el gate largo frena frases largas)
assert _n_palabras("聊天模式") <= 6
assert _n_palabras(larga) > 6   # gate bare-entry la bloquea

# ---------------------------------------------------------- musica directa
def accion(st):
    st_m = sin_tildes(st.lower()).strip(".!?¿¡, ")
    for rx, a in MUSICA_DIRECTAS:
        if rx.search(st_m):
            return a
    return None

assert accion("暂停") == "pause"
assert accion("暂停音乐") == "pause"
assert accion("别放了") == "pause"
assert accion("播放") == "play"
assert accion("继续") == "play"
assert accion("继续播放") == "play"
assert accion("下一首") == "next"
assert accion("换歌") == "next"
assert accion("上一首") == "previous"
assert accion("大声点") == "volume_up"
assert accion("音量加大") == "volume_up"
assert accion("小声一点") == "volume_down"
assert accion("音量调低") == "volume_down"
# es intacto
assert accion("pausa") == "pause"
assert accion("siguiente") == "next"
assert accion("subí el volumen") == "volume_up"
# letra larga la frena el gate de largo (>8 "palabras") antes de accion()
letra = "我想暂停在这一刻的时光里所有的故事都随风飘散到天边去吧"
assert _n_palabras(letra) > 8
assert not MUSICA_CEREBRO_RE.search("放假安排")
assert MUSICA_CEREBRO_RE.search("播放周杰伦的歌")
assert MUSICA_CEREBRO_RE.search("来首歌")
assert MUSICA_CEREBRO_RE.search("歌单")
assert MUSICA_CEREBRO_RE.search(sin_tildes("poné bersuit"))

print("test_comandos: OK")
