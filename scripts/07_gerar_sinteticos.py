"""Fase 7: gerar SMS sinteticos com o qwen3:4b (Ollama)."""
import argparse
import json
import time
from pathlib import Path

import ollama
import pandas as pd

import argparse
import json
import random
import time

MODELO = "qwen3:4b"
POR_LOTE = 5  # mensagens pedidas em cada chamada

# Temas variados para evitar que o modelo repita sempre a mesma mensagem.
TEMAS = {
    "spam": [
        "you won a prize or cash, call a premium-rate number",
        "free ringtones or a mobile subscription, text a short code",
        "chat or dating service, text a short code",
        "free mobile phone upgrade offer",
        "competition question to answer by text",
        "you won a holiday or a shopping voucher",
        "urgent message waiting, call a number to claim it",
        "loan or debt help offer",
    ],
    "ham": [
        "arranging to meet a friend",
        "family message about dinner or home",
        "running late or on the way",
        "asking how someone is doing",
        "work or class schedule",
        "thanks or congratulations",
        "asking a friend for a favor",
        "weekend or party plans",
    ],
}
DESCRICAO = {
    "spam": "spam (unwanted commercial or scam SMS sent to many people)",
    "ham": "ham (a normal personal SMS between people who know each other)",
}

# Regras que valem so para uma das classes.
REGRAS = {
    "spam": "If a phone number is needed, use a realistic UK format, like 09061 premium "
            "numbers or 5-digit short codes. Do not say whether the message is a scam.",
    "ham": "Do not include phone numbers.",
}

# Estilo e tamanho sorteados a cada chamada, para variar as mensagens.
ESTILOS = [
    "with many SMS abbreviations (u, ur, 2, txt), but still easy to understand",
    "written in normal English, with no abbreviations",
    "mixing a few abbreviations with normal words",
]
TAMANHOS = ["very short (under 10 words)", "medium (10 to 20 words)", "long (20 to 35 words)"]

# Formato estruturado: o Ollama obriga a resposta a ser uma lista de textos.
ESQUEMA = {
    "type": "object",
    "properties": {"mensagens": {"type": "array", "items": {"type": "string"},
                                 "minItems": POR_LOTE, "maxItems": POR_LOTE}},
    "required": ["mensagens"],
}

def pedir(rotulo, tema, semente):
    sorteio = random.Random(semente)
    estilo, tamanho = sorteio.choice(ESTILOS), sorteio.choice(TAMANHOS)
    prompt = (f"Write {POR_LOTE} different SMS messages from the UK around 2010. "
              f"Type: {DESCRICAO[rotulo]}. Topic: {tema}. "
              f"Style: {estilo}. Length: {tamanho}. "
              "Each message must be clearly different from the others: a different sender, "
              "situation, details and opening words. "
              f"{REGRAS[rotulo]} Do not mention the year, do not use emojis "
              "and do not use placeholders like <name>.")
    
    resposta = ollama.chat(model=MODELO, messages=[{"role": "user", "content": prompt}],
                           format=ESQUEMA, think=False,
                           options={"temperature": 0.9, "seed": semente})
    return json.loads(resposta["message"]["content"])["mensagens"]

def normalizar(texto):
    return " ".join(str(texto).lower().split())


parser = argparse.ArgumentParser()
parser.add_argument("--lotes", type=int, default=50, help="lotes por classe")
args = parser.parse_args()

# 1. Gerar.
linhas, falhas, inicio = [], 0, time.time()
for rotulo in ["spam", "ham"]:
    for i in range(args.lotes):
        tema = TEMAS[rotulo][i % len(TEMAS[rotulo])]
        try:
            for texto in pedir(rotulo, tema, semente=1000 * (rotulo == "spam") + i):
                linhas.append({"rotulo": rotulo, "texto": texto.strip(), "tema": tema})
        except Exception as erro:  # uma chamada que falha nao derruba o resto
            falhas += 1
            print(f"  falha no lote {rotulo} {i}: {erro}")
        print(f"{rotulo} lote {i + 1}/{args.lotes} ({time.time() - inicio:.0f} s)")
gerados = pd.DataFrame(linhas)

if gerados.empty:
    raise SystemExit("Nenhuma mensagem gerada: veja as falhas acima (o Ollama esta aberto?)")


# 2. Limpar: muito curtas, repetidas e copias de mensagens reais.
reais = pd.read_csv("data/SMSSpamCollection", sep="\t", header=None,
                    names=["rotulo", "texto"], quoting=3, encoding="utf-8")
chaves_reais = set(reais["texto"].map(normalizar))
gerados["chave"] = gerados["texto"].map(normalizar)
curtas = gerados["texto"].str.len() < 10
marcadores = gerados["texto"].str.contains("<", regex=False)  # ex.: <name>
copias = gerados["chave"].isin(chaves_reais)
repetidas = gerados.duplicated("chave")
limpos = gerados[~curtas & ~marcadores & ~copias & ~repetidas]

Path("data/sinteticos").mkdir(parents=True, exist_ok=True)
limpos[["rotulo", "texto", "tema"]].to_csv("data/sinteticos/sinteticos.csv", index=False)

resumo = {
    "modelo": MODELO, "lotes_por_classe": args.lotes, "por_lote": POR_LOTE,
    "chamadas_com_falha": falhas, "gerados": len(gerados),
    "removidos_curtas": int(curtas.sum()),
    "removidos_marcadores": int(marcadores.sum()),
    "removidos_copias_de_reais": int(copias.sum()),
    "removidos_repetidas": int((repetidas & ~copias & ~curtas).sum()),
    "finais": len(limpos), "finais_por_classe": limpos["rotulo"].value_counts().to_dict(),
    "tempo_s": round(time.time() - inicio),
}
Path("results").mkdir(exist_ok=True)
Path("results/07_resumo_geracao.json").write_text(json.dumps(resumo, indent=2), encoding="utf-8")
print(json.dumps(resumo, indent=2))

print("\nExemplos (3 de cada classe):")
for rotulo in ["spam", "ham"]:
    for texto in limpos[limpos["rotulo"] == rotulo]["texto"].head(3):
        print(f"[{rotulo}] {texto}")