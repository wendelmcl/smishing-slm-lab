"""Fase 7: filtro de qualidade dos SMS sinteticos."""
import json
from pathlib import Path

import pandas as pd

dados = pd.read_csv("data/sinteticos/sinteticos.csv")
texto = dados["texto"]
palavras = texto.str.lower().str.split()

# Regra 1: longas demais. Um SMS tem no maximo 160 caracteres;
# damos uma folga, mas textos enormes sao descricoes, nao mensagens.
longas = texto.str.len() > 200

# Regra 2: vazamento do prompt. Palavras do nosso pedido que aparecem no texto.
VAZAMENTOS = ["scam", "2010", "sender:", "situation:", "the message", "recipient"]
vazamento = texto.str.lower().apply(lambda t: any(v in t for v in VAZAMENTOS))

# Regra 3: repeticao em loop ("2 get 2 45 min 2 talk 2 u 4 free 2 ...").
# Mede a fracao de palavras diferentes: abaixo de 50% e um loop.
diversidade = palavras.apply(lambda p: len(set(p)) / len(p))
loop = (palavras.str.len() >= 12) & (diversidade < 0.5)

ruins = longas | vazamento | loop
filtrados = dados[~ruins]
filtrados.to_csv("data/sinteticos/sinteticos_filtrados.csv", index=False)

relatorio = {
    "antes": len(dados),
    "removidos_longas": int(longas.sum()),
    "removidos_vazamento": int(vazamento.sum()),
    "removidos_loop": int(loop.sum()),
    "removidos_total": int(ruins.sum()),
    "depois": len(filtrados),
    "depois_por_classe": filtrados["rotulo"].value_counts().to_dict(),
}
Path("results/07_filtro_qualidade.json").write_text(json.dumps(relatorio, indent=2), encoding="utf-8")
print(json.dumps(relatorio, indent=2))

print("\nExemplos removidos (ate 8):")
for rotulo, t in dados[ruins][["rotulo", "texto"]].head(8).values:
    print(f"[{rotulo}] {t[:120]}")