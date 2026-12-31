"""Fase 7: dados de treino SFT para os modelos SYN e HYB."""
import json
from pathlib import Path

import pandas as pd

# A MESMA instrucao das Fases 4 e 5.
INSTRUCAO = ("You are an SMS spam filter. Classify the message as spam or ham "
             "(ham means a legitimate message). Answer with one word: ham or spam.")


def salvar(dados, arquivo):
    arquivo.parent.mkdir(parents=True, exist_ok=True)
    with open(arquivo, "w", encoding="utf-8") as f:
        for rotulo, texto in zip(dados["rotulo"], dados["texto"]):
            exemplo = {"messages": [
                {"role": "system", "content": INSTRUCAO},
                {"role": "user", "content": f"Message: {texto}"},
                {"role": "assistant", "content": rotulo},
            ]}
            f.write(json.dumps(exemplo, ensure_ascii=False) + "\n")
    contagem = dados["rotulo"].value_counts().to_dict()
    print(f"{arquivo}: {len(dados)} exemplos {contagem}")


reais = pd.read_csv("data/splits/treino.csv")
validacao = pd.read_csv("data/splits/validacao.csv")
sinteticos = pd.read_csv("data/sinteticos/sinteticos_filtrados.csv")[["rotulo", "texto"]]

# SYN: treina so com sinteticos. HYB: reais + sinteticos, embaralhados.
treinos = {
    "sft_syn": sinteticos.sample(frac=1, random_state=42),
    "sft_hyb": pd.concat([reais, sinteticos]).sample(frac=1, random_state=42),
}
for pasta, treino in treinos.items():
    salvar(treino, Path("data") / pasta / "train.jsonl")
    # A validacao e sempre a REAL: queremos saber como ele vai em mensagens de verdade.
    salvar(validacao, Path("data") / pasta / "valid.jsonl")