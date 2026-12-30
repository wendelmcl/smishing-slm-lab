"""Fase 5: converter treino e validacao para o formato SFT (JSONL de chat)."""
import json
from pathlib import Path

import pandas as pd

# A instrucao tem que ser IDENTICA a do scripts/04_slm.py:
# o modelo e avaliado com a mesma pergunta com que foi treinado.
INSTRUCAO = ("You are an SMS spam filter. Classify the message as spam or ham "
             "(ham means a legitimate message). Answer with one word: ham or spam.")

SAIDA = Path("data/sft")
SAIDA.mkdir(parents=True, exist_ok=True)

# O mlx_lm espera os nomes train.jsonl e valid.jsonl.
for origem, destino in [("treino", "train.jsonl"), ("validacao", "valid.jsonl")]:
    dados = pd.read_csv(Path("data/splits") / f"{origem}.csv")
    with open(SAIDA / destino, "w", encoding="utf-8") as f:
        for rotulo, texto in zip(dados["rotulo"], dados["texto"]):
            exemplo = {"messages": [
                {"role": "system", "content": INSTRUCAO},
                {"role": "user", "content": f"Message: {texto}"},
                {"role": "assistant", "content": rotulo},
            ]}
            f.write(json.dumps(exemplo, ensure_ascii=False) + "\n")
    print(f"{destino}: {len(dados)} exemplos")

print("\nPrimeiro exemplo de treino:")
print((SAIDA / "train.jsonl").read_text(encoding="utf-8").splitlines()[0])