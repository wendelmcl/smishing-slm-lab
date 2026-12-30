# smishing-slm-lab
Detecção de SMS de golpe: classificador clássico × SLM com LoRA

## Pergunta do experimento
Um modelo de linguagem pequeno (SLM) ajustado com LoRA detecta SMS de golpe melhor que um classificador clássico e que o mesmo SLM sem ajuste, medido pelo F1 no mesmo conjunto de teste?

## Por que isso importa
- Verificar com o recall se conseguimos impedir que mensagens maliciosas cheguem ao usuário final;
- Medir pela precisão se as mensagens bloqueadas eram mesmo golpes, para que mensagens legítimas não se percam;
- Um modelo pequeno pode rodar no próprio celular, sem enviar as mensagens do usuário para um servidor, o que protege a privacidade.

## Dados
SMS Spam Collection (UCI Machine Learning Repository):
https://archive.ics.uci.edu/dataset/228/sms+spam+collection

Licença: CC BY 4.0. Autores: T. A. Almeida, J. M. Gómez Hidalgo e A. Yamakami,
"Contributions to the Study of SMS Spam Filtering: New Collection and Results" (DocEng 2011).

Os dados não são versionados: baixe o zip da página acima e descompacte em `data/`.

## Plano
- [ X ] Fase 0: preparar o projeto
- [ ] Fase 1: explorar os dados
- [ ] Fase 2: dividir em treino, validação e teste
- [ ] Fase 3: classificador clássico
- [ ] Fase 4: SLM sem treino (BASELINE)
- [ ] Fase 5: ajuste fino com LoRA
- [ ] Fase 6: comparação e conclusões
- [ ] Fase 7 (bônus): dados sintéticos

## Como reproduzir
(será preenchido ao longo do projeto)

## Limitações

| Aspecto | Na base (Reino Unido, 2011) | No Brasil hoje |
| --- | --- | --- |
| Idioma | Inglês: FREE, WIN, txt, claim | Português: Pix, encomenda, regularize |
| Época | Serviços pagos por SMS, com números para ligar | Links para sites falsos, golpes bancários |
| Lugar | Libras (£), números britânicos (09…) | Reais, bancos e empresas brasileiras |

Por causa dessa mudança de distribuição, é muito provável que o modelo classifique golpes brasileiros atuais como "legítimos", deixando-os passar: o recall cairia bastante. Nosso conjunto de teste não mostra esse problema porque vem da mesma base do treino (Reino Unido, 2011) e não contém nenhum golpe brasileiro.

## Viés de Posição

O modelo sem o treinamento está classificando as mensagens de acordo com a palavra que veio por último na instrução e não no conteúdo do SMS. Ele não aprendeu o que é um golpe, apenas segue o padrão da pergunta.

Testamos duas instruções na validação, mudando só a ordem das opções:

| Instrução termina com | Recall | Precisão |
| --- | --- | --- |
| "spam or ham" | 0,031 | 0,086 |
| "ham or spam" | 1,000 | 0,125 |

Com a mesma mensagem, a resposta muda conforme a última opção da instrução.