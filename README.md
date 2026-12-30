# smishing-slm-lab
Detecção de SMS de golpe: classificador clássico × SLM com LoRA

## Pergunta do experimento
Um modelo de linguagem pequeno (SLM) ajustado com LoRA detecta SMS de golpe melhor que um classificador clássico e que o mesmo SLM sem ajuste, medido pelo F1 no mesmo conjunto de teste?

## Por que isso importa
- Verificar com o recall se conseguimos impedir que mensagens maliciosas cheguem ao usuário final;
- Medir pela precisão se as mensagens bloqueadas eram mesmo golpes, para que mensagens legítimas não se percam;
- Um modelo pequeno pode rodar no próprio celular, sem enviar as mensagens do usuário para um servidor, o que protege a privacidade.

## Dados
SMS Spam Collection (UCI Machine Learning Repository).
Licença: [preencher na Fase 1]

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