# Guia rápido (pt-BR)

Visão geral para quem vai usar o Continuous Learning. Versão atual: v0.1.3 (tema Rotular: projetos e classes, importação de imagens com máscaras, rotulagem pelo
teclado e com busca, importação e exportação de dataset rotulado). Próximo: v0.1.4 (rodada de QA) e v0.2
(aprender e sugerir); o aprendizado ainda não existe. Os
detalhes técnicos estão em inglês em [ARCHITECTURE.md](ARCHITECTURE.md), [UX.md](UX.md) e [ROADMAP.md](ROADMAP.md).

## O que ele vai fazer

Ensinar um modelo de visão computacional a reconhecer **objetos abstratos** (defeitos, texturas, padrões, achados
sem nome comum) com **algumas dezenas de imagens**, sugerir rótulos para o resto e continuar aprendendo com o que
você corrige. Tipos de tarefa, um por vez: classificação da imagem, caixas, máscaras, regiões amorfas, defeitos
(anomaly) e objetos por exemplo.

Tudo roda no seu computador. Funciona com GPU (mais rápido) e também só com CPU.

## O ciclo

1. **Dados**: importe uma pasta de imagens.
2. **Rotular**: crie as classes e rotule cerca de 10 a 30 imagens com o teclado.
3. **Aprender**: o modelo aprende na hora e sugere um rótulo para cada imagem: **Provável**, **Incerta** ou
   **Não sei**. Ele também sugere as próximas 20 imagens que vale a pena rotular.
4. **Revisar**: você aceita, corrige ou rejeita. Aceitar em lote é rápido, mas essas sugestões não viram exemplos
   (o modelo não aprende com os próprios palpites), a menos que você escolha.
5. **Evoluir**: uma parte das imagens fica reservada para conferência, às cegas. Cada versão do modelo é comparada
   com a atual e recebe um veredito. **O modelo nunca vira o atual sozinho**: a decisão é sua, e dá para voltar a
   uma versão anterior.

Depois você volta ao passo 1 com imagens novas, e o modelo cresce a cada volta.

## Como ler os resultados

- Nenhum número aparece sem **n** (quantas imagens foram medidas) e um intervalo.
- Com poucos dados o aviso é **Dados insuficientes**, e é normal ver "Sem diferença clara" entre versões.
- "Provável" significa "perto dos seus exemplos", não é uma probabilidade. "Não sei" avisa que a imagem é
  diferente de tudo que você mostrou; pode errar.

## Roadmap

Os lançamentos variam principalmente no terceiro número: cada marco é um tema, e cada operação concluída e visível
para o usuário vira uma versão de correção (`v0.1.0`, `v0.1.1`, ...).

| Marco | Tema | O que você ganha |
|---|---|---|
| v0.1.x | Rotular | Importar, criar classes, rotular com teclado, exportar |
| v0.2.x | Aprender e sugerir | O modelo sugere rótulos e as próximas 20 imagens |
| v0.3.x | Revisar | Aceitar, corrigir e rejeitar; aprender com as correções |
| v0.4.x | Evoluir | Conferência, versões, veredito, voltar versão, curva de aprendizado |
| v0.5.x | Caixas e máscaras | Caixa, polígono, pincel, clicar para segmentar |
| v0.6.x | Regiões | Regiões amorfas por exemplos |
| v0.7.x | Defeitos | Anomalia a partir de imagens normais, mapa de calor |
| v0.8.x | Objetos | Detecção e instâncias por exemplo |
| v0.9.x | Fine-tuning | Ajuste fino periódico e exportação ONNX |

Mais detalhes: [ROADMAP.md](ROADMAP.md). Licença: uso em pesquisa, não comercial.
