# Guia rápido (pt-BR)

Visão geral para quem vai usar o Continuous Learning. Os detalhes técnicos estão em inglês em
[ARCHITECTURE.md](ARCHITECTURE.md), [UX.md](UX.md) e [models/](models/README.md).

## O que ele faz

Ensina um modelo de visão computacional a reconhecer **objetos abstratos** (defeitos, texturas, padrões, achados
sem nome comum) com **algumas dezenas de imagens**, sugere rótulos para o resto e continua aprendendo com o que
você corrige. Funcionalidades: classificação da imagem, detecção (caixas), segmentação (máscaras e regiões
amorfas) e anomaly (defeitos aprendidos a partir de imagens normais).

Tudo roda no seu computador, que não envia imagens para lugar nenhum. Funciona com GPU (mais rápido) e também só
com CPU, em qualquer sistema operacional.

## O que o aplicativo faz

| Funcionalidade | O que você faz | Situação |
|---|---|---|
| Projetos e classes | Criar projetos, criar classes com cor, renomear, reordenar | disponível |
| Importar imagens | Escolher arquivos, soltar uma pasta ou digitar o caminho; duplicados e arquivos recusados aparecem em um relatório; máscaras ao lado das imagens são reconhecidas | disponível |
| Rotular | Uma classe por imagem, pelo teclado (`1` a `9`), por busca ou em batch | disponível |
| Importar e exportar dataset rotulado | Pastas com o nome da classe ou CSV; exporta em pastas de classe ou CSV | disponível |
| Importar e exportar imagens com boxes | Bounding boxes de COCO, YOLO ou CVAT XML: prévia, mapear os nomes para classes, ensinar com algumas e guardar o resto escondido para medir, relatório com as boxes recusadas; exporta nos mesmos três formatos | disponível para detecção |
| Aprender e sugerir | O modelo aprende na hora e sugere um rótulo (Provável, Incerta, Não sei) para cada imagem sem rótulo, com os três exemplos mais próximos; a medida vem com n e um intervalo | disponível para classificação |
| Famílias de classificação | Por exemplos, sem treinar a rede: embeddings do DINOv2, DINOv3, SigLIP 2 ou ConvNeXt / EfficientNet com um head leve (`cls-memory-dinov2`, `cls-memory-dinov3`, `cls-memory-siglip2`, `cls-memory-timm`); por fine-tuning: EfficientNet-B0 ou DINOv2 ViT-S/14 (`cls-finetune-timm`) e DINOv2 ViT-B/14 com LoRA ou os últimos blocos (`cls-finetune-dinov2`) | disponível para classificação |
| Próximas imagens | **Mais úteis primeiro**: as imagens menos parecidas com as já rotuladas vêm antes, uma por grupo de quase-cópias, e as reservadas para medir ficam por último | disponível |
| Revisar | Aceitar, corrigir ou rejeitar sugestões; em caixas: caixas tracejadas com o nível em palavras, fila, controle de poucas e seguras a muitas e arriscadas, aceitar as prováveis a partir de uma amostra de 30 com o limite de erro dito, Desfazer, e caixas rejeitadas que não voltam a ser sugeridas | disponível |
| Avaliar, Versões e Comparar | Versões do modelo, a medida nas imagens reservadas para medir com n e intervalo (mAP50 para caixas), medir uma versão de novo, os erros de uma versão sobre as imagens, comparar duas versões com bootstrap por grupos pareado, curva de aprendizado | disponível |
| Imagens reservadas para medir | Reservar imagens (na importação ou em Dados) para que os rótulos só meçam o modelo; uma imagem reservada não mostra sugestões e sai da medida quando as caixas dela são salvas | disponível |
| Curadoria | Uma aba de Dados que cuida das imagens: vazamentos (quase-cópias entre imagens de ensino e reservadas para medir), duplicatas, imagens parecidas, possíveis rótulos errados a partir dos embeddings, imagens inutilizáveis, de formato estranho, escuras, claras ou borradas com limites que você move, escolhas diversas do que rotular em seguida e um mapa de similaridade (UMAP ou PCA) com clusters e regiões salvas que viram tags; toda ação é sua: rotular, ver as imagens na galeria, usar para ensinar, reservar para medir, enviar para revisão, salvar como região, criar tag, ignorar (fora do ensino e da medida, recuperável) | disponível |
| Lixeira de imagens | Apagar imagens oferece **Mover para a lixeira** (rótulos e sugestões ficam, restaure pela Lixeira em Dados) ou **Apagar de vez** | disponível |
| Caixas | Desenhar, selecionar, mover, redimensionar e apagar caixas com o mouse ou só com o teclado; desfazer e refazer; salvamento automático; marcar a imagem como completa ou uma classe como "não está aqui" para o modelo aprender o que é fundo | disponível para detecção |
| Polígonos e pincel | Editor próprio para os tipos de segmentação: desenhar polígonos com buracos e encaixe; pintar e apagar máscaras com pincel de tamanho ajustável, preencher buracos ou dentro de um contorno, caneta pelo teclado e anel no celular; desfazer e salvamento automático; máscaras salvas como PNG de 1 bit no tamanho da imagem | disponível para segmentação |
| Clicar para segmentar | Clique no objeto e o SAM 2.1 (`int-sam21`, o MobileSAM no modo rápido, `int-mobilesam`, ou o SAM-HQ para bordas finas, `int-samhq`) propõe a mask: cliques positivos e negativos ou uma caixa, três candidatas para escolher, aceitar ou descartar; a imagem é codificada uma vez e a próxima já fica pronta; botão +/- no celular | disponível para segmentação |
| Caixas das regiões | Um projeto que já tem um modelo de regiões ganha caixas para as suas manchas, sem rede nova: os pedaços conectados do mapa de cada classe viram caixas (`det-derived-regions`); limiar de região, área mínima e limpeza; a versão guarda a origem e fica marcada como desatualizada quando a origem muda | disponível para detecção |
| Detecção por exemplo | Acha caixas a partir de poucas desenhadas, sem treino: SAM 2.1 e DINOv2 (`det-matching-ntt`) ou OWLv2 (`det-matching-owlv2`, experimental); limiares e nível Provável calibrados nos exemplos; aprende de novo sozinha depois de imagens novas suficientes. Famílias que faltam são instaladas pelo app, com consentimento | disponível para detecção |
| Fine-tuning | Detecção: fine-tuning de RF-DETR (`det-finetune-rfdetr`) D-FINE (`det-finetune-dfine`) ou DEIMv2 (`det-finetune-deimv2`); regiões: U-Net (`sem-finetune-unet`) ou SegFormer (`sem-finetune-segformer`); objetos: Mask R-CNN (`ins-finetune-maskrcnn`) ou o head de segmentação do RF-DETR (`ins-finetune-rfdetr`); todos experimentais, com todas as caixas ou masks, full replay e warm start da versão anterior | disponível para detecção, regiões e objetos |
| Exportação ONNX | Em Modelos > Versões, "Exportar para ONNX" (pede o extra `onnx`): versões de classificação (as de memória, com backbone e head, e as de fine-tuning `cls-finetune-timm` e `cls-finetune-dinov2`), os detectores com fine-tuning (`det-finetune-rfdetr`, `det-finetune-dfine`), as regiões por exemplo com head denso (`sem-memory-dense`) e as regiões com fine-tuning (`sem-finetune-unet`). Não exportam: as famílias por exemplo, as de anomaly e os objetos | disponível para classificação, detecção e regiões |
| Regiões por exemplo | A classe de cada pixel a partir de poucas masks, sem treinar a rede: o DINOv2 descreve cada patch e um head pequeno aprende as classes (`sem-memory-dense`); um limiar por classe escolhido nos exemplos; bom para manchas, corrosão e opacidades | disponível para segmentação |
| Regiões por vizinhança | Os mesmos patches do DINOv2, cada um votado pelos patches rotulados mais parecidos (`sem-matching-patchknn`); nada é treinado e cada mask nova entra no banco; compare com o head denso nas mesmas imagens | disponível para segmentação |
| Anomaly | Defeitos aprendidos a partir de imagens normais: o tipo anomaly, com a classe reservada Normal, mede o quanto cada imagem e região se afasta das normais (`ano-anomalydino`, k-NN de patches do DINOv2); ver [models/](models/README.md) | disponível para anomaly |

## O ciclo

1. **Dados**: importe uma pasta de imagens (num projeto de detecção, também dá para importar imagens com boxes de COCO,
   YOLO ou CVAT XML).
2. **Rotular**: crie as classes e rotule cerca de 10 a 30 imagens com o teclado.
3. **Aprender**: o modelo aprende na hora e sugere um rótulo para cada imagem: **Provável**, **Incerta** ou
   **Não sei**. No menu **Ordem** da tela Rotular, **Mais úteis primeiro** começa pelas imagens que mais ensinam:
   aquelas em que o modelo tem menos certeza e as que parecem diferentes dos seus exemplos, sem quase-cópias seguidas
   (**Incertas primeiro** só põe antes as imagens em que o modelo mais hesita; o botão **?** ao lado do menu explica
   as duas ordens). Escolher a mesma classe que a sugestão aponta conta como aceitar.
4. **Revisar**: você aceita, corrige ou rejeita. Aceitar em batch é rápido, mas essas sugestões não viram exemplos
   (o modelo não aprende com os próprios palpites), a menos que você escolha.
5. **Avaliar**: uma parte das imagens fica reservada para medir, às cegas. Cada versão do modelo é comparada
   com a outra versão e recebe um veredito. **O modelo nunca vira o atual sozinho** (a versão atual é a que você fixou; a mais recente é a última que aprendeu): a decisão é sua, e dá para voltar a
   uma versão anterior, sem aprender de novo: em Dados e Rotular, **Trocar versão** na linha do modelo lista as
   versões com a medida e grava as sugestões da escolhida (os rótulos não mudam).

Depois você volta ao passo 1 com imagens novas, e o modelo cresce a cada volta.

## A janela Curadoria

**Curadoria** é a terceira aba de Dados (**Tasks | Imagens | Curadoria**).

- **Checagens**: no topo, um botão por checagem (Vazamentos, Duplicatas, Parecidas, Possíveis rótulos errados,
  Inutilizáveis, Formato estranho, Escuras ou claras, Borradas, Escolhas diversas, Ignoradas), com o número e a
  parte das imagens. Clique numa para ver o painel dela.
- **Mapa**: cada ponto é uma imagem e as parecidas ficam perto. A barra do mapa tem três grupos: as ferramentas
  (**Selecionar**, **Caixa**, **Laço**, **Mover**), a visão (**Colorir por** e a chave **Mostrar clusters**) e o
  mapa (**Ajustar à tela** e **⋯ Opções do mapa**, com o layout, **Recalcular o mapa** e **Instalar layout UMAP…**).
  Com **Mostrar clusters** desligada o mapa fica limpo: **Selecionar** pega só pontos e você desenha regiões
  livremente. A escolha fica guardada por projeto.
- **Coluna ao lado**: os botões dos clusters, as **Regiões** (áreas salvas do mapa; uma região vira tag para ser usada
  nos filtros) e, em telas largas, a linha da seleção.
- **Barra de ações** (embaixo, fixa): **×** limpa a seleção, **Rotular N**, **Ver imagens**, **Papel ▾** (**Usar
  para ensinar**, **Guardar para medir**), **Mais ▾** (**Enviar para revisão**, **Mostrar em Imagens**, **Salvar
  como região**, **Criar tag**) e **Ignorar N ▾**, em vermelho. Um item que não muda nada fica desligado e diz o
  porquê; um que muda só parte diz quantas ("3 de 10 mudam").
- **Galeria**: **Ver imagens**, um clique duplo num cluster, Enter no botão de um cluster ou de uma região ou
  **Mostrar imagens** no menu de uma região abrem as imagens do grupo em tela cheia, com os papéis como filtros
  (Ensinadas, Para medir, Sem rótulo), os tamanhos P M G e **Voltar**; embaixo, a mesma barra de ações.
- **Larguras**: a partir de 1440 px o mapa ocupa a largura e a altura da janela; no celular só há **Selecionar**, as
  checagens quebram em linhas (a página nunca rola para o lado) e a barra mostra `[×] Rotular N · Ver · ⋯`, com o
  resto em **Mais ações**.

**Atalhos do mapa** (o botão **?** do mapa lista os mesmos; funcionam só com o mapa em foco, e as letras e o 0 podem
ser trocados em Configurações > Atalhos):

| Tecla | Ação |
|---|---|
| `V` | Selecionar |
| `B` | Caixa |
| `L` | Laço |
| `H` | Mover |
| `Espaço (segurar)` | Mover |
| `0` | Ajustar à tela |
| `+` | Aumentar zoom |
| `−` | Diminuir zoom |
| `C` | Mostrar clusters |
| `?` | Atalhos do mapa |
| `Esc` | Descartar a forma ou limpar a seleção |

Na galeria: as setas, `Home`, `End`, `PgUp` e `PgDn` andam, `Espaço` marca uma imagem, `Enter` abre, `[` e `]` vão
ao grupo anterior e ao próximo e `Esc` volta ao mapa.

Em **Imagens**, duas ajudas para achar imagens, que nunca mudam o modelo: **Tags** (marque imagens com palavras
suas, como noite ou batch 3) e **Filtros salvos** (guarde os filtros atuais com um nome e volte a eles com um
clique).

## Como ler os resultados

- Nenhum número aparece sem **n** (quantas imagens foram medidas) e um intervalo.
- Com poucos dados o aviso é **Dados insuficientes**, e é normal ver "Sem diferença clara" entre versões.
- "Provável" significa "perto dos seus exemplos", não é uma probabilidade. "Não sei" avisa que a imagem é
  diferente de tudo que você mostrou; pode errar.
- Se o dataset já veio rotulado, essas imagens podem ficar **reservadas para medir**: os rótulos delas (de referência) ficam escondidos
  enquanto você rotula, nunca são usados para ensinar, só para medir quanto o modelo acerta.

## Como instalar e usar

```
python -m venv .venv
.venv\Scripts\activate          # Windows; no Linux e no macOS: source .venv/bin/activate
pip install .
continuous-learning serve --open
```

O servidor escuta só em `127.0.0.1` (porta 8095 por padrão) e guarda os dados em `~/.continuous-learning`. Para
treinar e inferir modelos, instale também o extra `[ml]` e os extras das famílias que for usar: `[sam]`, `[mobilesam]`, `[samhq]`, `[openclip]`, `[owl]`, `[seggpt]`, `[rfdetr]`, `[maskrcnn]`, `[segtrain]`, `[segformer]`, `[dfine]`, `[deimv2]` e `[onnx]` (exportação). Veja o [README](../README.md) para o passo a passo.

## Modelos

O Continuous Learning organiza os modelos por funcionalidade, abordagem e família, e escolhe por padrão a família
recomendada: DINOv2 ViT-B/14 e SAM 2.1 small na GPU, ViT-S/14 e SAM 2.1 tiny na CPU. Detalhes e
licenças dos pesos em [models/](models/README.md) e [RESEARCH.md](RESEARCH.md).

O Continuous Learning está sob a licença Apache-2.0. Algumas famílias de modelos opcionais têm licenças próprias,
algumas só para pesquisa e outros usos não comerciais: elas estão na
[tabela de licenças](RESEARCH.md#8-model-and-package-licences), e os pesos ou o código delas só são baixados depois
que você as aceita.
