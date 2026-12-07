# Preparação e treinamento

Execute os comandos abaixo na raiz do repositório. O dataset e os pesos não acompanham o código.

Coloque o dataset anotado em `dados/dataset/`. O arquivo `data.yaml` deve apontar
para as imagens e declarar a classe como `cow`, usada pelo filtro do projeto.
O script não baixa nem anota datasets automaticamente.

Para preparar o arquivo local `Cattle_drone_images_042024.zip`:

```bash
.venv/bin/python scripts/preparar_dataset.py dados/dataset/Cattle_drone_images_042024.zip
```

O preparador associa as imagens às anotações YOLO pelo nome, valida as caixas,
reduz o maior lado para 960 pixels e cria `dados/dataset/cattle_yolo/data.yaml`.
A divisão aproximada de 70%/15%/15% mantém cada combinação de fazenda e data
inteiramente em treino, validação ou teste. O `manifesto.json` registra a divisão
reproduzível e a origem de cada imagem. Imagens com anotação vazia são mantidas
como exemplos de fundo; todas as caixas existentes são da classe `cow`.
Anotações sem imagem correspondente são registradas em `labels_without_images`
no manifesto e excluídas do treino.

```bash
python scripts/treinar.py dados/dataset/data.yaml --modelo yolov8n.pt --epochs 100 --imgsz 960 --batch 4
```

Para um treino inicial na CPU com o dataset preparado e avaliação final no teste:

```bash
YOLO_CONFIG_DIR="$PWD/saidas/config/ultralytics" MPLCONFIGDIR="$PWD/saidas/config/matplotlib" \
  .venv/bin/python scripts/treinar.py dados/dataset/cattle_yolo/data.yaml \
  --modelo modelos/yolov8n.pt --epochs 10 --imgsz 640 --batch 8 \
  --device cpu --threads 8 --freeze 10 --patience 5 \
  --name cattle_drone_cpu --avaliar-teste
```

Esse ajuste usa AdamW, taxa inicial de 0,001 e semente 42. `--freeze 10`
preserva as dez primeiras camadas do modelo pré-treinado, reduzindo o custo
na CPU. As métricas do teste ficam em `metricas_teste.json`, junto dos pesos
e das curvas do treino. Para comparar novos ajustes, use a validação e reserve
o teste para a avaliação final.

## Treinamento na GPU NVIDIA

O preset `configs/treino_gpu.yaml` usa a primeira GPU CUDA (`device: "0"`),
100 épocas, imagens de 960 pixels, batch 4 e precisão mista (`amp: true`).
Todas as camadas são ajustadas (`freeze: 0`). Requer uma GPU NVIDIA disponível
e uma instalação do PyTorch com suporte CUDA; o script verifica a disponibilidade
antes de carregar o modelo.

Na raiz do projeto, com as dependências instaladas:

```bash
YOLO_CONFIG_DIR="$PWD/saidas/config/ultralytics" MPLCONFIGDIR="$PWD/saidas/config/matplotlib" \
  .venv/bin/python scripts/treinar.py --config configs/treino_gpu.yaml
```

Para visualizar os parâmetros sem iniciar o treinamento ou exigir uma GPU:

```bash
.venv/bin/python scripts/treinar.py --config configs/treino_gpu.yaml --dry-run
```

Os caminhos definidos no preset são relativos à raiz do projeto. Opções da linha
de comando têm prioridade; por exemplo, para usar outra GPU ou reduzir o batch
quando a memória disponível for insuficiente:

```bash
.venv/bin/python scripts/treinar.py --config configs/treino_gpu.yaml --device 1 --batch 2
```

Use `--no-amp` para desativar precisão mista. O melhor peso será salvo em
`saidas/treinos/cattle_drone_gpu/weights/best.pt` (ou pasta numerada se já existir).
Acrescente `--avaliar-teste` apenas quando desejar a avaliação final no teste.

Se o treino já foi iniciado sem `--avaliar-teste`, use um monitor separado para
executar o teste assim que o processo terminar normalmente:

```bash
.venv/bin/python scripts/testar_apos_treino.py \
  --pid PID_DO_TREINO --epochs 50 \
  --run-dir saidas/treinos/NOME_DO_TREINO \
  --data dados/dataset/cattle_combined_v2/data.yaml \
  --train-log saidas/treinos/NOME_DO_TREINO/train.log \
  --imgsz 768 --batch 8 --device 0
```

O monitor espera o PID encerrar, exige a última época planejada ou um registro
de parada antecipada no log, e avalia `weights/best.pt` no split `test`.
O resultado fica em `metricas_teste_final.json` na pasta do treino. Execute-o
uma vez por treino; se o relatório já existir, ele não repete a avaliação.

## Experimento com RF-DETR

O comando `scripts/treinar_rfdetr.py` usa RF-DETR 1.11.2 diretamente no dataset
YOLO preparado pelo projeto, com os mesmos splits por fazenda/data. Não inclui
os rascunhos de `revisao_drone_v1`. O suporte ao formato está descrito na
[documentação do RF-DETR](https://rfdetr.roboflow.com/latest/learn/train/dataset-formats/).

Instale as dependências opcionais em um ambiente separado, com PyTorch adequado
à sua GPU, para preservar o ambiente usado pelo YOLO:

```bash
python3 -m venv .venv-rfdetr
.venv-rfdetr/bin/python -m pip install -r requirements-rfdetr.txt
```

Confira a auditoria e os parâmetros sem baixar pesos nem iniciar treinamento:

```bash
.venv/bin/python scripts/treinar_rfdetr.py dados/dataset/cattle_yolo/data.yaml --dry-run
```

Para o primeiro experimento:

```bash
.venv-rfdetr/bin/python scripts/treinar_rfdetr.py dados/dataset/cattle_yolo/data.yaml \
  --modelo small --epochs 10 --batch 2 --grad-accum 8 --resolution 512
```

Esse ponto de partida usa batch efetivo 16, learning rate 0,0001 e resolução
fixa de 512 pixels para limitar o consumo de memória. Dez épocas servem como
experimento inicial; não equivalem a um ajuste completo nem ao orçamento do
YOLO já treinado. `--modelo` também aceita `nano` e `medium`; `--resolution`
precisa ser múltipla de 32 nessas variantes. Use `--device cpu` se necessário.

A auditoria verifica manifesto, separação dos grupos, duplicatas exatas entre
splits, arquivos de anotação e valores finitos das caixas. Anotações vazias são
mantidas como negativos. Ela valida a integridade dos arquivos, mas não substitui
a revisão visual das caixas do dataset original. Registros com `reviewed: false`
são recusados. Pacotes novos de revisão precisam passar pelo fluxo de
[revisão do dataset](agente_dataset.md) antes de serem preparados para treino.

Cada execução cria uma nova pasta em `saidas/treinos/rfdetr_small_*` e salva
`experimento.json` com hashes das imagens/anotações, origem, grupos, parâmetros
e hardware. `--output` permite escolher uma pasta que ainda não exista.
O treinamento calcula métricas na validação; `run_test=False` mantém o teste
reservado para a comparação final.

Para comparar com YOLO, reavalie os dois pesos nas mesmas imagens de validação,
registrando resolução e limiar de cada modelo. Os valores históricos de YOLO
não são uma medição nessa nova execução. Além de precisão, recall, mAP50 e
mAP50-95, compare erro absoluto médio e viés da contagem por imagem. A resolução
inicial de RF-DETR (512) difere do preset YOLO (960), portanto registre essa
diferença ao interpretar os resultados. Aumentar a resolução requer um novo
experimento e mais memória. Pesos `.pth` do RF-DETR precisam da API própria;
os comandos atuais de contagem e visualização continuam usando YOLO.

O comparador requer também as dependências de `requirements.txt` no ambiente
do RF-DETR. Depois do treino, use o checkpoint escolhido pela validação:

```bash
.venv-rfdetr/bin/python scripts/comparar_rfdetr_yolo.py dados/dataset/cattle_yolo/data.yaml \
  --yolo treinos/cattle_drone_gpu-4/weights/best.pt \
  --rfdetr saidas/treinos/SEU_EXPERIMENTO/checkpoint_best_ema.pth \
  --resolution 512 --threshold 0.25 --output saidas/comparacao_rfdetr_v1
```

`comparacao.json` registra mAP com avaliador COCO comum (até 300 detecções,
score mínimo 0,001), precisão/recall no limiar informado e IoU 0,5, MAE/viés
de contagem, erro do pico e FPS da API de inferência após aquecimento, com CUDA
sincronizado. O FPS inclui pré/pós-processamento, mas exclui leitura das imagens;
não representa o pipeline de vídeo completo. As predições também ficam salvas.
O padrão é `--split val`; use `--split test` somente para o relatório final,
após fixar os parâmetros. Os dois modelos recebem entrada quadrada na resolução
indicada, embora seus métodos de redimensionamento sejam próprios de cada API.

### Amostra de vídeo ao vivo com RF-DETR

`scripts/video_rfdetr_servidor.py` executa detecção na GPU remota e envia JPEGs
ao mesmo visualizador SSH do YOLO. O servidor precisa do ambiente RF-DETR e
de um checkpoint do treino; uma cópia do checkpoint evita alterações enquanto
o treino continua. Ele associa as caixas a IDs com BoT-SORT, compensando movimento
da câmera, e mostra contagem por quadro, pico e total acumulado de IDs observados
em pelo menos 15 quadros. O tempo em ms no painel mede somente a chamada de inferência com
CUDA sincronizado; a transmissão mantém a velocidade do vídeo quando possível.

```bash
.venv/bin/python scripts/video_gpu_cliente.py \
  --host usuario@GPU \
  --python-remoto /caminho/venv-rfdetr/bin/python \
  --script-remoto /caminho/scripts/video_rfdetr_servidor.py \
  --video-remoto /caminho/video.mp4 \
  --modelo-remoto /caminho/checkpoint_best_ema.pth \
  --backend rfdetr --imgsz 768 --conf 0.25 --min-frames 15 \
  --new-track-thresh 0.6 --nms-iou 0.6 --log saidas/rfdetr_ao_vivo.log
```

O preset padrão `configs/botsort_rfdetr_estavel.yaml` permite manter um ID durante falhas curtas
de detecção, com buffer equivalente a dez segundos. Detecções de baixa confiança
ajudam a reassociação; novos IDs exigem confiança de 0,6. `--new-track-thresh`
permite ajustar essa confiança sem editar o preset. O limiar `--conf` filtra
as caixas exibidas e as observações usadas para confirmar a contagem. Os 15
quadros são observações acumuladas do mesmo ID, não necessariamente consecutivas.
Sem associação confirmada, a caixa recebe o texto `confirmando`. Um animal conta
uma vez por ID, mesmo após desaparecer temporariamente e recuperar esse ID.
Caixas com IoU acima de 0,6 passam por supressão de duplicatas antes do rastreador;
`--nms-iou 1` desativa essa etapa. O preset anterior permanece disponível em
`configs/botsort_rfdetr.yaml`. Esses ajustes são candidatos a reduzir duplicações;
podem também perder animais pouco visíveis e exigem revisão visual.

O servidor usa resolução de inferência 768 por padrão, ajustando também a
configuração do modelo ao carregar o checkpoint. `--imgsz 512` ou `--imgsz 960`
permite comparar o custo e a detecção de animais pequenos. Isso é independente
do zoom visual. `--inicio 120` começa no segundo 120 sem pular quadros a partir
desse ponto; o contador começa vazio no início do trecho.

Esse total é uma estimativa por rastreamento, sem validação de identidade real.
O RF-DETR não fornece as features ReID nativas do YOLO: `model: auto` não pode ser
usado quando ReID estiver ativado; veja a configuração externa abaixo.
Saída prolongada do campo de visão, cortes de cena,
oclusões e trocas de ID podem causar duplicações ou perdas. Para uma contagem
auditável, confira os IDs e, quando possível, filme uma passagem contínua por
uma linha de contagem ou use uma vista única do rebanho.

O servidor salva resumos JSON em `saidas/contagens/`, com IDs, frequência de cada
ID, primeiro/último quadro, reaparecimentos, intervalos sem observação, parâmetros
efetivos do tracker e resolução. Também registra tempo médio de inferência e FPS
de decodificação + inferência + rastreamento, sem desenho, JPEG, rede ou espera.
Isso não é o FPS do pipeline de transmissão completo. O indicador `completo`
informa se chegou ao fim do vídeo a partir do início escolhido. Fica falso se o usuário
fechar a transmissão ou se a execução for limitada a uma amostra. `--resumo`
define outro destino quando o servidor é executado diretamente.

Espaço pausa a exibição; Q ou Esc fecha. `--tracker-remoto` continua obrigatório
para o backend YOLO; no RF-DETR é opcional e seleciona um preset BoT-SORT próprio.
O padrão sem ReID é `configs/botsort_rfdetr_estavel.yaml`. Para validar o servidor
sem janela, use `--max-frames 3` diretamente nele e redirecione stdout para um
arquivo binário; stdout é reservado ao protocolo, e os logs vão para stderr.

No visualizador, `--zoom 2.5` inicia com ampliação visual de 2,5×. As teclas
`+`/`-` ajustam o zoom, setas ou WASD deslocam a área ampliada e `0` restaura
o quadro inteiro. O painel de contagem permanece visível. O zoom é aplicado
após a inferência: o detector e o rastreador continuam recebendo o quadro inteiro.

### Comparar velocidade de inferência

Para medir custo do detector na GPU, use os mesmos quadros em todos os pesos e
resoluções. O benchmark aquece o modelo e sincroniza CUDA em cada amostra:

```bash
python scripts/benchmark_inferencia_gpu.py /caminho/video.mp4 \
  --models atual=/caminho/best_atual.pt menor=/caminho/best_menor.pt \
  --imgsz 512 640 --frames 120 --output saidas/benchmark.json
```

O FPS é somente da inferência do detector, sem rastreamento, desenho, JPEG ou
SSH. Total de detecções não mede precisão. Para decidir qual modelo mantém a
qualidade, avalie os dois no mesmo conjunto anotado e revisado, com recall e
precisão; TensorRT/ONNX só deve ser comparado quando o runtime estiver instalado
e o resultado exportado for validado contra o checkpoint PyTorch.

### Comparar configurações do rastreamento

Também há o perfil experimental `configs/botsort_gado_rapido.yaml` (sem ReID,
buffer de 5 s). No trecho de 120 quadros do vídeo de teste, ele elevou o pipeline
de 42,8 para 43,7 FPS e manteve pico e IDs observados iguais aos do perfil padrão.
O ganho é pequeno e não mede qualidade de identidade; mantenha o padrão até
revisar trajetórias em vídeos anotados. Use `scripts/benchmark_rastreamento_yolo.py`
para repetir a comparação em outro trecho e gravar latência completa por quadro.

No ambiente da GPU, execute:

```bash
python scripts/diagnosticar_rastreamento.py /caminho/video.mp4 \
  --modelo /caminho/checkpoint_best_total.pth \
  --inicio 120 --quadros 1000 --output saidas/diagnostico_ids_v1
```

O comando processa sequencialmente os mesmos 1000 quadros: configuração anterior
em 512 (5 observações, novo ID a 0,5 e sem NMS), ajustes em 512 e ajustes em 768
(15 observações, novo ID a 0,6 e NMS a 0,6). Salva logs, diagnóstico detalhado por
ID e `comparacao.json`. A execução é sem transmissão e sem espera pelo FPS da
fonte. Para outro trecho, escolha início e quantidade de quadros apropriados.
O JSON deixa `ground_truth: null`: menor número de IDs não prova menor erro,
nem deve ser usado para ajustar a contagem ao número do título.

### Escolher a linha de contagem no solo com RF-DETR

Passe `--pick-ground-line /caminho/local/do/video.mp4` ao cliente RF-DETR.
Na janela, clique nos pontos **A** e **B** da linha azul e pressione **Enter**
para iniciar a transmissão. Pressione **R** para refazer a linha ou **Esc**
para cancelar. Use a mesma versão do vídeo nas duas máquinas, com o mesmo
enquadramento. O seletor usa o primeiro quadro reproduzido por `--inicio`.

Em um vídeo visto de cima, clique da esquerda para a direita para contar o
gado que cruza de baixo para cima. Inverta A e B para contar no sentido oposto.
O cliente imprime as coordenadas escolhidas. Passe essas coordenadas com
`--ground-line x1,y1,x2,y2` para repetir a posição em outra execução do clipe.

Para o DroneMegaDetector, acrescente `--class-id 1 --imgsz 1280 --nms-iou 1`.
Em vídeos de 24 FPS, `--vid-stride 3` processa cerca de oito quadros por segundo
de vídeo. Use a versão atualizada de `scripts/video_rfdetr_servidor.py` e do
pacote `gado_identifier` na GPU remota.

O registro acompanha pontos fixos do terreno. Use trechos aéreos contínuos
com o terreno visível. Quando o registro falha, o painel informa a falha e
aquele quadro fica fora da contagem. O resumo JSON inclui os horários de
cruzamento e o número de quadros sem registro.

### Reidentificação por aparência com RF-DETR

O preset experimental `configs/botsort_rfdetr_reid.yaml` ativa ReID com um
encoder externo, seguindo o [suporte do BoT-SORT](https://docs.ultralytics.com/modes/track/#enabling-re-identification-reid).
O RF-DETR continua detectando os animais. O modelo `yolo11n-cls.pt` extrai vetores
de aparência dos recortes das caixas para ajudar a associação de IDs. É um
classificador genérico pré-treinado, sem ajuste de identidade individual de
bovinos; não equivale a reconhecimento biométrico do rebanho.

Prepare o encoder no computador da GPU:

```bash
mkdir -p modelos
cd modelos
python -c 'from ultralytics import YOLO; YOLO("yolo11n-cls.pt")'
```

No visualizador, acrescente ao comando RF-DETR:

```bash
--reid-model /caminho/remoto/modelos/yolo11n-cls.pt \
--appearance-thresh 0.85 --proximity-thresh 0.3
```

`--reid-model` ativa o encoder externo; `--no-reid` desativa ReID no preset.
As duas opções não podem ser combinadas. Alternativamente, selecione o preset
com `--tracker-remoto /caminho/configs/botsort_rfdetr_reid.yaml`. O caminho
`model:` desse YAML é relativo à pasta do preset. Caminhos de `--reid-model`
são relativos ao diretório de execução remoto, ou absolutos.

O painel mostra `ReID ON/OFF`. O diagnóstico JSON registra número de chamadas,
recortes, embeddings produzidos, dimensão dos vetores e tempo de extração.
O FPS de processamento inclui essa etapa; o indicador `GPU: ... ms` no painel
continua medindo somente a detecção RF-DETR.

Para comparar ReID desligado e ligado nos mesmos quadros:

```bash
python scripts/diagnosticar_rastreamento.py /caminho/video.mp4 \
  --modelo /caminho/checkpoint_best_total.pth \
  --reid-model /caminho/modelos/yolo11n-cls.pt \
  --inicio 120 --quadros 1000 --output saidas/diagnostico_reid_v1
```

O encoder permanece opcional enquanto sua qualidade não for validada. BoT-SORT
combina aparência com proximidade espacial (IoU mínimo 0,3 neste preset) e mantém
o buffer de dez segundos. Ele não busca identidades já descartadas pelo tracker,
nem garante reencontro após longas saídas ou cortes de cena. Similaridade de pelagem
pode causar associações erradas; menos IDs não prova melhor contagem. A validação
de identidade exige conferir trajetórias ou anotar animais individuais.

No teste de integração na RTX 3060, nos mesmos 1.000 quadros a partir do segundo
120 do vídeo `100_cows_kanchanaburi.mp4`, o modo sem ReID confirmou 139 IDs e
processou 26,4 FPS; com `yolo11n-cls.pt`, confirmou 146 IDs e processou 11,8 FPS.
O encoder produziu 47.009 embeddings de dimensão 256. Isso confirma a extração
de aparência, mas não demonstra melhora da contagem; o modo permanece opcional.
O relatório local está em `saidas/diagnostico_reid_v1/comparacao.json`.

## Usar os pesos treinados

Treinos sem `--name` são salvos em `saidas/treinos/gado/` (ou uma pasta numerada em novas
execuções). Para usar os pesos resultantes:

```bash
python contador_ao_vivo.py dados/exemplos/video.mp4 --modelo saidas/treinos/gado/weights/best.pt
```


[Voltar ao README](../README.md)
