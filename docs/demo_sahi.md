# Demo YOLO com SAHI

O backend `sahi` divide cada quadro original em recortes sobrepostos, executa
YOLO e combina as detecções com GREEDYNMM/IOS antes de alimentar o BoT-SORT.
As classes `cow` e `cattle` são aceitas pelo nome: COCO usa `cow=19`, enquanto
o modelo ajustado do projeto usa `cow=0`. Ambas viram classe 0 na contagem.

Instale as dependências no ambiente da máquina que processa o vídeo:

```bash
python -m pip install -r requirements-sahi.txt
```

Para testar sem janela, processando 30 quadros na GPU:

```bash
python scripts/video_sahi_servidor.py VIDEO.mp4 \
  --modelo yolov8s.pt --tracker configs/botsort_sahi.yaml \
  --conf 0.65 --imgsz 512 --slice-size 512 --overlap 0.2 \
  --max-frames 30 --sem-video --resumo saidas/sahi_teste.json
```

`yolov8s.pt` baixa os pesos oficiais pré-treinados no COCO. Não é uma versão
do modelo ajustado em gado. Para usar um modelo ajustado, passe seu checkpoint
explicitamente em `--modelo`. SAHI é inferência; não treina pesos novos.

Na demo remota, use `scripts/video_gpu_cliente.py --backend sahi`, indicando
`--script-remoto /CAMINHO/scripts/video_sahi_servidor.py`, os caminhos remotos
do vídeo/modelo/preset e os argumentos de SSH já usados pelo cliente. Os
parâmetros `--slice-size`, `--overlap`, `--match-threshold` e `--min-frames`
são enviados ao servidor. O servidor deve ter acesso à pasta `src/` do projeto.
Para avaliar um trecho, use `--inicio 40 --max-frames 500`: em um vídeo de
25 FPS, são 20 segundos a partir do segundo 40. O relatório registra o início,
o limite e o FPS da fonte; `completo: false` significa que não se chegou ao fim
do arquivo original, inclusive quando o trecho limitado terminou normalmente.

`--imgsz 512` é o tamanho da entrada da rede em cada chamada; `--slice-size 512`
é o tamanho do recorte no quadro original. O SAHI também avalia o quadro inteiro.
Não reduza o quadro original antes dos recortes. Mais recortes aumentam o custo;
a transmissão pode ficar abaixo do FPS original do vídeo.

O preset SAHI desativa ReID: features de vários recortes não são embeddings
unificados de cada detecção. Mantém compensação de movimento da câmera.
`conf=0.65` filtra a exibição e a contagem; detecções até `track_low_thresh=0.1`
podem manter rastros existentes. IDs só entram na contagem confirmada após
15 observações (configurável). IDs ainda podem trocar ou se repetir.

O resumo JSON registra os parâmetros, o pico, os IDs confirmados e o tempo
médio de detecção. O campo `registros_jsonl` aponta para o arquivo ao lado
do resumo, com uma linha por quadro contendo a contagem, o tempo de detecção
e as sobreposições. No exemplo acima, o histórico fica em
`saidas/sahi_teste.quadros.jsonl`.

O tempo de detecção é medido após aquecimento, com CUDA sincronizado.
Inclui os recortes e a fusão e
exclui rastreamento, desenho, JPEG, rede e espera. Não representa FPS do pipeline
completo. Sem contagens manuais, não há MAE nem acurácia de contagem disponível.
Compare modelos na validação e reserve voos independentes para o teste final.
