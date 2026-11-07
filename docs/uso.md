# Uso

Execute os comandos abaixo na raiz do repositório, com o ambiente virtual ativo.

Os comandos originais continuam disponíveis:

```bash
# Foto, vídeo ou pasta inteira
python contador_gado.py dados/exemplos/foto.jpg
python contador_gado.py dados/exemplos/video.mp4 --salvar saidas/ --conf 0.4
python contador_gado.py dados/exemplos/

# Janela com caixas, IDs e contagens durante o processamento
python contador_ao_vivo.py dados/exemplos/video.mp4
```

Após `pip install -e .`, também há comandos de terminal:

```bash
contar-gado dados/exemplos/video.mp4 --salvar saidas/
gado-ao-vivo dados/exemplos/video.mp4 --modelo yolo12s.pt
```

Na janela, **Espaço** pausa/continua e **Q** ou **Esc** encerra.

### Modelos e configuração

Coloque os pesos locais em `modelos/`. Ao informar apenas um nome,
como `--modelo yolo12s.pt`, o programa procura primeiro no diretório atual e
depois em `modelos/`. Caminhos explícitos também são aceitos. Se não encontrar
o peso localmente, o YOLO recebe o nome e pode baixar um modelo oficial.

O modo em lote usa `yolov8n.pt` por padrão; o visual usa `yolo12s.pt`.
A configuração padrão de tracking é localizada em relação ao repositório,
independentemente do diretório de execução. Para substituir:

```bash
python contador_gado.py dados/exemplos/video.mp4 --tracker bytetrack.yaml
```

Use `--help` em qualquer comando para consultar todas as opções.

### Assistir localmente usando uma GPU remota

Os scripts `scripts/video_gpu_servidor.py` e `scripts/video_gpu_cliente.py`
processam o vídeo com CUDA no computador remoto e exibem os quadros anotados
em uma janela local. A conexão usa SSH pelo IP do Tailscale, sem abrir uma
porta de streaming. Requer acesso SSH por chave, PyTorch com CUDA,
Ultralytics, OpenCV e `lap>=0.5.12` no ambiente virtual remoto.

Copie o servidor e o vídeo para o computador com GPU:

```bash
ssh usuario@IP_TAILSCALE 'mkdir -p /tmp/gado_video'
scp scripts/video_gpu_servidor.py dados/exemplos/video.mp4 usuario@IP_TAILSCALE:/tmp/gado_video/
```

Execute no computador local, ajustando os caminhos do ambiente remoto:

```bash
python scripts/video_gpu_cliente.py \
  --host usuario@IP_TAILSCALE \
  --python-remoto /caminho/projeto/.venv/bin/python \
  --script-remoto /tmp/gado_video/video_gpu_servidor.py \
  --video-remoto /tmp/gado_video/video.mp4 \
  --modelo-remoto /caminho/projeto/treinos/treino/weights/best.pt \
  --tracker-remoto /caminho/projeto/configs/botsort_gado.yaml
```

O painel informa a GPU utilizada, os FPS recebidos, as detecções atuais,
o pico simultâneo e os IDs acumulados. A transmissão usa imagens JPEG de
até 1280 pixels de largura, com inferência em 960 pixels. A velocidade
depende da GPU e da conexão; o envio respeita o FPS original do vídeo.
**Espaço** congela a exibição; ao continuar, volta ao quadro mais recente.
**Q**, **Esc** ou fechar a janela encerra a conexão e o processamento remoto.
O último quadro permanece visível ao terminar o vídeo. Logs e erros do
servidor ficam em `saidas/gpu_remota.log`.

Para reduzir o custo, `--imgsz 640` reduz a entrada do detector e
`--vid-stride 2` analisa um quadro a cada dois. `--adaptive` escolhe entre
quadros consecutivos e alternados usando movimento local após compensar o
movimento global da câmera; use um destes modos por vez. Saltar quadros reduz
detalhes temporais e pode aumentar quebras de ID. Para contar passagem por uma
linha ou entrada numa região, use coordenadas normalizadas de 0 a 1, relativas
à largura e altura do vídeo:

```bash
--count-line 0.1,0.5,0.9,0.5
# ou
--count-region 0.3,0.2,0.7,0.8
```

Acrescente `--fullscreen` ao comando do cliente para abrir a visualização em
tela cheia.

O contador registra uma passagem por ID durante o vídeo. Para revisar caixas
quase duplicadas, informe `--report-local saidas/overlap.jsonl`; o cliente
baixa o arquivo ao terminar. Também é possível escolher o destino remoto com
`--report-remoto`; os pares
que excedem `--overlap-iou` ou `--overlap-ios` ficam destacados em vermelho e
registrados por quadro. Eles são sinalizados, não removidos automaticamente,
pois vacas lado a lado podem ter caixas legítimas sobrepostas. `--iou` ajusta o
NMS do YOLO antes do rastreamento.

### O que as contagens representam

- **Foto:** quantidade de detecções da classe `cow`.
- **Vídeo em lote:** quantidade de IDs distintos e pico simultâneo.
- **Vídeo visual:** contagem atual, pico simultâneo, IDs válidos e IDs brutos.
  `--min-frames` define quantas aparições tornam um ID válido; padrão: 8.

São estimativas: trocar o ID de um animal pode inflar o total de IDs. O pico
simultâneo pode subestimar o rebanho quando grupos aparecem em momentos
diferentes. O rótulo “Bois” no painel corresponde ao pico, não a um censo garantido.


[Voltar ao README](../README.md)
