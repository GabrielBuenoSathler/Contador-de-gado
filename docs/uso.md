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

### O que as contagens representam

- **Foto:** quantidade de detecções da classe `cow`.
- **Vídeo em lote:** quantidade de IDs distintos e pico simultâneo.
- **Vídeo visual:** contagem atual, pico simultâneo, IDs válidos e IDs brutos.
  `--min-frames` define quantas aparições tornam um ID válido; padrão: 8.

São estimativas: trocar o ID de um animal pode inflar o total de IDs. O pico
simultâneo pode subestimar o rebanho quando grupos aparecem em momentos
diferentes. O rótulo “Bois” no painel corresponde ao pico, não a um censo garantido.


[Voltar ao README](../README.md)
