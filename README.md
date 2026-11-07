# Contador de Gado

Detecção e contagem de gado em fotos e vídeos de drone com YOLO. O projeto
processa arquivos e pastas, acompanha animais em vídeo e permite ajustar
pesos com um dataset anotado.

## Instalação

Requer Python 3.10 ou superior. Na raiz do repositório:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

A instalação editável utiliza o código em `src/` e a configuração em `configs/`.
A visualização com OpenCV requer um ambiente gráfico; a contagem em lote pode
ser executada pelo terminal. GPU é opcional.

## Início rápido

Coloque suas fotos ou vídeos em `dados/exemplos/` e os pesos locais em `modelos/`.

```bash
# Contar animais em uma foto ou vídeo
contar-gado dados/exemplos/foto.jpg
contar-gado dados/exemplos/video.mp4 --salvar saidas/ --conf 0.4

# Visualizar detecções, IDs e contagens
gado-ao-vivo dados/exemplos/video.mp4 --modelo modelos/yolo12s.pt
```

Os comandos originais `python contador_gado.py` e `python contador_ao_vivo.py`
continuam disponíveis. Use `--help` para consultar as opções. Pesos oficiais
podem ser baixados pelo Ultralytics quando não estiverem disponíveis localmente.

## Estrutura

```text
.
├── .github/                 # Testes automáticos e templates de colaboração
├── configs/                 # Configuração do rastreador BoT-SORT
├── dados/
│   ├── dataset/             # Dataset local (ignorado pelo Git)
│   └── exemplos/            # Fotos e vídeos locais (ignorados pelo Git)
├── docs/                    # Uso, treinamento e arquitetura
├── modelos/                 # Pesos locais (ignorados pelo Git)
├── saidas/                  # Resultados e treinos (ignorados pelo Git)
├── scripts/                 # Preparação do dataset e treinamento
├── src/gado_identifier/     # Implementação do pacote Python
├── tests/                   # Testes de regressão
├── contador_gado.py         # Entrada original para processamento em lote
├── contador_ao_vivo.py      # Entrada original para visualização
├── CONTRIBUTING.md          # Como desenvolver e contribuir
├── pyproject.toml           # Metadados, dependências e comandos do pacote
└── requirements.txt         # Dependências de execução
```

## Documentação

- [Uso e opções de contagem](docs/uso.md)
- [Preparação do dataset e treinamento](docs/treinamento.md)
- [Treinamento na GPU NVIDIA](docs/treinamento.md#treinamento-na-gpu-nvidia)
- [Arquitetura e organização dos arquivos](docs/arquitetura.md)
- [Guia de contribuição](CONTRIBUTING.md)

## Testes

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

Os testes usam modelos simulados, sem GPU ou download de pesos. O GitHub
Actions executa os testes em Python 3.10 e 3.13 em pushes e pull requests.

## Docker

Para usar o mesmo ambiente nas máquinas local e GPU, veja o [guia de Docker](docs/docker.md).

## Limitações

As contagens são estimativas. A troca de IDs pode inflar o total de animais
distintos; o pico simultâneo pode subestimar grupos que aparecem em momentos
diferentes. Fotos e vídeos com animais pequenos ou oclusos exigem avaliação
com dados representativos. Consulte [o significado das contagens](docs/uso.md#o-que-as-contagens-representam).

Datasets, mídias, pesos e resultados não fazem parte do repositório. As pastas
locais são preservadas por arquivos `.gitkeep`.
