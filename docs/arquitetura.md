# Arquitetura

O projeto usa a estrutura Python `src/`. O `pyproject.toml` define o pacote,
as dependências e os comandos `contar-gado` e `gado-ao-vivo`.

## Código

| Arquivo | Responsabilidade |
| --- | --- |
| `src/gado_identifier/cli.py` | Argumentos e processamento de fotos, vídeos e pastas. |
| `src/gado_identifier/visualizacao.py` | Janela OpenCV, caixas, painel e controles. |
| `src/gado_identifier/detector.py` | Carregamento do YOLO, filtro da classe `cow` e tracking. |
| `src/gado_identifier/contador.py` | Regras de contagem por imagem, IDs e pico simultâneo. |
| `src/gado_identifier/caminhos.py` | Localização dos pesos, configuração e extensões aceitas. |
| `configs/botsort_gado.yaml` | Parâmetros do rastreador BoT-SORT. |
| `configs/treino_gpu.yaml` | Preset de treinamento para GPU NVIDIA com CUDA. |
| `scripts/preparar_dataset.py` | Conversão do ZIP local para dataset YOLO com manifesto. |
| `scripts/treinar.py` | Ajuste dos pesos e avaliação opcional no conjunto de teste. |
| `tests/test_contador.py` | Regressões das regras de contagem com modelos simulados. |
| `tests/test_treinamento.py` | Preset GPU, prioridade dos argumentos e validação de CUDA. |

Os scripts na raiz encaminham para o pacote e preservam a interface original.
A instalação suportada é a editável, a partir do checkout do repositório;
os recursos de `configs/` são localizados em relação a ele.

## Dados e resultados

`dados/exemplos/` recebe arquivos de entrada; `dados/dataset/` contém os dados
de treino. Os pesos de entrada ficam em `modelos/`, e as saídas em `saidas/`.
Esses diretórios são ignorados pelo Git, exceto pelos arquivos `.gitkeep`.
Nenhuma etapa de instalação ou teste depende do dataset local.

O treinamento grava pesos em `saidas/treinos/<nome>/weights/`. O melhor modelo
é selecionado pela validação, e `--avaliar-teste` executa a avaliação final
no conjunto reservado de teste. Veja [o guia de treinamento](treinamento.md).

## Automação

O workflow `.github/workflows/ci.yml` instala o pacote sem dependências de
inferência, verifica a sintaxe e executa os testes em Python 3.10 e 3.13.
Treinos e downloads de modelos não são executados no CI.

[Voltar ao README](../README.md)
