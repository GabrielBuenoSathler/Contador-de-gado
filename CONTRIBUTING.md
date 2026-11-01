# Como contribuir

Abra uma issue para relatar problemas ou propor mudanças. Para correções,
descreva o comando executado, o ambiente e como reproduzir o comportamento.

## Ambiente de desenvolvimento

Use Python 3.10 ou superior e execute na raiz do repositório:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Mantenha a implementação em `src/gado_identifier/`, tarefas de preparação e
treino em `scripts/`, testes em `tests/` e documentação em `docs/`.
Os scripts `contador_gado.py` e `contador_ao_vivo.py` preservam os comandos originais.

## Validação

Os testes de contagem usam modelos simulados, sem GPU ou download de pesos:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
python -m compileall -q src scripts tests contador_gado.py contador_ao_vivo.py
python contador_gado.py --help
```

Para trabalhar apenas nesses testes, é suficiente instalar o pacote com
`python -m pip install PyYAML` e `python -m pip install --no-deps -e .`.
O PyYAML é usado pelos testes dos presets de treinamento. Inferência, interface visual e treino
exigem as dependências completas.

O GitHub Actions executa a validação em Python 3.10 e 3.13.

## Pull requests

Crie uma branch para a alteração e use commits com descrições objetivas.
No pull request, explique o problema, o comportamento final e a validação.
Adicione testes quando alterar regras de contagem ou comportamento relevante.
Use quatro espaços em Python e siga o `.editorconfig`.

Dados, vídeos, pesos e saídas de treino permanecem locais e são ignorados
pelo Git. Para mudanças de treinamento, documente origem dos dados, divisão
dos conjuntos, parâmetros e métricas, sem anexar os arquivos grandes.
Consulte [o guia de treinamento](docs/treinamento.md).
