# AgroIA — Grupo 5

**Autores:** Lucas Eduardo, Emanoel Cesar, Marcos Juan e João Luis.  
**Tema:** diagnóstico educativo de doenças em plantas com assistente ao agricultor.

O AgroIA é um protótipo acadêmico com interface web em português. O usuário navega por cinco áreas independentes: **Introdução**, **Fotos**, **Simulação / clima**, **Ajuda** e **Comunidade**. O perfil fica no canto superior direito. O painel da Introdução resume atividades registradas no navegador.

> **Limites do protótipo:** os dados climáticos e o gráfico temporal são ilustrativos/sintéticos; não são previsão meteorológica nem diagnóstico agronômico. O mural da Comunidade salva as publicações no servidor (`uploads/comunidade.jsonl`), visíveis a quem usa a mesma instância. O recebimento de anexos em perguntas não significa que a IA os analisou. O diagnóstico por imagem depende de pesos CNN treinados, que não são distribuídos neste repositório.

## 1. Como abrir o site

Recomendado: Python 3.10 ou 3.11.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
source .venv/bin/activate
pip install -r requirements.txt
python -m uvicorn web_app:app --reload
```

Abra `http://127.0.0.1:8000`. Para executar a demonstração de terminal, use `python main.py`.

## 2. Caminho do usuário no site

1. **Introdução:** apresentação do AgroIA e painel de indicadores locais.
2. **Fotos:** seleção da cultura, envio de foto e acesso ao assistente para perguntas.
3. **Simulação / clima:** controles de umidade, temperatura e chuva; escolha de mês/ano e dia inicial/final; execução da MLP e visualização do gráfico de linhas ilustrativo.
4. **Ajuda:** videoaulas, instruções visuais, leitura em voz alta e informações técnicas.
5. **Comunidade:** mural salvo no servidor e formulário de sugestão de vídeo.
6. **Perfil:** botão no canto superior direito; apelido e cultura ficam no armazenamento local do navegador.

O botão **Acessibilidade** ativa um modo básico de fonte ampliada, alto contraste e foco mais evidente. O site também usa rótulos, botões grandes, mensagens acessíveis e suporte a leitura em voz alta. A disponibilidade do microfone depende do navegador.

## 3. Como o HTML se conecta ao Python

`index.html` é a interface. O JavaScript chama a API servida por `web_app.py`:

| Rota | Uso na interface | Módulo Python relacionado |
|---|---|---|
| `GET /` | Entrega o HTML | `web_app.py` |
| `GET /api/health` | Verificação do servidor | `web_app.py` |
| `POST /api/assistente` | Resposta a perguntas digitadas/selecionadas | `dominio/assistente.py`, `dominio/faq.py` |
| `POST /api/risco-climatico` | Resultado da MLP climática | `treino/treinar.py`, `fundamentos/mlp_numpy.py` |
| `POST /api/diagnostico` | Classificação de foto, quando houver pesos | `modelos/cnn_tf.py` ou `modelos/cnn_torch.py` e `modelos_salvos/` |
| `POST /api/pergunta-com-anexo` | Recebe pergunta com arquivo opcional; não interpreta o arquivo | `dominio/assistente.py` e armazenamento em `uploads/` |
| `POST /api/sugestoes-video` | Recebe sugestão de vídeo para triagem | `uploads/` |
| `GET /api/comunidade` e `POST /api/comunidade` | Lista e publica dicas, fotos e vídeos no mural compartilhado da instância | `uploads/` e `uploads/comunidade.jsonl` |
| `/videos/...` | Serve vídeos e legendas locais | pasta `videos/` |

A simulação do gráfico de linhas é gerada no navegador com valores explicitamente sintéticos. O retorno da API MLP é apresentado separadamente como demonstração. O gráfico não é uma série observada nem uma previsão real.

## 4. Mapa completo dos arquivos do repositório

### Arquivos da raiz — interface e execução

- `index.html` — página principal: estilos, navegação por áreas, introdução, dashboard, fotos, assistente, simulação, gráfico de linhas, ajuda, mural, perfil, acessibilidade e chamadas HTTP à API.
- `web_app.py` — servidor FastAPI; publica o HTML, vídeos e mídias comunitárias, expõe as rotas usadas pelo JavaScript, recebe anexos e carrega os modelos quando disponíveis.
- `main.py` — versão de demonstração em terminal. Permite experimentar o assistente e a MLP sem abrir o navegador; não é o servidor do site.
- `requirements.txt` — dependências Python da interface, API, modelos, treinamento e testes.
- `README.md` — este guia de instalação, navegação, integração e mapa de arquivos.
- `MODEL_CARD.md` — ficha do modelo, uso pretendido, limitações, riscos e informações de treinamento que o grupo deve completar com resultados reais.
- `.gitignore` — evita enviar ambientes virtuais, caches, dados locais, pesos e uploads privados ao Git.
- `dados/README.md` — aponta as regras para registrar a origem e licença dos dados.
- `notebooks/README.md` — explica o espaço reservado para notebooks de exploração; não há notebook obrigatório para executar o site.
- `uploads/.gitkeep` — mantém a pasta de recebimento no Git sem publicar arquivos enviados por usuários. Arquivos e publicações reais ficam no servidor em execução e são ignorados pelo Git.
- `videos/README.md` — lista os nomes esperados de videoaulas e orientações para adicionar MP4/VTT. Os vídeos em si precisam ser fornecidos pela equipe.

### Pacote `agroia_project/` — código de IA e avaliação

- `agroia_project/__init__.py` — identifica o pacote Python principal.
- `agroia_project/fundamentos/__init__.py` — inicializa o subpacote de fundamentos.
- `agroia_project/fundamentos/perceptron_numpy.py` — Perceptron implementado com NumPy para os fundamentos acadêmicos.
- `agroia_project/fundamentos/mlp_numpy.py` — MLP NumPy usada pela simulação climática e pelos experimentos de fundamentos.
- `agroia_project/fundamentos/ativacoes.py` — funções de ativação e derivadas comparadas nos experimentos.
- `agroia_project/dominio/__init__.py` — inicializa o pacote de regras do domínio.
- `agroia_project/dominio/assistente.py` — regras e geração de respostas do assistente, chamadas pela API web.
- `agroia_project/dominio/faq.py` — exemplos de perguntas/respostas e categorias para a recuperação do assistente.
- `agroia_project/treino/__init__.py` — inicializa os módulos de treinamento.
- `agroia_project/treino/sementes.py` — configura sementes para reprodutibilidade.
- `agroia_project/treino/treinar.py` — treinamento da MLP climática NumPy chamada por `web_app.py`.
- `agroia_project/treino/treinar_cnn_tf.py` — treinamento da CNN em TensorFlow/Keras.
- `agroia_project/treino/treinar_cnn_torch.py` — treinamento da CNN em PyTorch.
- `agroia_project/treino/treinar_texto.py` — treinamento/experimentos do classificador de texto.
- `agroia_project/treino/treinar_finetuning.py` — fine-tuning/extração de características do modelo pré-treinado.
- `agroia_project/modelos/__init__.py` — inicializa o pacote de arquiteturas.
- `agroia_project/modelos/cnn_tf.py` — arquitetura CNN TensorFlow/Keras.
- `agroia_project/modelos/cnn_torch.py` — arquitetura CNN PyTorch.
- `agroia_project/modelos/rnn.py` — arquitetura recorrente/LSTM para texto.
- `agroia_project/modelos/transformer.py` — arquitetura Transformer para texto.
- `agroia_project/modelos/texto.py` — pré-processamento e classificação textual.
- `agroia_project/modelos/embeddings.py` — vetores semânticos/embeddings para comparação e recuperação.
- `agroia_project/modelos/finetuning.py` — suporte ao ajuste fino e extração com modelo pré-treinado.
- `agroia_project/modelos_salvos/.gitkeep` — mantém a pasta de pesos; os pesos reais devem ser gerados pela equipe e não estão incluídos.
- `agroia_project/dados/__init__.py` — inicializa o pacote de preparação de dados.
- `agroia_project/dados/preparar_imagens.py` — organiza imagens e cria divisões de treino, validação e teste antes do aumento de dados.
- `agroia_project/dados/README.md` — documenta fonte/licença do PlantVillage, dados sintéticos de texto e regras de separação/privacidade.
- `agroia_project/experimentos/__init__.py` — inicializa o pacote de experimentos.
- `agroia_project/experimentos/executar_fundamentos.py` — executa XOR e experimentos básicos do Perceptron/MLP.
- `agroia_project/experimentos/comparar_ativacoes.py` — compara funções de ativação.
- `agroia_project/experimentos/comparar_mlp_cnn.py` — compara abordagem MLP e CNN para imagens.
- `agroia_project/experimentos/comparar_frameworks.py` — compara implementações/frameworks de visão computacional.
- `agroia_project/experimentos/resultados.csv` — tabela-modelo para registrar resultados realmente medidos; não preencher com métricas inventadas.
- `agroia_project/avaliacao/__init__.py` — inicializa o pacote de avaliação.
- `agroia_project/avaliacao/metricas.py` — cálculo de métricas, incluindo F1 e matriz de confusão.
- `agroia_project/avaliacao/gerar_graficos.py` — geração de gráficos de avaliação a partir dos resultados.
- `agroia_project/avaliacao/interpretacao.py` — ferramentas de interpretação/visualização de modelos.
- `agroia_project/avaliacao/vies.py` — análise de viés, erros e limitações por grupos/cenários.
- `agroia_project/testes/__init__.py` — inicializa o pacote de testes.
- `agroia_project/testes/test_fundamentos.py` — testes de Perceptron, MLP e fundamentos.
- `agroia_project/testes/test_metricas.py` — testes das métricas de avaliação.
- `agroia_project/testes/test_modelos.py` — testes das arquiteturas de modelos.
- `agroia_project/testes/test_texto.py` — testes do pipeline de texto.
- `agroia_project/testes/test_web_api.py` — testes das rotas e integração web.
- `agroia_project/relatorio/RELATORIO_TECNICO_BASE.md` — estrutura inicial do relatório técnico a completar com experimentos reais.
- `agroia_project/relatorio/RELATORIO_TECNICO_BASE.pdf` — versão PDF da estrutura inicial do relatório.
- `agroia_project/relatorio/ROTEIRO_DEFESA.md` — roteiro para apresentação e defesa do projeto.

Os módulos de treinamento, avaliação e experimentos não são carregados diretamente pelo HTML. Eles dão suporte ao backend e às entregas acadêmicas; a página conversa com eles por meio das rotas de `web_app.py`. Assim, cada arquivo tem uma função documentada, mas nem todos são necessários para apenas abrir a página.

## 5. Dados, modelos e resultados

O projeto não redistribui PlantVillage. Antes de treinar, obtenha os dados de uma fonte pública, verifique a licença da cópia específica e registre URL, licença e data em `agroia_project/dados/README.md`. Em seguida, prepare os dados:

```bash
python -m agroia_project.dados.preparar_imagens --origem agroia_project/dados/PlantVillage --saida agroia_project/dados/folhas_split
python -m agroia_project.treino.treinar_cnn_tf --dados agroia_project/dados/folhas_split
python -m agroia_project.treino.treinar_cnn_torch --dados agroia_project/dados/folhas_split
```

Os pesos CNN devem ser colocados em `agroia_project/modelos_salvos/` conforme os nomes esperados pelo backend. Sem pesos, a rota de diagnóstico de imagem informa que o modelo ainda não foi treinado. Não use o conjunto de teste para ajustar hiperparâmetros.

## 6. Testes

```bash
pytest agroia_project/testes -q
```

Registre a versão das bibliotecas, hardware, sementes e resultados reais. A interface não deve ser apresentada como diagnóstico clínico/agronômico nem como previsão do tempo.

## 7. Autoria e uso de IA

**Autores informados:** Lucas Eduardo, Emanoel Cesar, Marcos Juan e João Luis. Todos os integrantes devem revisar o código, compreender as partes entregues, executar os testes e manter commits que demonstrem suas contribuições. Ferramentas de IA podem apoiar documentação e revisão, mas o grupo deve declarar os usos efetivos e validar cada alteração.


## Experimentos NumPy

```bash
python -m agroia_project.experimentos.executar_fundamentos
```
