# Relatório Técnico — AgroIA

**Trabalho Final — Deep Learning e Machine Learning**  
**Grupo 5 — Diagnóstico de doenças em plantas com assistente ao agricultor**  
UNI-CET — Engenharia de Computação com IA  
Integrantes: [preencher os cinco nomes]  
Professor: [preencher]  
Data: 11/12/2026

> Este é um texto-base estruturado. Antes de exportar para PDF, preencher os campos entre colchetes com dados reais e inserir gráficos gerados pelas execuções. Não apresentar métricas fictícias como resultado experimental.

## 1. Introdução e objetivo
O AgroIA é um protótipo acadêmico destinado a pequenos produtores fictícios do Piauí. A proposta recebe imagens de folhas para classificação preliminar e dúvidas em português para classificação por categoria e recuperação de orientações gerais. O sistema não substitui assistência agronômica.

## 2. Dados e preparação
Para visão computacional será utilizado um subconjunto de 3 a 5 culturas do PlantVillage, com foco inicial em tomate, milho e feijão, conforme disponibilidade das classes. Fonte, licença, versão e data de acesso: [preencher]. Quantidade por classe: [preencher]. A divisão treino/validação/teste foi [preencher] e realizada antes de qualquer aumento de dados. Para texto foram criadas perguntas sintéticas, sem dados pessoais, distribuídas em praga, irrigação, adubação, clima e comercialização. Quantidade por categoria: [preencher].

## 3. Funcionalidades
Obrigatórias: MLP climática em NumPy; CNN para imagem; LSTM e Transformer para categoria de pergunta; MobileNetV2 para transferência; embeddings para recuperar dúvidas semelhantes; comparação TensorFlow/PyTorch; avaliação e análise ética. Complementares selecionadas: (1) rejeição de folha desconhecida por limiar de confiança; (2) avaliação exploratória com fotos externas ao conjunto de treino.

## 4. Mapeamento da ementa
| Item | Módulo/função | Experimento e evidência |
|---|---|---|
| 3.1 | `fundamentos/perceptron_numpy.py`, `mlp_numpy.py`, `ativacoes.py` | XOR, verificação numérica do gradiente e comparação sigmoid/tanh/ReLU: [anexar CSV/gráfico] |
| 3.2 | `modelos/cnn_tf.py`, `cnn_torch.py` | CNN vs MLP achatada, aumento de dados, filtros: [resultados] |
| 3.3 | `modelos/rnn.py`, `transformer.py` | LSTM vs Transformer para categorias de perguntas: [F1/tempo] |
| 3.4 | `modelos/finetuning.py`, `embeddings.py` | zero vs congelado vs fine-tuning; TF vs Torch; similaridade: [resultados] |
| 3.5 | `avaliacao/metricas.py`, `vies.py`, `interpretacao.py`, `MODEL_CARD.md` | matriz de confusão, F1, ROC quando binário, análise de erros, Grad-CAM/atenção e subgrupos: [resultados] |

## 5. Fundamentos: perceptron e MLP
O perceptron calcula uma combinação linear dos atributos e aplica uma função degrau. Por isso, só separa classes por uma fronteira linear e não resolve XOR. A MLP contém uma camada oculta não linear e consegue representar fronteiras mais complexas.

Na retropropagação, para a saída sigmoide com entropia cruzada, o gradiente do logit de saída é `dZ2 = (A2 - Y)/m`. Então `dW2 = A1.T @ dZ2` e `db2 = soma(dZ2)`. O erro retorna à camada oculta: `dZ1 = (dZ2 @ W2.T) * f'(Z1)`, seguido de `dW1 = X.T @ dZ1` e `db1 = soma(dZ1)`. Os pesos são atualizados por descida do gradiente. A verificação numérica está em `testes/test_fundamentos.py`.

Comparação de ativações: inserir curvas de perda e acurácia por época para sigmoid, tanh e ReLU. Sigmoide e tanh podem saturar e produzir derivadas pequenas, causando desaparecimento do gradiente; ReLU mantém gradiente nas ativações positivas, embora possa ter unidades inativas.

## 6. Visão computacional
A CNN possui três blocos convolucionais (32, 64 e 128 filtros), ReLU e max-pooling, seguidos de dropout, pooling global e camadas densas. O aumento de dados inclui espelhamento horizontal e rotação leve. Comparar com MLP recebendo imagens achatadas, registrando número de parâmetros, tempo e desempenho. Inserir visualização de filtros/mapas da primeira camada e Grad-CAM após implementação e execução reais.

Resultados CNN × MLP: [tabela real]. Parâmetros: [preencher]. Tempo: [preencher]. Análise dos erros e classes confundidas: [preencher].

## 7. Processamento de linguagem natural
As perguntas passam por limpeza, tokenização, vocabulário e padding. A LSTM usa embeddings e recorrência para classificar uma das cinco categorias. O Transformer utiliza embedding posicional e atenção multi-cabeça. A atenção permite ponderar relações entre tokens sem depender apenas de processamento sequencial. Comparar F1 macro, F1 por categoria e tempo de treino/inferência.

Resultados LSTM × Transformer: [tabela real]. Exemplos de erro: [preencher].

## 8. Transferência e embeddings
MobileNetV2 será avaliada em três estratégias: treino do zero, extração de características com base congelada e fine-tuning parcial. Comparar desempenho, tempo e tamanho exportado. A busca por similaridade usa vetores de texto e similaridade do cosseno como baseline; registrar PCA/t-SNE e exemplos de recuperação. Comparar a CNN em TensorFlow/Keras e PyTorch com a mesma organização de camadas, split e hiperparâmetros.

Resultados das estratégias: [preencher]. TensorFlow × PyTorch: [preencher]. Embeddings/PCA: [preencher].

## 9. Avaliação e ética
Apresentar matriz de confusão, precisão, recall e F1 macro e por classe. Acurácia isolada pode mascarar desempenho ruim em classes minoritárias; por isso F1 macro é relevante. Verificar overfitting comparando curvas de treino e validação. Analisar erros por cultura, classe e, quando disponível, origem/condição da foto. Riscos incluem diferença entre imagens controladas e fotos de campo, iluminação, fundo e variedades regionais. O uso deve ser transparente, com revisão humana e sem recomendação automática de defensivos. Minimizar dados e observar LGPD se houver dados pessoais.

## 10. Estudo de caso estilo ENADE
Para uso offline em celulares simples por 20 mil agricultores, comparar CNN própria, MobileNetV2 e ResNet-50. A CNN própria pode ser ajustada ao conjunto, mas pode demandar mais dados e treino. MobileNetV2 tende a ser opção eficiente para dispositivos móveis por arquitetura compacta; ResNet-50 pode oferecer maior capacidade, com maior custo de memória e processamento. A decisão final deve depender de latência, tamanho, F1 por doença e testes em fotos reais de campo, não apenas acurácia no PlantVillage. Recomenda-se iniciar com MobileNetV2 em extração de características, medir latência/tamanho offline e realizar fine-tuning parcial se houver dados representativos. Implantar com limiar de rejeição, revisão técnica, monitoramento de erros e aviso claro de que não é diagnóstico definitivo.

## 11. Model Card
Consultar `MODEL_CARD.md` e completar após treino. Não declarar desempenho antes de avaliar no teste isolado.

## 12. Conclusão
[Escrever após experimentos: síntese dos resultados reais, limitações, melhor compromisso entre desempenho e custo e próximos passos.]

## 13. Declarações
**Uso de IA:** ferramenta de IA utilizada como apoio à estruturação, documentação e revisão de código; módulos afetados: [detalhar]. Todos os integrantes revisaram e executaram o código? [sim/não e explicação].

**Modelos pré-treinados:** MobileNetV2, origem TensorFlow/Keras Applications, pesos ImageNet; registrar licença e versão conforme documentação utilizada.

**Divisão de tarefas:** [nome + módulos/experimentos]. Todos os integrantes devem realizar commits e dominar o projeto.

## Referências
[Adicionar referência bibliográfica do PlantVillage, documentação TensorFlow, PyTorch, MobileNetV2 e referências científicas consultadas, com URLs e datas de acesso.]


## Uso de IA (complemento)
O Claude (Anthropic) foi usado como apoio em: index.html (introdução, gráfico, download CSV e novos botões), web_app.py (rotas de ativações, pergunta parecida, métricas e Grad-CAM), experimentos/executar_fundamentos.py e README.md.
