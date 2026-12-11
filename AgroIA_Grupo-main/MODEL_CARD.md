# Model Card — AgroIA Folhas

## Identificação
- Nome: AgroIA Folhas (modelo principal de classificação de imagens)
- Versão: preencher após treino
- Autores: Lucas Eduardo, Emanoel Cesar, Marcos Juan e João Luis
- Estado: arquitetura implementada; pesos e métricas dependem do treino real

## Uso pretendido
Apoio educacional à identificação preliminar de classes de doenças em folhas de culturas selecionadas. Não é diagnóstico agronômico definitivo.

## Dados
PlantVillage (subconjunto de 3–5 culturas) conforme licença confirmada pelo grupo. Registrar classes, quantidades, divisão e transformações em `dados/README.md`. Não usar dados pessoais.

## Arquitetura
CNN própria com três blocos convolucionais, ReLU e max-pooling, dropout, pooling global e classificador denso. Comparação adicional com MobileNetV2 pré-treinada.

## Avaliação
Preencher somente após execução: matriz de confusão, precisão, recall e F1 macro/por classe, acurácia, tempo de treino/inferência e curvas treino/validação. Incluir resultados no teste mantido isolado.

## Limitações e riscos
Fotos de laboratório podem diferir de fotos de campo; iluminação, fundo, câmera, estágio da doença e variedade podem alterar previsões. Classes desbalanceadas e dados de poucas regiões podem gerar viés. Confiança alta não garante diagnóstico correto.

## Supervisão humana
Baixa confiança ou classe desconhecida deve ser encaminhada para avaliação de técnico/agronômo. Não sugerir aplicação/dose de defensivos.

## Privacidade e LGPD
Evitar coletar localização precisa, nome, telefone ou dados de identificação. Se futuramente houver dados pessoais, definir finalidade, base legal, minimização, segurança, retenção e direitos dos titulares conforme LGPD.

## Mudanças
Registrar versão do dataset, código, hiperparâmetros, pesos, métricas e data de cada atualização.
