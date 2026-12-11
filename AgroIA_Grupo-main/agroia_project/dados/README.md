# Dados e licenças

## Imagens
Conjunto planejado: **PlantVillage**, subconjunto de 3 a 5 culturas (sugestão: tomate, milho e feijão), conforme o enunciado. O repositório não redistribui imagens. O grupo deve registrar aqui:
- URL exata da cópia baixada;
- autor/instituição e referência do conjunto;
- licença/termos aplicáveis à versão utilizada;
- data de acesso;
- culturas e classes incluídas;
- quantidade por classe e hash/identificação do arquivo original, se disponível.

Não presumir que toda cópia espelhada tem a mesma licença. Verificar a licença da fonte antes de publicar imagens.

## Texto
Perguntas sintéticas em português criadas pelo grupo, sem dados pessoais reais. Categorias: praga, irrigação, adubação, clima e comercialização. As amostras iniciais em `dominio/faq.py` são apenas exemplos para demonstração; ampliar e revisar antes do experimento.

## Separação
`preparar_imagens.py` faz a separação treino/validação/teste antes de qualquer aumento de dados. Semente 42. A pasta de teste deve ser usada somente na avaliação final. Evitar que fotos quase duplicadas da mesma origem apareçam em divisões diferentes.
