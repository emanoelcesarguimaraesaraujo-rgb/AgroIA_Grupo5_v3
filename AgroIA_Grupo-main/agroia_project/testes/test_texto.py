import pytest
from ..dominio.assistente import AgroAssistente,categoria_regra
from ..modelos.embeddings import buscar_similar

def test_texto_vazio(): assert 'Digite' in AgroAssistente().responder_duvida('  ')
def test_categoria(): assert categoria_regra('preciso irrigar a plantação')=='irrigacao'
def test_busca_vazia(): assert buscar_similar('','pergunta qualquer')
