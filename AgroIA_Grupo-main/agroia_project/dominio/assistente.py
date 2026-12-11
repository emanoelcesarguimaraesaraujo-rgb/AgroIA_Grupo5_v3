import re
import unicodedata
from .faq import FAQ


def limpar_texto(texto):
    """Padroniza acentos e caracteres para a classificação por regras."""
    texto = unicodedata.normalize("NFKD", str(texto).lower())
    texto = "".join(ch for ch in texto if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9 ]", " ", texto).strip()


def categoria_regra(texto):
    t = limpar_texto(texto)
    regras = {
        "praga": ["mancha", "folha", "fungo", "lagarta", "praga", "doenca"],
        "irrigacao": ["agua", "regar", "irrig", "seca"],
        "adubacao": ["adubac", "adubo", "fertiliz", "nutriente"],
        "clima": ["chuva", "calor", "frio", "umidade", "tempo"],
        "comercializacao": ["venda", "vender", "comercializ", "preco", "mercado", "cooperativa"],
    }
    for categoria, palavras in regras.items():
        if any(palavra in t for palavra in palavras):
            return categoria
    return "nao_identificada"


class AgroAssistente:
    def responder_duvida(self, texto):
        if not str(texto).strip():
            return "Digite uma dúvida para que eu possa classificá-la."
        categoria = categoria_regra(texto)
        if categoria == "nao_identificada":
            return "Não consegui categorizar com segurança. Encaminhe a dúvida a um técnico agrícola."
        candidatos = [item for item in FAQ if item[1] == categoria]
        if not candidatos:
            return "Não encontrei uma orientação para esse assunto. Encaminhe a dúvida a um técnico agrícola."
        return f"Categoria identificada: {categoria}. Orientação geral: {candidatos[0][2]}"
