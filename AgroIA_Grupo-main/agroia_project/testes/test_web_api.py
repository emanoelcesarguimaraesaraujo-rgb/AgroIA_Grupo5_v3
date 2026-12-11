from fastapi.testclient import TestClient
import web_app


def test_health_e_assistente():
    client = TestClient(web_app.app)
    assert client.get("/api/health").json()["grupo"] == 5
    response = client.post("/api/assistente", json={"pergunta": "Como cuidar da irrigação?"})
    assert response.status_code == 200
    assert response.json()["categoria"] == "irrigacao"


def test_pergunta_com_anexo_opcional(tmp_path, monkeypatch):
    monkeypatch.setattr(web_app, "UPLOADS", tmp_path)
    client = TestClient(web_app.app)
    response = client.post(
        "/api/pergunta-com-anexo",
        data={"pergunta": "O que devo observar na folha?"},
        files={"arquivo": ("folha.jpg", b"imagem-de-teste", "image/jpeg")},
    )
    assert response.status_code == 200
    assert response.json()["anexo_recebido"] is True
    assert (tmp_path / response.json()["arquivo_id"]).exists()


def test_sugestao_video(tmp_path, monkeypatch):
    monkeypatch.setattr(web_app, "UPLOADS", tmp_path)
    client = TestClient(web_app.app)
    response = client.post(
        "/api/sugestoes-video",
        data={"descricao": "Mostrar como observar uma folha"},
        files={"video": ("aula.mp4", b"video-de-teste", "video/mp4")},
    )
    assert response.status_code == 200
    assert response.json()["recebido"] is True
    assert (tmp_path / "sugestoes-video.jsonl").exists()


def test_comunidade_publica_e_lista(tmp_path, monkeypatch):
    monkeypatch.setattr(web_app, "UPLOADS", tmp_path)
    client = TestClient(web_app.app)
    posted = client.post(
        "/api/comunidade",
        data={"autor": "Horta", "texto": "Observe a parte de baixo das folhas."},
    )
    assert posted.status_code == 200
    assert posted.json()["publicado"] is True
    listed = client.get("/api/comunidade")
    assert listed.status_code == 200
    assert listed.json()["publicacoes"][0]["texto"] == "Observe a parte de baixo das folhas."
