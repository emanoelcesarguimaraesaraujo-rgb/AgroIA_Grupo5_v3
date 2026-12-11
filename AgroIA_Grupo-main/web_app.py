"""Servidor web AgroIA — Grupo 5. Execute na raiz: python -m uvicorn web_app:app --reload."""
from __future__ import annotations
import csv, json, re, sys
from functools import lru_cache
from pathlib import Path
from io import BytesIO
from uuid import uuid4

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT / "agroia_project"
from agroia_project.dominio.assistente import AgroAssistente, categoria_regra, limpar_texto
from agroia_project.avaliacao.interpretacao import gradcam
from agroia_project.modelos.embeddings import buscar_similar
from agroia_project.dominio.faq import FAQ
from agroia_project.treino.treinar import treinar_mlp_clima

VIDEOS = ROOT / "videos"
UPLOADS = ROOT / "uploads"
MODELS = PROJECT / "modelos_salvos"
for folder in (VIDEOS, UPLOADS, MODELS):
    folder.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="AgroIA — Grupo 5", version="1.0.0")
app.mount("/videos", StaticFiles(directory=str(VIDEOS)), name="videos")
app.mount("/uploads", StaticFiles(directory=str(UPLOADS)), name="uploads")
assistente = AgroAssistente()

@app.get("/")
def home():
    page = ROOT / "index.html"
    if not page.exists():
        raise HTTPException(404, "index.html não encontrado na raiz do projeto.")
    return FileResponse(page, media_type="text/html; charset=utf-8")

@app.get("/api/health")
def health():
    return {"status":"ok", "grupo":5, "tema":2, "pagina":(ROOT/"index.html").exists(),
            "videos":VIDEOS.exists(), "cnn_treinada":(MODELS/"cnn_folhas.keras").exists() or (MODELS/"cnn_folhas.pt").exists()}

class Pergunta(BaseModel):
    pergunta: str = Field(min_length=1, max_length=500)

@app.post("/api/assistente")
def responder(dados: Pergunta):
    texto = dados.pergunta.strip()
    if not texto: raise HTTPException(400, "Digite uma pergunta.")
    categoria = categoria_regra(texto)
    return {"categoria":categoria, "resposta":assistente.responder_duvida(texto)}

@lru_cache(maxsize=1)
def modelo_clima():
    return treinar_mlp_clima(activation="relu")

class Clima(BaseModel):
    umidade: float = Field(ge=20, le=100)
    temperatura: float = Field(ge=15, le=40)
    chuva_acumulada: float = Field(ge=0, le=100)
    cultura: str = Field(default="não informada", max_length=60)

@app.post("/api/risco-climatico")
def risco(d: Clima):
    model, acc = modelo_clima()
    x = np.array([[d.umidade/100, d.temperatura/40, d.chuva_acumulada/100]], dtype=float)
    p = float(model.predict_proba(x)[0,0])
    return {"risco":"alto" if p >= .5 else "baixo", "probabilidade_sintetica":p,
            "acuracia_validacao_sintetica":float(acc), "cultura":d.cultura,
            "aviso":"Demonstração baseada em dados sintéticos. Não é previsão meteorológica nem diagnóstico."}

@app.get("/api/ativacoes")
@lru_cache(maxsize=1)
def ativacoes():
    res=[]
    for a in ("sigmoid","tanh","relu"):
        m,acc=treinar_mlp_clima(a)
        res.append({"ativacao":a,"acuracia":acc,"perda":float(m.loss_history[-1])})
    return {"resultados":res}

@app.post("/api/pergunta-parecida")
def parecida(dados: Pergunta):
    i,s=buscar_similar(limpar_texto(dados.pergunta),[limpar_texto(q[0]) for q in FAQ])[0]
    if s<=0: return {"encontrada":False}
    return {"encontrada":True,"pergunta":FAQ[i][0],"resposta":FAQ[i][2],"similaridade":float(s)}

@app.get("/api/metricas")
def metricas():
    arq=PROJECT/"experimentos"/"resultados.csv"
    if not arq.exists(): return {"linhas":[]}
    with arq.open(encoding="utf-8") as f: return {"linhas":list(csv.DictReader(f))}

@app.post("/api/gradcam")
async def mapa_calor(imagem: UploadFile=File(...)):
    pack=carregar_cnn()
    if pack["tipo"]!="keras": raise HTTPException(503,"Grad-CAM disponível apenas para a CNN Keras.")
    data=await imagem.read()
    if not data or len(data)>8*1024*1024: raise HTTPException(413,"Envie uma imagem de até 8 MB.")
    try: foto=ImageOps.exif_transpose(Image.open(BytesIO(data))).convert("RGB").resize((128,128))
    except (UnidentifiedImageError,OSError,ValueError): raise HTTPException(400,"Imagem inválida.")
    modelo=pack["modelo"]
    conv=[c.name for c in modelo.layers if c.__class__.__name__=="Conv2D"][-1]
    mapa=gradcam(modelo,np.asarray(foto,dtype=np.float32)[None,...],conv)
    calor=np.asarray(Image.fromarray(np.uint8(mapa*255)).resize((128,128)),dtype=np.float32)/255
    mix=np.asarray(foto,dtype=np.float32)*(1-.6*calor[...,None])+np.array([255,0,0])*(.6*calor[...,None])
    saida=BytesIO(); Image.fromarray(np.uint8(mix)).save(saida,"PNG")
    return Response(saida.getvalue(),media_type="image/png")

def safe_name(name):
    suffix=Path(name or "").suffix.lower()
    if suffix not in {".jpg",".jpeg",".png",".webp",".mp4",".webm"}: suffix=""
    return f"{uuid4().hex}{suffix}"

async def store_upload(file: UploadFile, allowed_prefixes, max_bytes):
    ctype=(file.content_type or "").lower()
    if not any(ctype.startswith(p) for p in allowed_prefixes):
        raise HTTPException(415, "Tipo de arquivo não permitido.")
    data=await file.read()
    if not data: raise HTTPException(400, "Arquivo vazio.")
    if len(data)>max_bytes: raise HTTPException(413, f"Arquivo acima do limite de {max_bytes//(1024*1024)} MB.")
    name=safe_name(file.filename)
    (UPLOADS/name).write_bytes(data)
    return name

@app.post("/api/pergunta-com-anexo")
async def pergunta_anexo(pergunta: str = Form(...), arquivo: UploadFile | None = File(default=None)):
    if not pergunta.strip(): raise HTTPException(400,"Escreva a pergunta.")
    saved=None
    if arquivo:
        saved=await store_upload(arquivo, ("image/","video/"), 25*1024*1024)
    return {"categoria":categoria_regra(pergunta), "resposta":assistente.responder_duvida(pergunta),
            "anexo_recebido":bool(saved), "arquivo_id":saved,
            "aviso":"O anexo foi recebido para demonstração; não foi analisado pela CNN." if saved else "Nenhum anexo enviado."}

@app.post("/api/sugestoes-video")
async def sugestao_video(video: UploadFile = File(...), descricao: str = Form(default="")):
    name=await store_upload(video, ("video/mp4","video/webm"), 25*1024*1024)
    # Guarda descrição separada para triagem pela equipe, sem associar a pessoa.
    with (UPLOADS/"sugestoes-video.jsonl").open("a",encoding="utf-8") as f:
        f.write(json.dumps({"arquivo":name,"descricao":descricao[:300]},ensure_ascii=False)+"\n")
    return {"recebido":True,"arquivo_id":name,"mensagem":"Sugestão recebida para avaliação da equipe."}

@app.get("/api/comunidade")
def listar_comunidade():
    arquivo = UPLOADS / "comunidade.jsonl"
    if not arquivo.exists(): return {"publicacoes": []}
    posts=[]
    for line in arquivo.read_text(encoding="utf-8").splitlines()[-100:]:
        try: posts.append(json.loads(line))
        except json.JSONDecodeError: continue
    return {"publicacoes": list(reversed(posts))}

@app.post("/api/comunidade")
async def publicar_comunidade(autor: str = Form(default="Agricultor(a)"),
                              texto: str = Form(default=""),
                              arquivo: UploadFile | None = File(default=None)):
    texto=texto.strip()
    if len(texto)>700: raise HTTPException(413,"A publicação deve ter no máximo 700 caracteres.")
    if not texto and not arquivo: raise HTTPException(400,"Escreva uma dica ou anexe uma mídia.")
    saved=None
    if arquivo:
        saved=await store_upload(arquivo, ("image/","video/mp4","video/webm"), 25*1024*1024)
    post={"autor":(autor.strip() or "Agricultor(a)")[:30],"texto":texto,
          "arquivo":saved,"data":__import__("datetime").datetime.now().astimezone().isoformat(timespec="minutes")}
    with (UPLOADS/"comunidade.jsonl").open("a",encoding="utf-8") as f:
        f.write(json.dumps(post,ensure_ascii=False)+"\n")
    return {"publicado":True,"publicacao":post}

@lru_cache(maxsize=1)
def carregar_cnn():
    keras=MODELS/"cnn_folhas.keras"
    classes_file=MODELS/"cnn_folhas_classes.json"
    if keras.exists():
        if not classes_file.exists(): raise HTTPException(503,"Falta o arquivo cnn_folhas_classes.json.")
        try:
            import tensorflow as tf
            return {"tipo":"keras","modelo":tf.keras.models.load_model(keras),
                    "classes":json.loads(classes_file.read_text(encoding="utf-8"))}
        except Exception as e: raise HTTPException(503,f"Falha ao carregar CNN TensorFlow: {e}")
    torchfile=MODELS/"cnn_folhas.pt"
    if torchfile.exists():
        try:
            import torch
            from agroia_project.modelos.cnn_torch import construir_cnn_torch
            pack=torch.load(torchfile,map_location="cpu")
            model=construir_cnn_torch(len(pack["classes"]))
            model.load_state_dict(pack["state_dict"]); model.eval()
            return {"tipo":"torch","modelo":model,"classes":pack["classes"]}
        except Exception as e: raise HTTPException(503,f"Falha ao carregar CNN PyTorch: {e}")
    raise HTTPException(503,"A CNN ainda não foi treinada. Prepare os dados e execute o treinamento.")

@app.post("/api/diagnostico")
async def diagnostico(imagem: UploadFile=File(...), cultivo: str=Form(default="não informado"),
                      limiar_confianca: float=Form(default=.70)):
    if not 0<=limiar_confianca<=1: raise HTTPException(400,"Limite de confiança inválido.")
    data=await imagem.read()
    if not data or len(data)>8*1024*1024: raise HTTPException(413,"Envie uma imagem válida de até 8 MB.")
    try:
        with Image.open(BytesIO(data)) as im:
            arr=np.asarray(ImageOps.exif_transpose(im).convert("RGB").resize((128,128)),dtype=np.float32)
    except (UnidentifiedImageError,OSError,ValueError): raise HTTPException(400,"Imagem inválida.")
    pack=carregar_cnn()
    if pack["tipo"]=="keras":
        probs=np.asarray(pack["modelo"].predict(arr[None,...],verbose=0)).reshape(-1)
    else:
        import torch
        tensor=torch.from_numpy(arr/255.).permute(2,0,1).unsqueeze(0)
        with torch.no_grad(): probs=torch.softmax(pack["modelo"](tensor),dim=1).cpu().numpy().reshape(-1)
    if not len(probs) or not np.all(np.isfinite(probs)): raise HTTPException(500,"Saída inválida da CNN.")
    i=int(np.argmax(probs)); conf=float(probs[i]); cls=pack["classes"][i]
    return {"status":"classificado" if conf>=limiar_confianca else "revisao_humana",
            "folha_desconhecida":conf<limiar_confianca,"classe":str(cls),"confianca":conf,
            "cultivo_informado":cultivo,
            "mensagem":"Resultado experimental; confirme com assistência técnica."}

if __name__=="__main__":
    import uvicorn
    uvicorn.run("web_app:app",host="127.0.0.1",port=8000,reload=True)
