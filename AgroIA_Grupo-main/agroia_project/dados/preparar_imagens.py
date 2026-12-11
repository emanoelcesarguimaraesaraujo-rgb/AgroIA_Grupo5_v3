import argparse,random,shutil
from pathlib import Path

def preparar(origem,saida,seed=42):
    random.seed(seed); origem=Path(origem); saida=Path(saida)
    classes=[p for p in origem.iterdir() if p.is_dir()]
    if not classes: raise ValueError("Nenhuma pasta de classe encontrada")
    for classe in classes:
        imgs=[p for p in classe.iterdir() if p.suffix.lower() in {".jpg",".jpeg",".png"}]; random.shuffle(imgs)
        if len(imgs)<3: print(f"Aviso: {classe.name} tem menos de 3 imagens")
        n=len(imgs); a=int(.70*n); b=int(.85*n)
        for split,lista in [("train",imgs[:a]),("val",imgs[a:b]),("test",imgs[b:])]:
            dest=saida/split/classe.name; dest.mkdir(parents=True,exist_ok=True)
            for img in lista: shutil.copy2(img,dest/img.name)
    print(f"Divisão criada em {saida}. Confira duplicatas/origem antes de usar.")
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--origem",required=True); p.add_argument("--saida",required=True); a=p.parse_args(); preparar(a.origem,a.saida)
