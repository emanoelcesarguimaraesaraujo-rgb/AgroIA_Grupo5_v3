import argparse
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets,transforms
from ..modelos.cnn_torch import construir_cnn_torch
from .sementes import fixar_semente

def main():
 p=argparse.ArgumentParser(); p.add_argument('--dados',required=True); p.add_argument('--epocas',type=int,default=10); a=p.parse_args(); fixar_semente()
 tfm=transforms.Compose([transforms.Resize((128,128)),transforms.RandomHorizontalFlip(),transforms.ToTensor()])
 tr=datasets.ImageFolder(Path(a.dados)/'train',transform=tfm); va=datasets.ImageFolder(Path(a.dados)/'val',transform=transforms.Compose([transforms.Resize((128,128)),transforms.ToTensor()]))
 dl=DataLoader(tr,batch_size=32,shuffle=True); dv=DataLoader(va,batch_size=32); dev='cuda' if torch.cuda.is_available() else 'cpu'
 model=construir_cnn_torch(len(tr.classes)).to(dev); opt=torch.optim.Adam(model.parameters(),lr=1e-3); loss_fn=nn.CrossEntropyLoss()
 for ep in range(a.epocas):
  model.train(); total=0
  for x,y in dl:
   x,y=x.to(dev),y.to(dev); opt.zero_grad(); loss=loss_fn(model(x),y); loss.backward(); opt.step(); total+=loss.item()
  model.eval(); correct=n=0
  with torch.no_grad():
   for x,y in dv:
    out=model(x.to(dev)); correct+=(out.argmax(1).cpu()==y).sum().item(); n+=len(y)
  print(f'Epoca {ep+1}: loss={total/len(dl):.4f} val_acc={correct/max(n,1):.4f}')
 saida = Path(__file__).resolve().parents[1] / "modelos_salvos"
 saida.mkdir(parents=True, exist_ok=True)
 torch.save({'state_dict': model.cpu().state_dict(), 'classes': tr.classes}, saida / "cnn_folhas.pt")
if __name__=='__main__': main()
