import numpy as np
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support,roc_auc_score

def avaliar(y_true,y_pred,y_prob=None,labels=None):
    y_true=np.asarray(y_true); y_pred=np.asarray(y_pred)
    classes=labels if labels is not None else sorted(set(y_true.tolist())|set(y_pred.tolist()))
    cm=confusion_matrix(y_true,y_pred,labels=classes)
    p,r,f,_=precision_recall_fscore_support(y_true,y_pred,labels=classes,average=None,zero_division=0)
    pm,rm,fm,_=precision_recall_fscore_support(y_true,y_pred,average="macro",zero_division=0)
    result={"matriz_confusao":cm.tolist(),"por_classe":{str(c):{"precision":float(p[i]),"recall":float(r[i]),"f1":float(f[i])} for i,c in enumerate(classes)},"precision_macro":float(pm),"recall_macro":float(rm),"f1_macro":float(fm)}
    if y_prob is not None and len(classes)==2:
        try: result["roc_auc"]=float(roc_auc_score(y_true,y_prob))
        except ValueError: result["roc_auc"]=None
    return result
