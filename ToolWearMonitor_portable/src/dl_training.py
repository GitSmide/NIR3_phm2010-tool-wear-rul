"""Fold-local fitting, early stopping and refit without outer test feedback."""
import copy
import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from src.dl_dataset import fit_preprocessor, transform
from src.dl_models import CNNRegressor


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True


def fit_predict(data, train, predict, cfg, device, seed=1703, validation=False, epochs=None, factory=CNNRegressor):
    seed_all(seed)
    p=fit_preprocessor(data,train)
    def loader(idx, shuffle):
        x,a=transform(data,idx,p)
        y=(data['y'][idx]-p['y_mean'])/p['y_scale'] if shuffle or validation else np.zeros(len(idx),np.float32)
        ds=TensorDataset(torch.from_numpy(x),torch.from_numpy(a),torch.tensor(y,dtype=torch.float32))
        return DataLoader(ds,batch_size=cfg['batch'],shuffle=shuffle,num_workers=0,
                          pin_memory=device.type=='cuda',generator=torch.Generator().manual_seed(seed))
    tr=loader(train,True); ev=loader(predict,False)
    model=factory(**cfg['model']).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    loss=nn.SmoothL1Loss()
    best=float('inf'); best_epoch=0; best_state=None; history=[]
    def infer():
        model.eval(); preds=[]
        with torch.inference_mode():
            for x,a,_ in ev:
                preds.append(model(x.to(device,non_blocking=True),a.to(device,non_blocking=True)).cpu().numpy())
        return np.concatenate(preds)*p['y_scale']+p['y_mean']
    for epoch in range(1,(epochs or cfg['epochs'])+1):
        model.train(); total=0.; count=0
        for x,a,y in tr:
            x,a,y=(t.to(device,non_blocking=True) for t in (x,a,y))
            opt.zero_grad(set_to_none=True); l=loss(model(x,a),y)
            if not torch.isfinite(l): raise FloatingPointError('Nonfinite loss')
            l.backward(); nn.utils.clip_grad_norm_(model.parameters(),5.0); opt.step()
            total+=float(l.detach())*len(y); count+=len(y)
        row=dict(epoch=epoch,train_loss=total/count)
        if validation:
            score=float(np.abs(infer()-data['y'][predict]).mean()); row['val_MAE']=score
            if score < best-1e-6:
                best,best_epoch=score,epoch
                best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            history.append(row)
            if epoch-best_epoch>=cfg['patience']: break
        else: history.append(row)
    if validation:
        if best_state is None: raise RuntimeError('No valid validation epoch')
        model.load_state_dict(best_state)
    pred=infer()
    if not np.isfinite(pred).all(): raise FloatingPointError('Nonfinite predictions')
    return pred,(best_epoch if validation else epoch),history
