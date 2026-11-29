"""Training utilities for the fixed-point SCaSE-Net experiments."""

import inspect
import json
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .native_context_cnf import NativeContextCNF

SEED = 42
CONFIG = dict(use_structure_branch=True, use_spectral=True, use_cnf=True, use_tbp=False,
              structure_k=8, spectral_channels=8, spectral_hidden=32, spectral_init=0.)
ARMS = {
    "B": (False, False, False),
    "B_R": (True, False, False),
    "B_S": (False, False, True),
    "B_RS": (True, False, True),
    "B_RP": (True, False, True),
    "RS_center": (True, False, True),
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def set_deterministic() -> None:
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_dataloader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    drop_last: bool,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=True,
    )


def translate_pointcloud(xyz: np.ndarray) -> np.ndarray:
    xyz1 = np.random.uniform(low=2.0 / 3.0, high=3.0 / 2.0, size=[3])
    xyz2 = np.random.uniform(low=-0.2, high=0.2, size=[3])
    return (xyz * xyz1 + xyz2).astype(np.float32)


def jitter_pointcloud(xyz: np.ndarray, sigma: float = 0.01, clip: float = 0.02) -> np.ndarray:
    noise = np.clip(sigma * np.random.randn(*xyz.shape), -clip, clip)
    return (xyz + noise).astype(np.float32)


def rotate_pointcloud_z(xyz: np.ndarray) -> np.ndarray:
    theta = np.random.uniform(0, 2 * np.pi)
    rotation_matrix = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0],
            [np.sin(theta), np.cos(theta), 0],
            [0, 0, 1],
        ],
        dtype=np.float32,
    )
    return (xyz @ rotation_matrix.T).astype(np.float32)


def scale_pointcloud(xyz: np.ndarray, scale_low: float = 0.8, scale_high: float = 1.2) -> np.ndarray:
    scale = np.random.uniform(scale_low, scale_high)
    return (xyz * scale).astype(np.float32)


def augment_pointcloud(pointcloud: np.ndarray) -> np.ndarray:
    xyz = pointcloud[:, :3]
    extra = pointcloud[:, 3:] if pointcloud.shape[1] > 3 else None
    xyz = translate_pointcloud(xyz)
    xyz = jitter_pointcloud(xyz)
    xyz = rotate_pointcloud_z(xyz)
    xyz = scale_pointcloud(xyz)
    if extra is None:
        return xyz.astype(np.float32)
    return np.concatenate([xyz, extra.astype(np.float32)], axis=1)


def make_model(cls, checkpoint, add_context, supervise=False):
    allowed=inspect.signature(cls).parameters
    arguments={k:v for k,v in checkpoint['model_kwargs'].items() if k in allowed}
    model=cls(**arguments)
    model.load_state_dict(checkpoint['state_dict'],strict=True)
    if add_context:
        model.native_encoder=nn.Sequential(nn.Conv1d(19,32,1),nn.SiLU(),nn.Conv1d(32,32,1),nn.SiLU())
        model.native_s0=nn.Conv1d(32,64,1)
        nn.init.zeros_(model.native_s0.weight)
        nn.init.zeros_(model.native_s0.bias)
        model.intensity_cnf=NativeContextCNF(model.intensity_cnf,context_channels=32)
        if supervise:
            model.local_evidence_head=nn.Conv1d(32,1,1)
    return model.cuda()


def move(batch,arm):
    p,h,c=(batch[k].cuda(non_blocking=True).transpose(1,2).contiguous() for k in ('points','spectral','context'))
    if arm=='center':c[:,1:]=0
    return p,h,c,batch['labels'].cuda(non_blocking=True)


@torch.inference_mode()
def validate(model,loader,arm):
    model.eval()
    all_p,all_y=[],[]
    for rec in loader:
        p,h,c,y=move(rec,arm)
        q,_=model(p,h,native_context=c if arm!='frozen' else None)
        all_p.append(q.softmax(1)[:,1].cpu().numpy());all_y.append(y.cpu().numpy().astype(bool))
    return np.concatenate(all_p),np.concatenate(all_y)


def local_evidence_loss(aux, logits, y, thin):
    evidence=aux['native_local_logits']
    candidates=(logits[:,1]-logits[:,0]).detach().masked_fill(y.bool(),float('-inf'))
    difficult=candidates.topk(128,dim=1).indices
    negative=evidence.gather(1,difficult)
    valid=thin.any(1)
    if not valid.any():
        return evidence.sum()*0
    positive=(torch.nn.functional.softplus(-evidence)*thin).sum(1)/thin.sum(1).clamp_min(1)
    return (positive[valid]+torch.nn.functional.softplus(negative[valid]).mean(1)).mean()/2


def write_json(path, payload):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def make_arm(cls, initial, arm):
    set_seed(SEED)
    model = make_model(cls, initial, True, supervise=True)
    structure, calibration, spectral = ARMS[arm]
    model.use_structure_branch = structure
    model.use_spectral = spectral
    if not structure:
        model.structure_branch = None
    if not spectral:
        model.spectral_branch = None
    if not calibration:
        model.structure_calibration = nn.Identity()
    return model


def metrics(prob, truth, threshold):
    pred = prob >= threshold
    tp = (pred & truth).sum(1)
    denomin = pred.sum(1) + truth.sum(1)
    dice = np.divide(2 * tp, denomin, out=np.ones(len(tp)), where=denomin > 0)
    return dice


def validate_score(prob, truth):
    pred = prob >= .30
    tp = (pred & truth).sum(1)
    union = (pred | truth).sum(1)
    iou = np.divide(tp, union, out=np.ones(len(tp)), where=union > 0)
    return float(.7 * metrics(prob, truth, .30).mean() + .3 * iou.mean())


def fit(model, train_loader, val_loader, folder, epochs):
    folder.mkdir(exist_ok=True)
    target = folder / 'best.pth'
    completion = folder / 'train.json'
    if completion.exists():
        data = json.loads(completion.read_text())
        assert data['epochs'] == epochs and target.is_file()
        return
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=.05)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    best = -1.0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        for rec in train_loader:
            p, h, c, y = move(rec, 'native')
            optimizer.zero_grad(set_to_none=True)
            logits, aux = model(p, h, native_context=c)
            prob = logits.softmax(1)[:, 1]
            loss = F.cross_entropy(logits, y.long()) + 1 - (2*(prob*y).sum()+1e-7)/(prob.sum()+y.sum()+1e-7)
            loss = loss + .15*local_evidence_loss(aux, logits, y, rec['thin'].cuda(non_blocking=True))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
        schedule.step()
        p_val, y_val = validate(model, val_loader, 'native')
        score = validate_score(p_val, y_val)
        if not np.isfinite(score) or not np.isfinite(p_val).all():
            raise RuntimeError(f"Non-finite validation data for {folder.name}")
        if score > best:
            best = score
            torch.save(model.state_dict(), folder / 'best.tmp')
            (folder / 'best.tmp').replace(target)
        history.append(score)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print('RQ3_EPOCH', folder.name, epoch, epochs, f'{score:.6f}', flush=True)
    write_json(completion, dict(epochs=epochs, best_epoch=int(np.argmax(history))+1, val_hybrid=history))
    print('RQ3_FIT', folder.name, f'{best:.6f}', flush=True)
