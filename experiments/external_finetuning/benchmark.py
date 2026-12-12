import random, json, csv, importlib, sys
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
from evaluation.metrics.lesion_metrics import _component_data, _maximum_matches


def input_image(r):
    if r['dataset'] in ['Howell', 'POCUS']:
        return cv2.resize(cv2.imread(r['image'], 0), (512, 512), interpolation=cv2.INTER_LINEAR)
    a = np.array(Image.open(r['image']).convert('L'))
    assert a.shape == (512, 512)
    return a

def target(r):
    a = np.array(Image.open(r['mask']))
    a = a[..., 0] if a.ndim == 3 else a
    return (a == 4) | (a == 5) if r['dataset'] == 'Howell' else a > 0

def tensor_leaves(x):
    if torch.is_tensor(x):
        return [x]
    if isinstance(x, dict):
        return sum([tensor_leaves(v) for v in x.values()], [])
    if isinstance(x, (list, tuple)):
        return sum([tensor_leaves(v) for v in x], [])
    return []

class Engine:

    def __init__(self, name, job):
        self.name = name
        self.job = job
        self.geometry = job['kind'] == 'geometry'
        self.yolo = name.startswith('yolo')
        self.instance = name.startswith('yolo11')
        self.size = 512
        self.channels = 1
        self.kind = 'sigmoid'
        self.norm = None
        self.amp = job['precision'] == 'bf16' and name != 'nnmamba_2d'
        self.dtype = torch.float32
        if name == 'b_geonet':
            from bgeonet.model import BGeoNet
            self.m = BGeoNet()
            state = torch.load(job['checkpoint'], map_location='cpu', weights_only=True)
            self.m.load_state_dict(state.get('model', state))
        elif name == 'usfm':
            from experiments.usfm.train import MEAN, STD, USFMModel
            self.mean, self.std = MEAN, STD
            self.amp = True
            self.m = USFMModel(num_classes=2)
            state = torch.load(job['checkpoint'], map_location='cpu', weights_only=True)
            self.m.load_state_dict(state['model_state_dict'])
        elif self.geometry:
            sys.path.insert(0, job['source'])
            if name == 'fpn_geometry':
                import segmentation_models_pytorch as smp
                if not hasattr(smp, 'FPN'):
                    from segmentation_models_pytorch.decoders.fpn.model import FPN
                    smp.FPN = FPN
            from models import build_model
            c = torch.load(job['checkpoint'], map_location='cpu', weights_only=True)
            self.m = build_model(job['model'])
            self.m.load_state_dict(c['model'])
            if hasattr(self.m, 'alpha') and 'C' in c.get('config', {}):
                self.m.alpha = float(c['config']['C'])
        else:
            from evaluation.adapters import Adapter
            if name == 'yolo11l-seg':
                from .yolo_checkpoint_types import enable, NAMES
                enable()
                job['safe_globals'] = [n for n in job['safe_globals'] if n not in NAMES]
            self.a = Adapter(job)
            self.m = self.a.model
            self.size = self.a.size
            self.channels = self.a.channels
            self.kind = self.a.kind
            self.norm = self.a.norm
            if name in ['samus', 'medsam', 'sam2', 'sam3']:
                c = torch.load(job['checkpoint'], map_location='cpu', weights_only=True)
                args = c.get('args', {})
                default = 'native' if name == 'samus' else 'decoder'
                scope = c.get('train_scope', args.get('train_scope', default))
                importlib.import_module('evaluation.' + name + '_native').configure_trainable_parameters(self.m, scope)
                self.scope = scope
            if self.yolo:
                self.m.float()
                for p in self.m.parameters():
                    p.requires_grad_(True)
            if self.instance:
                from ultralytics.cfg import get_cfg
                self.m.args = get_cfg(overrides={k: v for (k, v) in dict(self.m.args).items() if k in vars(get_cfg())})
                self.m.args.overlap_mask = False
        if self.dtype == torch.float64:
            self.amp = False
        self.m.to(device='cuda', dtype=self.dtype)
        if self.instance:
            self.m.criterion = None
        self.bn = {n + '.' + k: v.detach().cpu().clone() for (n, mod) in self.m.named_modules() if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm) for (k, v) in mod.named_buffers(recurse=False)}

    def mode(self, train):
        self.m.train(train)
        for v in self.m.modules():
            if isinstance(v, torch.nn.modules.batchnorm._BatchNorm):
                v.eval()

    def checkbn(self):
        state = self.m.state_dict()
        assert all((torch.equal(state[k].detach().cpu(), v) for (k, v) in self.bn.items()))

    def prepare(self, r):
        from torchvision.transforms import functional as TF, InterpolationMode
        if self.name == 'usfm':
            gray = cv2.imread(r['image'], cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise FileNotFoundError(r['image'])
            gray = cv2.resize(gray, (512, 512)).astype(np.float32) / 255
            resized = cv2.resize(gray, (224, 224))[None]
            return torch.from_numpy((resized - self.mean) / self.std)
        if self.yolo:
            a = np.array(Image.open(r['image']).convert('RGB'))
            a = cv2.resize(a, (512, 512), interpolation=cv2.INTER_LINEAR)
            return torch.from_numpy(a.copy()).permute(2, 0, 1).float() / 255
        x = torch.from_numpy(input_image(r).copy())[None].float() / 255
        if self.size != 512:
            x = TF.resize(x, [self.size, self.size], interpolation=InterpolationMode.BICUBIC if self.name == 'medsam' else InterpolationMode.BILINEAR, antialias=True)
        if self.name == 'medsam':
            x = (x - x.min()) / (x.max() - x.min()).clamp_min(1e-08)
        x = x.repeat(self.channels, 1, 1)
        if self.norm and self.norm['normalization_enabled']:
            x = TF.normalize(x, self.norm['mean'], self.norm['std'])
        return x

    def raw(self, x):
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.amp):
            return self.m(x.to(device='cuda', dtype=self.dtype))

    def logits(self, x):
        y = self.raw(x)
        while isinstance(y, (list, tuple)):
            y = y[0]
        if isinstance(y, dict):
            y = y['logits'] if 'logits' in y else y['out']
        y = F.interpolate(y.float(), (512, 512), mode='bilinear', align_corners=False)
        if self.name == 'usfm':
            return y[:, 1:2] - y[:, :1]
        if self.kind == 'probability':
            return torch.logit(y[:, :1].clamp(1e-07, 1 - 1e-07))
        if y.shape[1] == 1:
            return y
        return y[:, 1:2] - torch.logsumexp(torch.cat([y[:, :1], y[:, 2:]], 1), dim=1, keepdim=True)

    def instance_batch(self, x, y):
        from scipy.ndimage import label
        (labs, n) = label(y[0, 0].cpu().numpy() > 0, np.ones((3, 3)))
        masks = []
        boxes = []
        for k in range(1, n + 1):
            mask = labs == k
            (ys, xs) = np.nonzero(mask)
            (x0, x1) = (xs.min(), xs.max() + 1)
            (y0, y1) = (ys.min(), ys.max() + 1)
            boxes.append([(x0 + x1) / 1024, (y0 + y1) / 1024, (x1 - x0) / 512, (y1 - y0) / 512])
            masks.append(torch.from_numpy(mask.astype('float32')))
        return dict(img=x.cuda(), batch_idx=torch.zeros(n, device='cuda'), cls=torch.zeros((n, 1), device='cuda'), bboxes=torch.tensor(boxes, device='cuda', dtype=torch.float32).reshape(-1, 4), masks=F.interpolate(torch.stack(masks)[:, None].cuda(), (128, 128), mode='nearest')[:, 0] if masks else torch.empty((0, 128, 128), device='cuda'))

    def predict(self, r):
        x = self.prepare(r)[None]
        if self.instance:
            from ultralytics.utils import ops
            from ultralytics.utils.nms import non_max_suppression
            raw = self.raw(x)
            decoded = raw[0][0] if isinstance(raw[0], tuple) else raw[0]
            proto = raw[0][1] if isinstance(raw[0], tuple) else raw[1][-1] if isinstance(raw[1], (list, tuple)) else raw[1]
            det = non_max_suppression(decoded, self.job['instance_conf'], self.job['instance_iou'], nc=len(self.m.names), max_det=300)[0]
            pred = np.zeros((512, 512), bool)
            prob = np.zeros((512, 512), np.float32)
            if len(det):
                masks = ops.process_mask_native(proto[0], det[:, 6:], det[:, :4], (512, 512)).cpu().numpy() > 0
                for (mask, row) in zip(masks, det.detach().cpu().numpy()):
                    if int(row[5]) == 0 and row[4] >= self.job['instance_conf']:
                        pred |= mask
                        prob[mask] = np.maximum(prob[mask], row[4])
            return (pred, prob)
        p = self.logits(x).sigmoid()[0, 0].cpu().numpy()
        if self.name == 'nnmamba_2d' and (not np.isfinite(p).all()):
            import types
            from .mamba_scan import stable
            originals = []
            self.m.double()
            try:
                for mod in self.m.modules():
                    if mod.__class__.__name__ == 'Mamba':
                        originals.append((mod, mod.forward))
                        mod.forward = types.MethodType(stable, mod)
                    elif mod.__class__.__name__ == '_MambaSSM':
                        originals.append((mod, mod.forward))
                        mod.forward = types.MethodType(lambda mod, x: mod.mamba(x), mod)
                z = self.m(x.cuda().double())
                while isinstance(z, (tuple, list)):
                    z = z[0]
                z = F.interpolate(z, (512, 512), mode='bilinear', align_corners=False)
                p = z.softmax(1)[0, 1].float().cpu().numpy()
            finally:
                for (mod, fn) in originals:
                    mod.forward = fn
                self.m.float()
        return (p > 0.5, p)

def batch_geometry_update(engine, indices, samples, teacher, optimizer):
    x = torch.stack([samples[i][0] for i in indices])
    y = torch.stack([samples[i][1] for i in indices]).cuda()
    z = engine.logits(x)
    p = z.sigmoid()
    axes = (1, 2, 3)
    per_image = F.binary_cross_entropy_with_logits(z, y, reduction='none').mean(axes) + 1 - (2 * (p * y).sum(axes) + 1) / (p.sum(axes) + y.sum(axes) + 1)
    weights = z.new_tensor([2 if i in teacher else 1 for i in indices])
    loss = (per_image * weights).sum() / weights.sum()
    terms = []
    for (j, i) in enumerate(indices):
        if i in teacher:
            t = teacher[i][0].cuda()
            kl = F.binary_cross_entropy_with_logits(z[j], t, reduction='none') + torch.special.xlogy(t, t) + torch.special.xlogy(1 - t, 1 - t)
            terms.append(torch.stack([kl[r].mean() for r in (y[j] > 0.5, y[j] <= 0.5) if r.any()]).mean())
    if terms:
        loss += 5 * torch.stack(terms).mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(engine.m.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def adapt(e, selected, seed):
    m = e.m
    initial = {k: v.detach().cpu().clone() for (k, v) in m.state_dict().items()}
    train = [(e.prepare(r), torch.from_numpy(cv2.resize(target(r).astype('float32'), (512, 512), interpolation=cv2.INTER_NEAREST))[None]) for r in selected]
    teacher = {}
    e.mode(False)
    with torch.no_grad():
        for (i, r) in enumerate(selected):
            if r['dataset'] != 'own_train':
                continue
            if e.instance:
                e.mode(True)
                teacher[i] = [v.detach().float().cpu() for v in tensor_leaves(e.raw(train[i][0][None]))]
            else:
                teacher[i] = e.logits(train[i][0][None]).sigmoid().cpu()
    m.load_state_dict(initial)
    del initial
    if e.name != "usfm":
        seed_all(seed)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=3e-06, weight_decay=0.0001)

    def update(ix):
        e.mode(True)
        opt.zero_grad(set_to_none=True)
        if e.name == 'b_geonet':
            batch_geometry_update(e, ix, train, teacher, opt)
            return
        weights = [2.0 if selected[i]['dataset'] == 'own_train' else 1.0 for i in ix]
        npos = sum((i in teacher for i in ix))
        for (i, w) in zip(ix, weights):
            (x, y) = train[i]
            x = x[None]
            y = y[None].cuda()
            kd = torch.zeros((), device='cuda')
            if e.instance:
                raw = e.raw(x)
                native = e.m.loss(e.instance_batch(x, y), preds=raw)[0]
                sl = native.sum()
                if i in teacher:
                    terms = []
                    for (z, t) in zip(tensor_leaves(raw), teacher[i]):
                        z = z.float()
                        t = t.cuda().sigmoid()
                        entropy = -(torch.special.xlogy(t, t) + torch.special.xlogy(1 - t, 1 - t))
                        terms.append((F.binary_cross_entropy_with_logits(z, t, reduction='none') - entropy).mean())
                    kd = torch.stack(terms).mean()
            else:
                z = e.logits(x)
                p = z.sigmoid()
                total = p.sum() + y.sum() if e.name == 'usfm' else (p + y).sum()
                sl = F.binary_cross_entropy_with_logits(z, y) + (1 - (2 * (p * y).sum() + 1) / (total + 1))
                if i in teacher:
                    t = teacher[i].cuda()
                    cross_entropy = F.binary_cross_entropy_with_logits(z, t, reduction='none')
                    positive = torch.special.xlogy(t, t)
                    negative = torch.special.xlogy(1 - t, 1 - t)
                    v = cross_entropy + positive + negative if e.name == 'usfm' else cross_entropy + (positive + negative)
                    regions = [y > 0.5, y <= 0.5]
                    kd = torch.stack([v[a].mean() for a in regions if a.any()]).mean()
            loss = sl * w / sum(weights) + (5 * kd / npos if npos else kd)
            assert torch.isfinite(loss)
            loss.backward()
        grads = [p.grad for p in m.parameters() if p.grad is not None]
        assert grads and all((torch.isfinite(g).all() for g in grads))
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        e.checkbn()
        return
    for epoch in range(1, 4):
        order = list(range(len(train)))
        random.Random(seed + epoch).shuffle(order)
        for part in np.array_split(order, 4):
            for offset in range(0, len(part), 2):
                update(part[offset:offset + 2])
        print(f'Finished epoch {epoch}/3', flush=True)

@torch.no_grad()
def evaluate(engine, rows, output):
    engine.mode(False)
    groups = defaultdict(list)
    for row in rows:
        gt = target(row)
        (binary, p) = engine.predict(row)
        if not np.isfinite(p).all():
            raise FloatingPointError(row['image'])
        size = (gt.shape[1], gt.shape[0])
        if not engine.instance and row['dataset'] in ('Howell', 'POCUS'):
            mask = cv2.resize(p, size) > 0.5
        else:
            mask = np.asarray(Image.fromarray(binary).resize(size, Image.Resampling.NEAREST))
        intersection = int((gt & mask).sum())
        union = int((gt | mask).sum())
        (_, _, ng, npred, _, _, edges, _) = _component_data(gt, mask)
        tp = len(_maximum_matches(edges, ng, 0.2))
        groups[row['dataset']].append(dict(image=row['name'], dice=2 * intersection / (union + intersection) if union else 1.0, iou=intersection / union if union else 1.0, tp=tp, fp=npred - tp, fn=ng - tp))
    summary = {}
    for (name, cases) in groups.items():
        with (output / f'{name}.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(cases[0]))
            writer.writeheader()
            writer.writerows(cases)
        stats = {'images': len(cases)}
        for key in ('dice', 'iou'):
            values = [case[key] for case in cases]
            (stats[key], stats[key + '_sd']) = (float(np.mean(values)), float(np.std(values)))
        (tp, fp, fn) = (sum((c[k] for c in cases)) for k in ('tp', 'fp', 'fn'))
        stats.update(f1=2 * tp / max(1, 2 * tp + fp + fn), precision=tp / max(1, tp + fp), recall=tp / max(1, tp + fn))
        summary[name] = stats
    (output / 'metrics.json').write_text(json.dumps(summary, indent=2))
