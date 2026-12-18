#!/usr/bin/env python3
"""
Neural cryptanalysis of round-reduced ZIP-AES:  NDGohr (ResNet)  vs  DBitNet (dilated CNN).

  ZIP-AES_{r1,r2}(x) = AES_{r1}(x) XOR AES^{-1}_{-r2}(x)      (MixColumns kept in every round)

Usage (single GPU):
  python zipaes_nd.py selftest
  python zipaes_nd.py run   --arch dbitnet --r1 2 --r2 2 --inp full --n 10000000
  python zipaes_nd.py run   --arch ndgohr  --r1 2 --r2 2 --inp two  --wkrp
  python zipaes_nd.py sweep --n 10000000                 # all rows of Table 1 -> results.json + markdown
Multi-GPU (H100 NVL x N):
  torchrun --nproc_per_node=2 zipaes_nd.py sweep --n 10000000 --batch 16384

ASSUMPTIONS are listed in the final-response notes; search "ASSUMPTION" in this file.
"""
import argparse, json, math, os, time
import torch, torch.nn as nn, torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader

# ----------------------------------------------------------------------------------------
# 1. AES primitives (batched, uint8 tensors, state = 16 bytes, byte index = row + 4*col)
# ----------------------------------------------------------------------------------------
def _make_sbox():
    sbox = [0] * 256
    p = q = 1
    rotl = lambda v, s: ((v << s) | (v >> (8 - s))) & 0xFF
    while True:
        p = (p ^ (p << 1) ^ (0x11B if p & 0x80 else 0)) & 0xFF          # p *= 3
        q ^= q << 1; q ^= q << 2; q ^= q << 4; q &= 0xFF                # q /= 3
        if q & 0x80: q ^= 0x09
        sbox[p] = (q ^ rotl(q, 1) ^ rotl(q, 2) ^ rotl(q, 3) ^ rotl(q, 4) ^ 0x63) & 0xFF
        if p == 1: break
    sbox[0] = 0x63
    return sbox

SBOX = _make_sbox()
INV_SBOX = [0] * 256
for _i, _v in enumerate(SBOX): INV_SBOX[_v] = _i
RCON = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36]
SR_PERM = [r + 4 * ((c + r) % 4) for c in range(4) for r in range(4)]    # SR(x)[p]  = x[SR_PERM[p]]
ISR_PERM = [r + 4 * ((c - r) % 4) for c in range(4) for r in range(4)]   # ISR(x)[p] = x[ISR_PERM[p]]

def gmul(a, b):
    r = 0
    while b:
        if b & 1: r ^= a
        a = ((a << 1) ^ (0x11B if a & 0x80 else 0)) & 0xFF
        b >>= 1
    return r

class AESOps:
    def __init__(self, dev):
        t = lambda l: torch.tensor(l, dtype=torch.uint8, device=dev)
        self.sb, self.isb = t(SBOX), t(INV_SBOX)
        self.m = {k: t([gmul(i, k) for i in range(256)]) for k in (2, 3, 9, 11, 13, 14)}
        self.sr = torch.tensor(SR_PERM, device=dev)
        self.isr = torch.tensor(ISR_PERM, device=dev)

    def _T(self, tab, a): return tab[a.long()]
    def sub(self, x): return self.sb[x.long()]
    def isub(self, x): return self.isb[x.long()]

    def mc(self, x):
        v = x.reshape(-1, 4, 4); a0, a1, a2, a3 = (v[:, :, i] for i in range(4)); m2, m3 = self.m[2], self.m[3]
        T = self._T
        o = [T(m2, a0) ^ T(m3, a1) ^ a2 ^ a3, a0 ^ T(m2, a1) ^ T(m3, a2) ^ a3,
             a0 ^ a1 ^ T(m2, a2) ^ T(m3, a3), T(m3, a0) ^ a1 ^ a2 ^ T(m2, a3)]
        return torch.stack(o, 2).reshape(-1, 16)

    def imc(self, x):
        v = x.reshape(-1, 4, 4); a0, a1, a2, a3 = (v[:, :, i] for i in range(4)); m = self.m
        T = self._T
        o = [T(m[14], a0) ^ T(m[11], a1) ^ T(m[13], a2) ^ T(m[9], a3),
             T(m[9], a0) ^ T(m[14], a1) ^ T(m[11], a2) ^ T(m[13], a3),
             T(m[13], a0) ^ T(m[9], a1) ^ T(m[14], a2) ^ T(m[11], a3),
             T(m[11], a0) ^ T(m[13], a1) ^ T(m[9], a2) ^ T(m[14], a3)]
        return torch.stack(o, 2).reshape(-1, 16)

    def key_schedule(self, mk, nr):
        """AES-128 key expansion, batched: mk [B,16] -> round keys [B, nr+1, 16]."""
        rks = [mk]
        for i in range(nr):
            p = rks[-1]
            t = self.sub(torch.roll(p[:, 12:16], -1, dims=1)).clone()
            t[:, 0] ^= RCON[i]
            w0 = p[:, 0:4] ^ t; w1 = p[:, 4:8] ^ w0; w2 = p[:, 8:12] ^ w1; w3 = p[:, 12:16] ^ w2
            rks.append(torch.cat([w0, w1, w2, w3], 1))
        return torch.stack(rks, 1)

    def fwd(self, x, rk, r, last_mc=True):
        """AES_r: S0 = x^K0 ; Round_i = ARK(MC(SR(SB(S))),K_i). MixColumns kept in the last round by default."""
        s = x ^ rk[:, 0]
        for i in range(1, r + 1):
            s = self.sub(s)[:, self.sr]
            if last_mc or i < r: s = self.mc(s)
            s = s ^ rk[:, i]
        return s

    def bwd(self, x, rk, r):
        """AES^-1_{-r}: S'0 = x^Kd0 ; InvRound_j = InvMC(ARK(ISB(ISR(S')),K'_j))   (literal spec formula)."""
        s = x ^ rk[:, 0]
        for j in range(1, r + 1):
            s = self.isub(s[:, self.isr]) ^ rk[:, j]
            s = self.imc(s)
        return s

    def zip(self, x, rkf, rkb, r1, r2):
        return self.fwd(x, rkf, r1) ^ self.bwd(x, rkb, r2)

BYTES = {"full": list(range(16)), "col": [0, 1, 2, 3], "two": [0, 1]}     # ASSUMPTION: truncation = leading bytes

# ----------------------------------------------------------------------------------------
# 2. Dataset generation (on GPU, chunked) + batch dataset
# ----------------------------------------------------------------------------------------
@torch.no_grad()
def gen_dataset(n, r1, r2, inp, key_mode="per_sample", seed=0, dev="cuda", chunk=1 << 20, delta=0x80):
    """Returns bytes [n,2,nb] uint8 (pair (S0,S1) truncated) and labels [n] uint8."""
    ops = AESOps(dev); g = torch.Generator(device=dev); g.manual_seed(seed)
    rb = lambda *s: torch.randint(0, 256, s, device=dev, dtype=torch.uint8, generator=g)
    idx = torch.tensor(BYTES[inp], device=dev)
    X = torch.empty(n, 2, len(idx), dtype=torch.uint8); Y = torch.empty(n, dtype=torch.uint8)
    if key_mode == "fixed":
        rkf0, rkb0 = ops.key_schedule(rb(1, 16), r1), ops.key_schedule(rb(1, 16), r2)
    for s in range(0, n, chunk):
        b = min(chunk, n - s)
        y = torch.randint(0, 2, (b,), device=dev, dtype=torch.uint8, generator=g)
        p0, p2 = rb(b, 16), rb(b, 16)
        d = torch.zeros(b, 16, dtype=torch.uint8, device=dev); d[:, 0] = delta        # Delta = 0x80 on byte 0
        p1 = torch.where(y.bool()[:, None], p0 ^ d, p2)                                 # real: P0^D ; fake: independent
        if key_mode == "fixed": rkf, rkb = rkf0, rkb0
        else: rkf, rkb = ops.key_schedule(rb(b, 16), r1), ops.key_schedule(rb(b, 16), r2)
        s0, s1 = ops.zip(p0, rkf, rkb, r1, r2), ops.zip(p1, rkf, rkb, r1, r2)
        X[s:s + b] = torch.stack([s0[:, idx], s1[:, idx]], 1).cpu(); Y[s:s + b] = y.cpu()
    return X, Y

class BatchDS(Dataset):
    def __init__(self, X, Y, B): self.X, self.Y, self.B = X, Y, B
    def __len__(self): return math.ceil(len(self.X) / self.B)
    def __getitem__(self, i): s = i * self.B; return self.X[s:s + self.B], self.Y[s:s + self.B]

def make_loader(X, Y, B, rank, world, workers):
    ds = BatchDS(X, Y, B)
    return DataLoader(ds, batch_size=None, sampler=list(range(rank, len(ds), world)), num_workers=workers,
                      pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0)

def to_input(xb, arch, mode):
    """bytes [B,2,nb] -> float bits. NDGohr: [B,2,nbits] (or [B,1,nbits] diff). DBitNet: flat [B,1,2*nbits]."""
    B, _, nb = xb.shape
    if mode == "diff": xb = (xb[:, 0] ^ xb[:, 1]).unsqueeze(1)
    sh = torch.arange(7, -1, -1, device=xb.device, dtype=torch.uint8)
    bits = ((xb.unsqueeze(-1) >> sh) & 1).reshape(B, xb.shape[1], nb * 8).float()
    return bits.reshape(B, 1, -1) if arch == "dbitnet" else bits

def input_shape(arch, mode, nb):
    ch = 1 if mode == "diff" else 2
    return (1, ch * nb * 8) if arch == "dbitnet" else (ch, nb * 8)

# ----------------------------------------------------------------------------------------
# 3. Models  (logits out; sigmoid applied inside BCEWithLogits / at inference)
# ----------------------------------------------------------------------------------------
def _head(feat):
    return nn.Sequential(nn.Linear(feat, 128), nn.BatchNorm1d(128), nn.ReLU(),
                         nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Linear(64, 1))

class ResBlock(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.c1, s.b1 = nn.Conv1d(c, c, 3, padding=1), nn.BatchNorm1d(c)
        s.c2, s.b2 = nn.Conv1d(c, c, 3, padding=1), nn.BatchNorm1d(c)
    def forward(s, x):
        h = F.relu(s.b1(s.c1(x))); h = s.b2(s.c2(h)); return F.relu(x + h)

class NDGohr(nn.Module):
    def __init__(s, in_ch, L, blocks=5, ch=32, pool="gap"):
        super().__init__()
        s.backbone = nn.Sequential(nn.Conv1d(in_ch, ch, 1), nn.BatchNorm1d(ch), nn.ReLU(),
                                   *[ResBlock(ch) for _ in range(blocks)])
        s.pool = pool; s.head = _head(ch if pool == "gap" else ch * L)
    def forward(s, x):
        h = s.backbone(x); h = h.mean(-1) if s.pool == "gap" else h.flatten(1)
        return s.head(h).squeeze(1)

class DBitNet(nn.Module):
    def __init__(s, in_ch, L, ch=64, dil=(1, 2, 4, 8, 16)):
        super().__init__()
        layers, c = [], in_ch
        for d in dil: layers += [nn.Conv1d(c, ch, 3, padding=d, dilation=d), nn.BatchNorm1d(ch), nn.ReLU()]; c = ch
        s.backbone = nn.Sequential(*layers); s.head = _head(ch * L)
    def forward(s, x): return s.head(s.backbone(x).flatten(1)).squeeze(1)

def build_model(arch, mode, nb, blocks=5, pool="gap"):
    c, L = input_shape(arch, mode, nb)
    return NDGohr(c, L, blocks, pool=pool) if arch == "ndgohr" else DBitNet(c, L)

# ----------------------------------------------------------------------------------------
# 4. Training / evaluation
# ----------------------------------------------------------------------------------------
def is_dist(): return dist.is_available() and dist.is_initialized()

@torch.no_grad()
def evaluate(model, loader, arch, mode, dev):
    model.eval(); c = torch.zeros(5, device=dev, dtype=torch.float64)    # tp, tn, pos, neg, loss_sum
    for xb, yb in loader:
        xb, yb = xb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True).float()
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            lg = model(to_input(xb, arch, mode))
        lg = lg.float(); pred = (lg > 0).float()
        c += torch.stack([((pred == 1) & (yb == 1)).sum(), ((pred == 0) & (yb == 0)).sum(), (yb == 1).sum(),
                          (yb == 0).sum(), F.binary_cross_entropy_with_logits(lg, yb, reduction="sum")]).double()
    if is_dist(): dist.all_reduce(c)
    tp, tn, pos, neg, ls = c.tolist(); n = pos + neg
    acc = (tp + tn) / n
    return dict(acc=acc, tpr=tp / max(pos, 1), tnr=tn / max(neg, 1), loss=ls / n,
                z=(acc - 0.5) / math.sqrt(0.25 / n))        # z-score vs. random guessing (binomial)

def fit(raw, model, tr, va, epochs, opt, sched, freeze_epochs, arch, mode, dev, rank, tag):
    best, best_state, times = -1, None, []
    for ep in range(epochs):
        frozen = ep < freeze_epochs
        model.train()
        if frozen: raw.backbone.eval()                      # keep BN statistics of frozen layers fixed
        if dev.type == "cuda": torch.cuda.synchronize()
        t0 = time.time()
        for xb, yb in tr:
            xb, yb = xb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True).float()
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                lg = model(to_input(xb, arch, mode))
            loss = F.binary_cross_entropy_with_logits(lg.float(), yb)
            opt.zero_grad(set_to_none=True); loss.backward()
            if frozen:                                       # DDP-safe freezing: drop grads -> AdamW skips them
                for p in raw.backbone.parameters(): p.grad = None
            opt.step()
        if sched: sched.step()
        if dev.type == "cuda": torch.cuda.synchronize()
        times.append(time.time() - t0)
        m = evaluate(model, va, arch, mode, dev)
        if m["acc"] > best: best = m["acc"]; best_state = {k: v.detach().clone() for k, v in raw.state_dict().items()}
        if rank == 0:
            print(f"[{tag}] ep {ep + 1}/{epochs} {'(frozen)' if frozen else ''} val_acc={m['acc']:.5f} "
                  f"loss={m['loss']:.5f} time={times[-1]:.1f}s", flush=True)
    raw.load_state_dict(best_state)
    return sum(times) / len(times)

def split(X, Y):
    n = len(X); a, b = int(.8 * n), int(.9 * n)
    return (X[:a], Y[:a]), (X[a:b], Y[a:b]), (X[b:], Y[b:])

def run_experiment(a, arch, r1, r2, inp, dev, rank, world, ckpt_dir="ckpt"):
    nb = len(BYTES[inp]); os.makedirs(ckpt_dir, exist_ok=True)
    def loaders(rr1, rr2, seed):
        X, Y = gen_dataset(a.n, rr1, rr2, inp, a.key_mode, seed, dev)
        (xt, yt), (xv, yv), (xs, ys) = split(X, Y)
        return [make_loader(x, y, a.batch, rank, world, a.workers) for x, y in ((xt, yt), (xv, yv), (xs, ys))]
    def make():
        raw = build_model(arch, a.mode, nb, a.blocks, a.pool).to(dev)
        return raw, (DDP(raw, device_ids=[dev.index]) if world > 1 else raw)
    ck = f"{ckpt_dir}/{arch}_{inp}_{a.mode}_1+1.pt"

    # ---- Stage 1: pre-train on ZIP-AES 1+1 (AdamW 1e-3 / wd 1e-4, 20 epochs); cached per (arch, inp, mode)
    raw, model = make(); t = float("nan")
    if not os.path.exists(ck) or (r1, r2) == (1, 1):
        tr, va, te = loaders(1, 1, seed=1)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        t = fit(raw, model, tr, va, a.s1_epochs, opt, None, 0, arch, a.mode, dev, rank, f"{arch}-{inp}-1+1")
        if rank == 0: torch.save(raw.backbone.state_dict(), ck)
        if world > 1: dist.barrier()
        if (r1, r2) == (1, 1):
            m = evaluate(model, te, arch, a.mode, dev)
            return dict(cfg="1+1", inp=inp, arch=arch, params=sum(p.numel() for p in raw.parameters()),
                        sec_per_epoch=t, **m), raw
    # ---- Stage 2: fine-tune on target (cosine 1e-4 -> 1e-6, backbone frozen for first 5 epochs)
    tr, va, te = loaders(r1, r2, seed=2)
    raw2, model2 = make(); raw2.backbone.load_state_dict(torch.load(ck, map_location=dev))   # backbone only; head re-initialised
    opt = torch.optim.AdamW(model2.parameters(), lr=1e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.s2_epochs, eta_min=1e-6)
    t = fit(raw2, model2, tr, va, a.s2_epochs, opt, sched, 5, arch, a.mode, dev, rank, f"{arch}-{inp}-{r1}+{r2}")
    m = evaluate(model2, te, arch, a.mode, dev)
    return dict(cfg=f"{r1}+{r2}", inp=inp, arch=arch, params=sum(p.numel() for p in raw2.parameters()),
                sec_per_epoch=t, **m), raw2

# ----------------------------------------------------------------------------------------
# 5. Dual-branch key recovery / WKRP   (see ASSUMPTION W1 in the notes: needs per-branch outputs)
# ----------------------------------------------------------------------------------------
class WKRPOracle:
    """Target: ZIP-AES_{r1+1,r2+1}, fixed key. Distinguisher: r1+r2, 'two' bytes (bytes 0,1).
    Candidate (k_top,k_bot): 2 key bytes each.
      forward  : T_f = ISB(ISR( IMC(C_f) ^ IMC(K_{r1+1}) ))    -> guessed bytes = equivalent-key bytes at ISR[idx]
      backward : T_b = SR(SB( MC(C_b) ^ K'_{r2+1} ))           -> guessed bytes = key bytes at SR[idx]
    """
    def __init__(s, r1, r2, m, dev, seed=1234):
        s.ops = ops = AESOps(dev); s.dev = dev; s.m = m
        g = torch.Generator(device=dev); g.manual_seed(seed)
        rb = lambda *sh: torch.randint(0, 256, sh, device=dev, dtype=torch.uint8, generator=g)
        s.rkf, s.rkb = ops.key_schedule(rb(1, 16), r1 + 1), ops.key_schedule(rb(1, 16), r2 + 1)
        p0 = rb(m, 16); p1 = p0.clone(); p1[:, 0] ^= 0x80
        s.idx = torch.tensor(BYTES["two"], device=dev); Pf, Pb = ops.isr[s.idx], ops.sr[s.idx]
        cf = lambda p: ops.imc(ops.fwd(p, s.rkf, r1 + 1))[:, Pf]
        cb = lambda p: ops.mc(ops.bwd(p, s.rkb, r2 + 1))[:, Pb]
        s.f0, s.f1, s.b0, s.b1 = cf(p0), cf(p1), cb(p0), cb(p1)
        s.ek, s.kb = ops.imc(s.rkf[:, r1 + 1])[0, Pf], s.rkb[0, r2 + 1, Pb]          # true guessed bytes
        s.true0 = (ops.fwd(p0, s.rkf, r1) ^ ops.bwd(p0, s.rkb, r2))[:, s.idx]          # for self-test
    def states(s, dt, db):                                  # dt, db: [nc,2] uint8 deltas -> bytes [nc,m,2,2]
        kt, kb = s.ek[None] ^ dt, s.kb[None] ^ db
        S = lambda f, b: s.ops.isb[(f[None] ^ kt[:, None]).long()] ^ s.ops.sb[(b[None] ^ kb[:, None]).long()]
        return torch.stack([S(s.f0, s.b0), S(s.f1, s.b1)], 2)

@torch.no_grad()
def wkrp(model, arch, mode, r1, r2, m, ndelta, dev, sweep="random"):
    model.eval(); o = WKRPOracle(r1, r2, m, dev)
    if sweep == "top_sweep":                                # all 2^16 k_top deltas, k_bot delta = 0
        v = torch.arange(1 << 16, device=dev); dt = torch.stack([v >> 8, v & 255], 1).to(torch.uint8)
        db = torch.zeros_like(dt)
    else:
        dt = torch.randint(0, 256, (ndelta, 2), device=dev, dtype=torch.uint8); db = torch.randint(0, 256, (ndelta, 2), device=dev, dtype=torch.uint8)
        dt[0] = 0; db[0] = 0                                # candidate 0 = correct key
    vals, step = [], max(1, (1 << 18) // m); t0 = time.time()
    for s in range(0, len(dt), step):
        xb = o.states(dt[s:s + step], db[s:s + step]); nc = xb.shape[0]
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            lg = model(to_input(xb.reshape(-1, 2, 2), arch, mode))
        vals.append(lg.float().view(nc, m).sum(1) / math.log(2))      # sum log2(z/(1-z)) == sum logit / ln2
    if dev.type == "cuda": torch.cuda.synchronize()
    thr = len(dt) * m / (time.time() - t0); v = torch.cat(vals)
    vc, vw = v[0], v[1:]                                    # candidate 0 is delta=0 (correct key) in both sweeps
    mu_w, sd_w = vw.mean().item(), vw.std().item()
    return dict(v_correct=vc.item(), mu_wrong=mu_w, sigma_wrong=sd_w, peak_ratio=vc.item() / mu_w if abs(mu_w) > 1e-9 else float("nan"),
                zscore=(vc.item() - mu_w) / max(sd_w, 1e-12), rank=int((vw >= vc).sum().item()) + 1,
                Dc=2 * m, net_evals_full_search=(2 ** 32) * m, est_hours_full_2p32=(2 ** 32) * m / thr / 3600)

# ----------------------------------------------------------------------------------------
# 6. Self-test, sweep, tables, CLI
# ----------------------------------------------------------------------------------------
def selftest(dev):
    ops = AESOps(dev); h = lambda s: torch.tensor(list(bytes.fromhex(s)), dtype=torch.uint8, device=dev)[None]
    rk = ops.key_schedule(h("000102030405060708090a0b0c0d0e0f"), 10)
    ct = ops.fwd(h("00112233445566778899aabbccddeeff"), rk, 10, last_mc=False)          # FIPS-197 App. C.1
    assert bytes(ct[0].tolist()).hex() == "69c4e0d86a7b0430d8cdb78070b4c55a", "AES-128 test vector FAILED"
    x = torch.randint(0, 256, (64, 16), dtype=torch.uint8, device=dev)
    assert (ops.imc(ops.mc(x)) == x).all() and (ops.isr[ops.sr] == torch.arange(16, device=dev)).all()
    o = WKRPOracle(2, 2, 32, dev); z = torch.zeros(1, 2, dtype=torch.uint8, device=dev)
    assert (o.states(z, z)[0, :, 0] == o.true0).all(), "partial decryption/encryption inconsistent with true sum"
    print("selftest OK (FIPS-197 vector, MC/IMC inverse, SR/ISR inverse, WKRP partial-round consistency)")

TABLE1 = [(1, 1, "full", "ndgohr"), (1, 1, "full", "dbitnet"), (2, 2, "full", "ndgohr"), (2, 2, "full", "dbitnet"),
          (2, 2, "two", "ndgohr"), (2, 2, "two", "dbitnet"), (3, 3, "full", "ndgohr"), (3, 3, "full", "dbitnet"),
          (3, 3, "two", "dbitnet")]
INPNAME = {"full": "Full (16B)", "col": "1 Column (4B)", "two": "2 Bytes"}

def table1(rs):
    L = ["| Round Config (r1+r2) | Input Size | Model | Acc | TPR | TNR | z vs 0.5 | Params | Train s/epoch |", "|:--|:--|:--|:--|:--|:--|:--|:--|:--|"]
    for r in rs:
        L.append(f"| ZIP-AES {r['cfg']} | {INPNAME[r['inp']]} | {r['arch']} | {r['acc']:.5f} | {r['tpr']:.5f} | {r['tnr']:.5f} | "
                 f"{r['z']:.1f} | {r['params']:,} | {r['sec_per_epoch']:.1f} |")
    return "\n".join(L)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["selftest", "run", "sweep"])
    ap.add_argument("--arch", default="dbitnet", choices=["ndgohr", "dbitnet"]); ap.add_argument("--r1", type=int, default=2)
    ap.add_argument("--r2", type=int, default=2); ap.add_argument("--inp", default="full", choices=list(BYTES))
    ap.add_argument("--n", type=int, default=10_000_000); ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--mode", default="pair", choices=["pair", "diff"])
    ap.add_argument("--key_mode", default="per_sample", choices=["per_sample", "fixed"])
    ap.add_argument("--blocks", type=int, default=5); ap.add_argument("--pool", default="gap", choices=["gap", "flatten"])
    ap.add_argument("--s1_epochs", type=int, default=20); ap.add_argument("--s2_epochs", type=int, default=30)
    ap.add_argument("--wkrp", action="store_true"); ap.add_argument("--wkrp_m", type=int, default=64)
    ap.add_argument("--wkrp_ndelta", type=int, default=4096); ap.add_argument("--wkrp_sweep", default="random", choices=["random", "top_sweep"])
    ap.add_argument("--out", default="results.json"); a = ap.parse_args()

    world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
    if world > 1:
        dist.init_process_group("nccl"); torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dev = torch.device(f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True; torch.backends.cudnn.benchmark = True
    if a.cmd == "selftest": return selftest(dev)

    cfgs = TABLE1 if a.cmd == "sweep" else [(a.r1, a.r2, a.inp, a.arch)]
    results = []
    for r1, r2, inp, arch in cfgs:
        res, raw = run_experiment(a, arch, r1, r2, inp, dev, rank, world)
        if a.wkrp and inp == "two" and rank == 0:
            res["wkrp"] = wkrp(raw, arch, a.mode, r1, r2, a.wkrp_m, a.wkrp_ndelta, dev, a.wkrp_sweep)
        results.append(res)
        if rank == 0: print(json.dumps(res), flush=True); json.dump(results, open(a.out, "w"), indent=1)
    if rank == 0: print("\n### Table 1\n" + table1(results))

if __name__ == "__main__":
    main()
