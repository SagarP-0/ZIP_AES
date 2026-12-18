#!/usr/bin/env python3
"""
Inception-ResNet (INC) vs SE-ResNet neural distinguishers on  (A) reduced AES-128  and  (B) ZIP-AES.

The two primitives have SEPARATE: data generators (gen_aes_dataset / gen_zip_dataset), output dirs
(out/aes, out/zip), checkpoints, result files and tables. A fresh model is built for every run; nothing is shared.
Only the low-level AES byte operations (AESOps) and the ZIP-AES WKRP oracle are imported from zipaes_nd.py
(same folder), so both pipelines use the identical, FIPS-197-checked round functions.

  pip install torch tqdm
  python nd_inc_se.py selftest
  python nd_inc_se.py run   --primitive aes --r 2 --inp full --arch inc
  python nd_inc_se.py run   --primitive zip --r1 2 --r2 2 --inp two --arch se --keyrec
  python nd_inc_se.py sweep --primitive aes          # SECTION 1 table  -> out/aes/results.json
  python nd_inc_se.py sweep --primitive zip          # SECTION 2 table  -> out/zip/results.json
  torchrun --nproc_per_node=2 nd_inc_se.py sweep --primitive zip --batch 16384
"""
import argparse, json, math, os, time
import torch, torch.nn as nn, torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from zipaes_nd import AESOps, BYTES, WKRPOracle      # BYTES: full=0..15, col=0..3, two=0,1

LN2 = math.log(2)

# ======================================================================================
# 1. MODELS  (new instance per run; logits out, sigmoid folded into BCE-with-logits / inference)
# ======================================================================================
class SEBlock(nn.Module):
    def __init__(s, c, r=4):
        super().__init__(); s.f1, s.f2 = nn.Linear(c, c // r), nn.Linear(c // r, c)
    def forward(s, x):                                   # squeeze -> excite -> scale
        w = torch.sigmoid(s.f2(F.relu(s.f1(x.mean(-1)))))
        return x * w.unsqueeze(-1)

class ResBlock(nn.Module):
    def __init__(s, c, k=3, se=False):
        super().__init__()
        s.c1, s.b1 = nn.Conv1d(c, c, k, padding=k // 2), nn.BatchNorm1d(c)
        s.c2, s.b2 = nn.Conv1d(c, c, k, padding=k // 2), nn.BatchNorm1d(c)
        s.se = SEBlock(c) if se else None
    def forward(s, x):
        h = s.b2(s.c2(F.relu(s.b1(s.c1(x)))))
        if s.se is not None: h = s.se(h)                 # scale residual BEFORE adding the skip
        return F.relu(x + h)

def _pool(h, mode): return h.mean(-1) if mode == "gap" else h.flatten(1)

class InceptionResNet(nn.Module):
    def __init__(s, in_ch, L, nf=32, blocks=5, grow=False, pool="gap"):
        super().__init__()
        s.br = nn.ModuleList([nn.Conv1d(in_ch, nf, k, padding=k // 2) for k in (1, 3, 5, 7)])
        s.bn = nn.BatchNorm1d(4 * nf)
        s.tower = nn.Sequential(*[ResBlock(4 * nf, 3 + 2 * i if grow else 3) for i in range(blocks)])
        s.pool = pool; f = 4 * nf if pool == "gap" else 4 * nf * L
        s.head = nn.Sequential(nn.Linear(f, 128), nn.BatchNorm1d(128), nn.ReLU(),
                               nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Linear(64, 1))
    def forward(s, x):
        h = F.relu(s.bn(torch.cat([b(x) for b in s.br], 1)))
        return s.head(_pool(s.tower(h), s.pool)).squeeze(1)

class SEResNet(nn.Module):
    def __init__(s, in_ch, L, ch=32, blocks=5, pool="gap"):
        super().__init__()
        s.stem = nn.Sequential(nn.Conv1d(in_ch, ch, 1), nn.BatchNorm1d(ch), nn.ReLU())
        s.tower = nn.Sequential(*[ResBlock(ch, 3, se=True) for _ in range(blocks)])
        s.pool = pool; f = ch if pool == "gap" else ch * L
        s.head = nn.Sequential(nn.Linear(f, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Linear(128, 1))
    def forward(s, x): return s.head(_pool(s.tower(s.stem(x)), s.pool)).squeeze(1)

def build_model(arch, nb, a):
    L = nb * 8
    return InceptionResNet(2, L, grow=a.inc_grow, pool=a.pool) if arch == "inc" else SEResNet(2, L, pool=a.pool)

# ======================================================================================
# 2A. PRIMITIVE A DATA PIPELINE: reduced AES-128 (MixColumns kept in every round -> ASSUMPTION A1)
# ======================================================================================
def _rng(dev, seed):
    g = torch.Generator(device=dev); g.manual_seed(seed)
    return g, (lambda *s: torch.randint(0, 256, s, device=dev, dtype=torch.uint8, generator=g))

@torch.no_grad()
def gen_aes_dataset(n, r, inp, key_mode, seed, dev, chunk=1 << 20):
    """Y=1: (E(P0), E(P0^D));  Y=0: (E(P0), E(P2)), P2 random, same key. D = 0x80 on byte 0."""
    ops = AESOps(dev); g, rb = _rng(dev, seed); idx = torch.tensor(BYTES[inp], device=dev)
    X = torch.empty(n, 2, len(idx), dtype=torch.uint8); Y = torch.empty(n, dtype=torch.uint8)
    rk0 = ops.key_schedule(rb(1, 16), r) if key_mode == "fixed" else None
    for s in range(0, n, chunk):
        b = min(chunk, n - s)
        y = torch.randint(0, 2, (b,), device=dev, dtype=torch.uint8, generator=g)
        p0, p2 = rb(b, 16), rb(b, 16); d = torch.zeros_like(p0); d[:, 0] = 0x80
        p1 = torch.where(y.bool()[:, None], p0 ^ d, p2)
        rk = rk0 if rk0 is not None else ops.key_schedule(rb(b, 16), r)
        c0, c1 = ops.fwd(p0, rk, r), ops.fwd(p1, rk, r)
        X[s:s + b] = torch.stack([c0[:, idx], c1[:, idx]], 1).cpu(); Y[s:s + b] = y.cpu()
    return X, Y

# ======================================================================================
# 2B. PRIMITIVE B DATA PIPELINE: ZIP-AES_{r1,r2} = AES_r1(x) ^ AES^-1_{-r2}(x)   (independent keys -> A2)
# ======================================================================================
@torch.no_grad()
def gen_zip_dataset(n, r1, r2, inp, key_mode, seed, dev, chunk=1 << 20):
    """Y=1: (S(P0), S(P0^D));  Y=0: (S(P0), S(P2)).  S = ZIP-AES output sum."""
    ops = AESOps(dev); g, rb = _rng(dev, seed); idx = torch.tensor(BYTES[inp], device=dev)
    X = torch.empty(n, 2, len(idx), dtype=torch.uint8); Y = torch.empty(n, dtype=torch.uint8)
    if key_mode == "fixed": kf0, kb0 = ops.key_schedule(rb(1, 16), r1), ops.key_schedule(rb(1, 16), r2)
    for s in range(0, n, chunk):
        b = min(chunk, n - s)
        y = torch.randint(0, 2, (b,), device=dev, dtype=torch.uint8, generator=g)
        p0, p2 = rb(b, 16), rb(b, 16); d = torch.zeros_like(p0); d[:, 0] = 0x80
        p1 = torch.where(y.bool()[:, None], p0 ^ d, p2)
        if key_mode == "fixed": kf, kb = kf0, kb0
        else: kf, kb = ops.key_schedule(rb(b, 16), r1), ops.key_schedule(rb(b, 16), r2)
        s0, s1 = ops.zip(p0, kf, kb, r1, r2), ops.zip(p1, kf, kb, r1, r2)
        X[s:s + b] = torch.stack([s0[:, idx], s1[:, idx]], 1).cpu(); Y[s:s + b] = y.cpu()
    return X, Y

# ======================================================================================
# 3. LOADERS (pin_memory, workers, CUDA-stream prefetch), BIT UNPACKING, EVALUATION
# ======================================================================================
class BatchDS(Dataset):
    def __init__(s, X, Y, B): s.X, s.Y, s.B = X, Y, B
    def __len__(s): return math.ceil(len(s.X) / s.B)
    def __getitem__(s, i): j = i * s.B; return s.X[j:j + s.B], s.Y[j:j + s.B]

def make_loader(X, Y, B, rank, world, workers):
    ds = BatchDS(X, Y, B)
    return DataLoader(ds, batch_size=None, sampler=list(range(rank, len(ds), world)), num_workers=workers,
                      pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0)

class Prefetcher:
    """Host->device copies on a side CUDA stream, overlapped with compute on the default stream."""
    def __init__(s, loader, dev):
        s.loader, s.dev = loader, dev; s.stream = torch.cuda.Stream() if dev.type == "cuda" else None
    def __len__(s): return len(s.loader)
    def _load(s, it):
        try: x, y = next(it)
        except StopIteration: return None
        if s.stream is None: return x.to(s.dev), y.to(s.dev)
        with torch.cuda.stream(s.stream): return x.to(s.dev, non_blocking=True), y.to(s.dev, non_blocking=True)
    def __iter__(s):
        it = iter(s.loader); nxt = s._load(it)
        while nxt is not None:
            cur = nxt
            if s.stream is not None:
                torch.cuda.current_stream().wait_stream(s.stream)
                for t in cur: t.record_stream(torch.cuda.current_stream())
            nxt = s._load(it); yield cur

def to_bits(xb):                                         # bytes [B,2,nb] -> float bits [B,2,8*nb] (MSB first)
    sh = torch.arange(7, -1, -1, device=xb.device, dtype=torch.uint8)
    return ((xb.unsqueeze(-1) >> sh) & 1).reshape(xb.shape[0], 2, -1).float()

def amp(dev): return torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")
def is_dist(): return dist.is_available() and dist.is_initialized()

@torch.no_grad()
def evaluate(model, loader, dev):
    model.eval(); c = torch.zeros(5, device=dev, dtype=torch.float64)
    for xb, yb in Prefetcher(loader, dev):
        yb = yb.float()
        with amp(dev): lg = model(to_bits(xb))
        lg = lg.float(); p = (lg > 0).float()
        c += torch.stack([((p == 1) & (yb == 1)).sum(), ((p == 0) & (yb == 0)).sum(), (yb == 1).sum(), (yb == 0).sum(),
                          F.binary_cross_entropy_with_logits(lg, yb, reduction="sum")]).double()
    if is_dist(): dist.all_reduce(c)
    tp, tn, pos, neg, ls = c.tolist(); n = pos + neg
    return dict(acc=(tp + tn) / n, tpr=tp / max(pos, 1), tnr=tn / max(neg, 1), loss=ls / n,
                z=((tp + tn) / n - .5) / math.sqrt(.25 / n))

# ======================================================================================
# 4. TRAINING  (AdamW 1e-3 / wd 1e-4, cosine 1e-3 -> 1e-6; tqdm + epoch summary + checkpoint logging)
# ======================================================================================
def fit(raw, model, tr, va, a, dev, rank, world, tag, ckpt):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=1e-6)
    best, best_state, ep_times, T0 = float("inf"), None, [], time.time()
    for ep in range(a.epochs):
        model.train(); lr = opt.param_groups[0]["lr"]; run, cnt, seen = torch.zeros((), device=dev), 0, 0
        if dev.type == "cuda": torch.cuda.synchronize()
        t0 = time.time()
        bar = tqdm(Prefetcher(tr, dev), total=len(tr), desc=f"{tag} [{ep + 1}/{a.epochs}]", disable=rank != 0, leave=False)
        for i, (xb, yb) in enumerate(bar):
            with amp(dev): lg = model(to_bits(xb))
            loss = F.binary_cross_entropy_with_logits(lg.float(), yb.float())
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            run += loss.detach(); cnt += 1; seen += xb.shape[0]
            if i % 20 == 0:                              # .item() only every 20 steps (avoids a sync per step)
                bar.set_postfix(loss=f"{loss.item():.4f}", samples_per_s=f"{seen * world / (time.time() - t0):,.0f}")
        sched.step()
        if dev.type == "cuda": torch.cuda.synchronize()
        ep_times.append(time.time() - t0)
        tl = (run / max(cnt, 1)).item(); m = evaluate(model, va, dev)
        mem = torch.cuda.max_memory_allocated(dev) / 2 ** 20 if dev.type == "cuda" else 0.0
        if rank == 0:
            print(f"Epoch [{ep + 1}/{a.epochs}] | Train Loss {tl:.5f} | Val Loss {m['loss']:.5f} | Acc {m['acc']:.5f} | "
                  f"TPR {m['tpr']:.5f} | TNR {m['tnr']:.5f} | LR {lr:.2e} | Elapsed {time.time() - T0:.0f}s | "
                  f"GPU Mem {mem:.0f} MB", flush=True)
        if m["loss"] < best:
            best = m["loss"]; best_state = {k: v.detach().clone() for k, v in raw.state_dict().items()}
            if rank == 0:
                torch.save(best_state, ckpt)
                print(f"  >> new best val loss {best:.5f} -> checkpoint saved to {ckpt}", flush=True)
    raw.load_state_dict(best_state)
    return sum(ep_times) / len(ep_times)

def run_experiment(a, prim, arch, cfg, inp, dev, rank, world):
    out = os.path.join(a.out_dir, prim); os.makedirs(os.path.join(out, "ckpt"), exist_ok=True)
    name = f"{'r%d' % cfg if prim == 'aes' else '%d+%d' % cfg}_{inp}_{arch}"
    N = a.n_train + 2 * a.n_eval
    X, Y = gen_aes_dataset(N, cfg, inp, a.key_mode, a.seed, dev) if prim == "aes" else \
           gen_zip_dataset(N, cfg[0], cfg[1], inp, a.key_mode, a.seed, dev)
    a_, b_ = a.n_train, a.n_train + a.n_eval
    L = [make_loader(X[s:e], Y[s:e], a.batch, rank, world, a.workers) for s, e in ((0, a_), (a_, b_), (b_, N))]
    raw = build_model(arch, len(BYTES[inp]), a).to(dev)                       # fresh instance
    model = DDP(raw, device_ids=[dev.index]) if world > 1 else raw
    t = fit(raw, model, L[0], L[1], a, dev, rank, world, name, os.path.join(out, "ckpt", name + ".pt"))
    m = evaluate(model, L[2], dev)
    res = dict(primitive=prim, cfg=cfg, inp=inp, arch=arch, params=sum(p.numel() for p in raw.parameters()),
               sec_per_epoch=t, **m)
    if rank == 0: print("TEST", json.dumps(res), flush=True)
    return res, raw

# ======================================================================================
# 5. KEY RECOVERY  (log-likelihood v(k) = sum log2(z/(1-z)) = sum logit / ln 2)
# ======================================================================================
class AESOracle:
    """Target = AES_{r+1}, distinguisher on AES_r, bytes 0,1. Guess 2 equivalent-key bytes of the last round:
       T[p] = ISB( IMC(C)[ISR[p]] ^ IMC(K_{r+1})[ISR[p]] )."""
    def __init__(s, r, m, dev, seed=1234):
        s.ops = ops = AESOps(dev); g, rb = _rng(dev, seed)
        rk = ops.key_schedule(rb(1, 16), r + 1); p0 = rb(m, 16); p1 = p0.clone(); p1[:, 0] ^= 0x80
        s.idx = torch.tensor(BYTES["two"], device=dev); Pf = ops.isr[s.idx]
        s.c0, s.c1 = ops.imc(ops.fwd(p0, rk, r + 1))[:, Pf], ops.imc(ops.fwd(p1, rk, r + 1))[:, Pf]
        s.ek = ops.imc(rk[:, r + 1])[0, Pf]; s.true0 = ops.fwd(p0, rk, r)[:, s.idx]
    def states(s, dk):                                    # dk [nc,2] -> [nc,m,2(pair),2(bytes)]
        k = s.ek[None] ^ dk
        return torch.stack([s.ops.isb[(c[None] ^ k[:, None]).long()] for c in (s.c0, s.c1)], 2)

@torch.no_grad()
def score_candidates(model, state_fn, ncand, m, dev):
    model.eval(); out, step, t0 = [], max(1, (1 << 18) // m), time.time()
    for s in range(0, ncand, step):
        xb = state_fn(s, min(ncand, s + step)); nc = xb.shape[0]
        with amp(dev): lg = model(to_bits(xb.reshape(-1, 2, 2)))
        out.append(lg.float().view(nc, m).sum(1) / LN2)
    if dev.type == "cuda": torch.cuda.synchronize()
    return torch.cat(out), ncand * m / (time.time() - t0)

def stats(v, m, full_cands, thr):
    vc, vw = v[0], v[1:]; mu, sd = vw.mean().item(), vw.std().item()
    return dict(v_correct=vc.item(), mu_wrong=mu, sigma_wrong=sd, zscore=(vc.item() - mu) / max(sd, 1e-12),
                rank=int((vw >= vc).sum().item()) + 1, Dc=2 * m, Tc_net_evals=full_cands * m,
                est_hours_full=full_cands * m / thr / 3600)

@torch.no_grad()
def keyrec_aes(model, r, m, dev):
    o = AESOracle(r, m, dev)                              # exhaustive 2^16 sweep; candidate 0 = true key
    f = lambda s, e: o.states(torch.stack([(torch.arange(s, e, device=dev) >> 8), torch.arange(s, e, device=dev) & 255], 1).to(torch.uint8))
    v, thr = score_candidates(model, f, 1 << 16, m, dev); return stats(v, m, 1 << 16, thr)

@torch.no_grad()
def keyrec_zip(model, r1, r2, m, ndelta, dev):
    o = WKRPOracle(r1, r2, m, dev)                        # needs per-branch outputs -> ASSUMPTION Z1
    dt = torch.randint(0, 256, (ndelta, 2), device=dev, dtype=torch.uint8); db = torch.randint(0, 256, (ndelta, 2), device=dev, dtype=torch.uint8)
    dt[0] = 0; db[0] = 0
    v, thr = score_candidates(model, lambda s, e: o.states(dt[s:e], db[s:e]), ndelta, m, dev)
    return stats(v, m, 2 ** 32, thr)                      # sampled WKRP; full 2^32 search cost extrapolated

# ======================================================================================
# 6. SELFTEST, TABLES, CLI
# ======================================================================================
def selftest(dev):
    ops = AESOps(dev); h = lambda s: torch.tensor(list(bytes.fromhex(s)), dtype=torch.uint8, device=dev)[None]
    rk = ops.key_schedule(h("000102030405060708090a0b0c0d0e0f"), 10)
    assert bytes(ops.fwd(h("00112233445566778899aabbccddeeff"), rk, 10, last_mc=False)[0].tolist()).hex() == "69c4e0d86a7b0430d8cdb78070b4c55a"
    o = AESOracle(2, 16, dev); z = torch.zeros(1, 2, dtype=torch.uint8, device=dev)
    assert (o.states(z)[0, :, 0] == o.true0).all(), "AES partial-decryption inconsistent"
    o = WKRPOracle(2, 2, 16, dev); assert (o.states(z, z)[0, :, 0] == o.true0).all(), "ZIP partial round inconsistent"
    class A: inc_grow = False; pool = "gap"
    for arch in ("inc", "se"):
        for inp in BYTES:
            mdl = build_model(arch, len(BYTES[inp]), A).to(dev).eval()
            assert mdl(torch.rand(4, 2, 8 * len(BYTES[inp]), device=dev)).shape == (4,)
        print(arch, "params (full input):", sum(p.numel() for p in build_model(arch, 16, A).parameters()))
    print("selftest OK")

NAME = {"inc": "Inception ResNet", "se": "SE-ResNet"}; INP = {"full": "Full State (16B)", "col": "1 Column (4B)", "two": "2 Bytes"}
def table(rs, prim):
    h = "Target Rounds" if prim == "aes" else "Round Config (r1+r2)"
    L = [f"| {h} | Input State Size | Architecture | Acc | TPR | TNR | z vs 0.5 | Parameters | Epoch Time (s) |", "|:--|:--|:--|:--|:--|:--|:--|:--|:--|"]
    for r in rs:
        tgt = f"{r['cfg']} Rounds" if prim == "aes" else f"ZIP-AES {r['cfg'][0]}+{r['cfg'][1]}"
        L.append(f"| **{tgt}** | {INP[r['inp']]} | {NAME[r['arch']]} | {r['acc']:.5f} | {r['tpr']:.5f} | {r['tnr']:.5f} | "
                 f"{r['z']:.1f} | {r['params']:,} | {r['sec_per_epoch']:.1f} |")
    return "\n".join(L)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["selftest", "run", "sweep"])
    ap.add_argument("--primitive", choices=["aes", "zip"], default="aes"); ap.add_argument("--arch", choices=["inc", "se"], default="inc")
    ap.add_argument("--r", type=int, default=2); ap.add_argument("--r1", type=int, default=2); ap.add_argument("--r2", type=int, default=2)
    ap.add_argument("--inp", choices=list(BYTES), default="full"); ap.add_argument("--aes_rounds", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--n_train", type=int, default=10_000_000); ap.add_argument("--n_eval", type=int, default=1_000_000)
    ap.add_argument("--batch", type=int, default=16384); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--key_mode", choices=["per_sample", "fixed"], default="per_sample")
    ap.add_argument("--pool", choices=["gap", "flatten"], default="gap"); ap.add_argument("--inc_grow", action="store_true")
    ap.add_argument("--keyrec", action="store_true"); ap.add_argument("--kr_m", type=int, default=64); ap.add_argument("--kr_ndelta", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out_dir", default="out"); a = ap.parse_args()

    world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
    if world > 1: dist.init_process_group("nccl"); torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dev = torch.device(f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True; torch.backends.cudnn.benchmark = True
    if a.cmd == "selftest": return selftest(dev)

    if a.cmd == "sweep":
        jobs = [(c, i) for c in ([r for r in a.aes_rounds] if a.primitive == "aes" else [(1, 1)]) for i in ("full", "two")] if a.primitive == "aes" \
               else [((1, 1), "full"), ((2, 2), "full"), ((2, 2), "two"), ((3, 3), "two")]
        jobs = [(c, i, ar) for c, i in jobs for ar in ("inc", "se")]
    else:
        jobs = [(a.r if a.primitive == "aes" else (a.r1, a.r2), a.inp, a.arch)]
    results = []
    for cfg, inp, arch in jobs:
        res, raw = run_experiment(a, a.primitive, arch, cfg, inp, dev, rank, world)
        if a.keyrec and inp == "two" and rank == 0:
            res["keyrec"] = keyrec_aes(raw, cfg, a.kr_m, dev) if a.primitive == "aes" else keyrec_zip(raw, cfg[0], cfg[1], a.kr_m, a.kr_ndelta, dev)
            print("KEYREC", json.dumps(res["keyrec"]), flush=True)
        results.append(res)
        if rank == 0: json.dump(results, open(os.path.join(a.out_dir, a.primitive, "results.json"), "w"), indent=1)
    if rank == 0: print(f"\n### SECTION {'1: Standard AES-128' if a.primitive == 'aes' else '2: ZIP-AES PRF'}\n" + table(results, a.primitive))

if __name__ == "__main__":
    main()
