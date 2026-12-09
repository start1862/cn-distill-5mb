# -*- coding: utf-8 -*-
import os, sys, time, json, math, argparse
import torch
from model import MiniLM
import data as D
try:
    import hb
    import store
except Exception:
    hb = None
    store = None

STAGES = {
    'teacher': dict(d=1024, nh=16, nl=12, block=256, bs=4, lr=6e-4, steps=200000, wd=0.1),
    's1':      dict(d=512, nh=8, nl=8, block=384, bs=8, lr=6e-4, steps=30000, wd=0.1),
    's2':      dict(d=256, nh=8, nl=6, block=384, bs=8, lr=5e-4, steps=20000, wd=0.1),
}

def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='teacher')
    ap.add_argument('--steps', type=int, default=0)
    ap.add_argument('--raw', default='raw')
    ap.add_argument('--out', default='out')
    ap.add_argument('--resume', default='')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--chunk', type=int, default=0)
    ap.add_argument('--vocab', type=int, default=32000)
    return ap.parse_args()

def lr_at(step, total, base, warm=200):
    if step < warm:
        return base * (step + 1) / warm
    p = (step - warm) / max(1, total - warm)
    return base * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * p)))


def save_ckpt(model, cfg, step, out, stage, last=False, best_val=None):
    sd = {k: v.to(torch.float16) for k, v in model.state_dict().items()}
    obj = {'model': sd, 'step': step, 'cfg': cfg}
    if best_val is not None:
        obj['val'] = best_val
    name = stage + ('_last.pt' if last else '_best.pt')
    path = os.path.join(out, name)
    torch.save(obj, path)
    print('[save]', name, 'step', step, os.path.getsize(path) // 1048576, 'MB', flush=True)
    return path

def main():
    a = get_args()
    torch.set_num_threads(a.threads)
    cfg = dict(STAGES[a.stage])
    steps = a.steps or cfg['steps']
    if a.chunk:
        steps = a.chunk
    os.makedirs(a.out, exist_ok=True)
    print('[cfg]', a.stage, cfg, 'steps=', steps, flush=True)

    items = D.build_texts(a.raw, limit=(2000 if a.smoke else 200000))
    import tok as TK
    vpath = os.path.join(a.out, 'vocab.json')
    if a.resume:
        rdir = os.path.dirname(os.path.abspath(a.resume))
        cand = os.path.join(rdir, 'vocab.json')
        if os.path.exists(cand) and os.path.abspath(cand) != os.path.abspath(vpath):
            import shutil
            shutil.copy(cand, vpath)
            print('[vocab] reused from', cand, flush=True)
    if os.path.exists(vpath):
        piece = TK.load(vpath)
        print('[vocab] loaded', len(piece['vocab']), flush=True)
    else:
        piece = D.train_vocab(items, vocab_size=a.vocab)
        TK.save(piece, vpath)
    stream, starts = D.make_stream(items, piece, os.path.join(a.out, 'stream.pt'),
                           max_tokens=(200000 if a.smoke else 16000000))
    del items
    n_train = int(len(starts) * 0.98)
    tr_starts = starts[:n_train]
    tr = stream
    va = stream[-cfg['block'] * 40:]
    vb = D.val_batches(va, cfg['block'], 20)
    print('[data] train_tokens', tr.numel(), flush=True)

    vocab_n = 4 + len(piece['vocab'])
    model = MiniLM(vocab_n, cfg['d'], cfg['nh'], cfg['nl'], cfg['block'])
    base_step = 0
    if a.resume:
        sd = torch.load(a.resume, map_location='cpu')
        msd = sd['model']
        cur = model.state_dict()
        mismatch = [k for k in cur if k in msd and tuple(msd[k].shape) != tuple(cur[k].shape)]
        if mismatch:
            print('[resume] SKIP shape mismatch', mismatch[:3], flush=True)
        else:
            model.load_state_dict(msd)
            base_step = int(sd.get('step') or 0)
            print('[resume]', a.resume, 'global_step', base_step, flush=True)
    npar = sum(p.numel() for p in model.parameters())
    print('[model] params', npar, flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'], betas=(0.9, 0.95))
    gen = torch.Generator().manual_seed(1234)
    t0 = time.time()
    best = 1e9
    for local_step in range(1, steps + 1):
        step = base_step + local_step
        lr = lr_at(step, cfg['steps'], cfg['lr'])
        for g in opt.param_groups:
            g['lr'] = lr
        x, y = D.sample_doc_batch(tr, tr_starts, cfg['block'], cfg['bs'], gen)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0 or step == steps:
            print('[step %d/%d] loss=%.4f lr=%.2e %.0fs' % (step, steps, loss.item(), lr, time.time() - t0), flush=True)
        if hb and (step % 200 == 0 or step == steps):
            hb.beat(a.stage, step=step, total=cfg['steps'], loss=round(loss.item(), 4), sec=round(time.time() - t0))
        if step % 1000 == 0 or step == steps:
            model.eval()
            tot = 0.0
            with torch.no_grad():
                for vx, vy in vb:
                    _, vl = model(vx, vy)
                    tot += vl.item()
            model.train()
            vloss = tot / len(vb)
            print('[val] step %d loss=%.4f ppl=%.1f' % (step, vloss, math.exp(vloss)), flush=True)
            if vloss < best:
                best = vloss
                torch.save({'model': model.state_dict(), 'step': step, 'cfg': cfg, 'val': vloss},
                           os.path.join(a.out, a.stage + '_best.pt'))
        if step % 500 == 0 or step == steps:
            path = save_ckpt(model, cfg, step, a.out, a.stage, last=True)
            try:
                import relstore
                relstore.upload(path, a.stage + '_last.pt')
            except Exception as e:
                print('[rel] mid upload err', e, flush=True)
    print('[done] best_val', best, flush=True)
    final = os.path.join(a.out, a.stage + '_last.pt')
    if store and os.path.exists(final):
        store.put_file(final, 'artifacts/%s_last.pt' % a.stage)
    try:
        import relstore
        if os.path.exists(final):
            relstore.upload(final, '%s_last.pt' % a.stage)
    except Exception as e:
        print('[rel] upload err', e, flush=True)

if __name__ == '__main__':
    main()
