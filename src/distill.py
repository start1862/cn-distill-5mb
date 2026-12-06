# -*- coding: utf-8 -*-
import os, time, math, argparse
import torch
import torch.nn.functional as F
from model import MiniLM
import data as D
try:
    import hb
    import store
except Exception:
    hb = None
    store = None

STUDENTS = {
    's1': dict(d=256, nh=8, nl=2, block=128, bs=32, lr=5e-4, steps=6000),
    's2': dict(d=192, nh=6, nl=2, block=128, bs=32, lr=4e-4, steps=7000),
}

def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True)
    ap.add_argument('--teacher', required=True)
    ap.add_argument('--raw', default='raw')
    ap.add_argument('--out', default='out')
    ap.add_argument('--steps', type=int, default=0)
    ap.add_argument('--temp', type=float, default=2.0)
    ap.add_argument('--alpha', type=float, default=0.5)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--threads', type=int, default=4)
    return ap.parse_args()

def lr_at(step, total, base, warm=200):
    if step < warm:
        return base * (step + 1) / warm
    p = (step - warm) / max(1, total - warm)
    return base * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * p)))

def main():
    a = get_args()
    torch.set_num_threads(a.threads)
    cfg = dict(STUDENTS[a.stage])
    steps = a.steps or cfg['steps']
    T, alpha = a.temp, a.alpha
    os.makedirs(a.out, exist_ok=True)
    print('[cfg]', a.stage, cfg, 'steps', steps, 'T', T, 'alpha', alpha, flush=True)
    items = D.build_texts(a.raw, limit=(2000 if a.smoke else 600000))
    stream = D.make_stream(items, cfg['block'], os.path.join(a.out, 'stream.pt'),
                           max_tokens=(200000 if a.smoke else 3000000))
    del items
    tr, va = D.split_stream(stream, cfg['block'])

    if not os.path.exists(a.teacher) and store:
        store.get_file('artifacts/' + os.path.basename(a.teacher), a.teacher)
    tck = torch.load(a.teacher, map_location='cpu')
    tcfg = tck['cfg']
    teacher = MiniLM(D.NF, tcfg['d'], tcfg['nh'], tcfg['nl'], tcfg['block'])
    teacher.load_state_dict(tck['model'])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    print('[teacher] d=%d nl=%d params=%d' % (tcfg['d'], tcfg['nl'], sum(p.numel() for p in teacher.parameters())), flush=True)

    student = MiniLM(D.NF, cfg['d'], cfg['nh'], cfg['nl'], cfg['block'])
    print('[student] params', sum(p.numel() for p in student.parameters()), flush=True)
    opt = torch.optim.AdamW(student.parameters(), lr=cfg['lr'], weight_decay=0.1, betas=(0.9, 0.95))
    gen = torch.Generator().manual_seed(777)
    t0 = time.time()
    best = 1e9

    for step in range(1, steps + 1):
        lr = lr_at(step, steps, cfg['lr'])
        for g in opt.param_groups:
            g['lr'] = lr
        x, y = D.sample_batch(tr, cfg['block'], cfg['bs'], gen)
        with torch.no_grad():
            tl, _ = teacher(x)
        sl, _ = student(x)
        hard = F.cross_entropy(sl.view(-1, sl.size(-1)), y.reshape(-1), ignore_index=-100)
        kd = F.kl_div(F.log_softmax(sl / T, dim=-1).view(-1, sl.size(-1)),
                      F.softmax(tl / T, dim=-1).view(-1, sl.size(-1)),
                      reduction='batchmean') * (T * T)
        loss = alpha * hard + (1.0 - alpha) * kd
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        if hb and (step % 200 == 0 or step == steps):
            hb.beat(a.stage, step=step, total=steps, loss=round(loss.item(), 4), sec=round(time.time() - t0))
        if step % 100 == 0 or step == steps:
            print('[step %d/%d] loss=%.4f hard=%.4f kd=%.4f lr=%.2e %.0fs' % (step, steps, loss.item(), hard.item(), kd.item(), lr, time.time() - t0), flush=True)
        if step % 1000 == 0 or step == steps:
            student.eval()
            tot = 0.0
            with torch.no_grad():
                for i in range(0, va.numel() - cfg['block'] - 2, cfg['block']):
                    vx = va[i:i + cfg['block']].unsqueeze(0)
                    vy = va[i + 1:i + 1 + cfg['block']].unsqueeze(0)
                    _, vl2 = student(vx, vy)
                    tot += vl2.item()
            student.train()
            print('[val] step %d loss=%.4f ppl=%.1f' % (step, tot and (tot / 20), math.exp(tot / 20)), flush=True)
        if step % 1000 == 0 or step == steps:
            torch.save({'model': student.state_dict(), 'step': step, 'cfg': cfg},
                       os.path.join(a.out, a.stage + '_last.pt'))
            print('[save]', a.stage, 'step', step, flush=True)
    print('[done]', a.stage, flush=True)
    if store:
        store.put_file(os.path.join(a.out, a.stage + '_last.pt'), 'artifacts/%s_last.pt' % a.stage)


if __name__ == '__main__':
    main()
