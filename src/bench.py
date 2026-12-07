# -*- coding: utf-8 -*-
"""测 200M 级模型在 runner 上的真实吞吐与内存"""
import os, sys, time, json
import torch
from model import MiniLM

def run(d, nl, nh, block, bs, steps, vocab=32000, tag=''):
    m = MiniLM(vocab, d, nh, nl, block)
    npar = sum(p.numel() for p in m.parameters())
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
    x = torch.randint(0, vocab, (bs, block))
    y = torch.randint(0, vocab, (bs, block))
    t0 = time.time()
    for i in range(steps):
        logits, _ = m(x)
        loss = torch.nn.functional.cross_entropy(logits.view(-1, vocab), y.view(-1))
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    sec = (time.time() - t0) / steps
    rss = int(open('/proc/self/status').read().split('VmRSS:')[1].split()[0]) // 1024
    print('[bench] %s d=%d nl=%d block=%d bs=%d params=%.1fM  s/step=%.2f  rss=%dMB' % (tag, d, nl, block, bs, npar/1e6, sec, rss), flush=True)
    return dict(tag=tag, params=npar, s_per_step=sec, rss_mb=rss)

if __name__ == '__main__':
    res = []
    res.append(run(1024, 12, 16, 256, 2, 6, tag='200M-small-batch'))
    res.append(run(1024, 12, 16, 512, 2, 5, tag='200M-block512'))
    res.append(run(768, 12, 12, 512, 4, 5, tag='110M-ref'))
    json.dump(res, open('bench.json', 'w'), indent=1)
    print(json.dumps(res, indent=1), flush=True)
