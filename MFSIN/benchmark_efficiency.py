"""
One-shot script: Params (M), post-backbone FLOPs (G), peak GPU memory (G) for MSFIN.
Run from the MFSIN directory: python benchmark_efficiency.py [--no_wandb] [other train args]
"""
import sys
from typing import Optional

if '--no_wandb' not in sys.argv:
    sys.argv.append('--no_wandb')

import torch
import torch.nn as nn

from common.utils import setup_run, set_seed
from models.msfin import MSFIN


class PostBackboneHead(nn.Module):
    """Same tensor path as test.evaluate after encoder (local_feat1 -> mfin)."""

    def __init__(self, msfin: MSFIN):
        super().__init__()
        self.m = msfin
        self.args = msfin.args

    def forward(self, data_shot1, data_query1, data_shot2, data_query2):
        m = self.m
        args = self.args
        k = args.way * args.shot

        m.mode = 'local_feat1'
        local_shot1 = m(data_shot1)
        local_query1 = m(data_query1)
        m.mode = 'local_feat2'
        local_shot2 = m(data_shot2)
        local_query2 = m(data_query2)
        m.mode = 'msfn1'
        glo_shot1 = m(data_shot1)
        glo_query1 = m(data_query1)
        sele_local_shot1 = m(local_shot1)
        sele_local_query1 = m(local_query1)
        _, c, n = sele_local_shot1.shape
        sele_local_shot1 = sele_local_shot1.reshape(args.way, -1, c, n).permute(0, 2, 1, 3).reshape(args.way, c, -1)
        sele_local_query1 = sele_local_query1.reshape(args.way * args.query, -1, c, n).permute(0, 2, 1, 3).reshape(
            args.way * args.query, c, -1
        )
        m.mode = 'msfn2'
        glo_shot2 = m(data_shot2)
        glo_query2 = m(data_query2)
        sele_local_shot2 = m(local_shot2)
        sele_local_query2 = m(local_query2)
        _, c, n = sele_local_shot2.shape
        sele_local_shot2 = sele_local_shot2.reshape(args.way, -1, c, n).permute(0, 2, 1, 3).reshape(args.way, c, -1)
        sele_local_query2 = sele_local_query2.reshape(args.way * args.query, -1, c, n).permute(0, 2, 1, 3).reshape(
            args.way * args.query, c, -1
        )
        all_shot = torch.cat((glo_shot1, glo_shot2, sele_local_shot1, sele_local_shot2), dim=-1)
        all_qry = torch.cat((glo_query1, glo_query2, sele_local_query1, sele_local_query2), dim=-1)
        m.mode = 'mfin'
        logits = m((all_shot, all_qry))
        return logits


def count_params_m(model: nn.Module) -> float:
    n = sum(p.numel() for p in model.parameters())
    return n / 1e6


def forward_one_episode_eval(model: MSFIN, data: torch.Tensor, args):
    """One validation episode (same ops as test.evaluate inner loop). Use bare MSFIN on one GPU."""
    k = args.way * args.shot
    model.mode = 'encoder'
    data1, data2 = model(data)
    data_shot1, data_query1 = data1[:k], data1[k:]
    data_shot2, data_query2 = data2[:k], data2[k:]
    model.mode = 'local_feat1'
    local_shot1 = model(data_shot1)
    local_query1 = model(data_query1)
    model.mode = 'local_feat2'
    local_shot2 = model(data_shot2)
    local_query2 = model(data_query2)
    model.mode = 'msfn1'
    glo_shot1 = model(data_shot1)
    glo_query1 = model(data_query1)
    sele_local_shot1 = model(local_shot1)
    sele_local_query1 = model(local_query1)
    _, c, n = sele_local_shot1.shape
    sele_local_shot1 = sele_local_shot1.reshape(args.way, -1, c, n).permute(0, 2, 1, 3).reshape(args.way, c, -1)
    sele_local_query1 = sele_local_query1.reshape(args.way * args.query, -1, c, n).permute(0, 2, 1, 3).reshape(
        args.way * args.query, c, -1
    )
    model.mode = 'msfn2'
    glo_shot2 = model(data_shot2)
    glo_query2 = model(data_query2)
    sele_local_shot2 = model(local_shot2)
    sele_local_query2 = model(local_query2)
    _, c, n = sele_local_shot2.shape
    sele_local_shot2 = sele_local_shot2.reshape(args.way, -1, c, n).permute(0, 2, 1, 3).reshape(args.way, c, -1)
    sele_local_query2 = sele_local_query2.reshape(args.way * args.query, -1, c, n).permute(0, 2, 1, 3).reshape(
        args.way * args.query, c, -1
    )
    all_shot = torch.cat((glo_shot1, glo_shot2, sele_local_shot1, sele_local_shot2), dim=-1)
    all_qry = torch.cat((glo_query1, glo_query2, sele_local_query1, sele_local_query2), dim=-1)
    model.mode = 'mfin'
    logits = model((all_shot, all_qry))
    return logits


def bench_flops_g(msfin: MSFIN, args) -> Optional[float]:
    try:
        from fvcore.nn import FlopCountAnalysis
    except ImportError:
        print('[bench] fvcore not installed; skip FLOPs (pip install fvcore)')
        return None

    msfin.eval()
    head = PostBackboneHead(msfin).cuda()
    k = args.way * args.shot
    nq = args.way * args.query
    ds1 = torch.randn(k, 320, 10, 10, device='cuda')
    dq1 = torch.randn(nq, 320, 10, 10, device='cuda')
    ds2 = torch.randn(k, 640, 5, 5, device='cuda')
    dq2 = torch.randn(nq, 640, 5, 5, device='cuda')
    flops = FlopCountAnalysis(head, (ds1, dq1, ds2, dq2)).total()
    return flops / 1e9


def bench_peak_mem_g(args) -> float:
    """Single-GPU full model; avoids DataParallel splitting the episode batch."""
    model = MSFIN(args).cuda()
    model.eval()
    n = args.way * (args.shot + args.query)
    data = torch.randn(n, 3, 84, 84, device='cuda')

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(torch.cuda.current_device())
    with torch.no_grad():
        _ = forward_one_episode_eval(model, data, args)
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated(torch.cuda.current_device()) / 1e9


def main():
    args = setup_run(arg_mode='train')
    set_seed(args.seed)

    msfin = MSFIN(args).cuda()
    params_m = count_params_m(msfin)
    print(f'[bench] Params: {params_m:.4f} M (full MSFIN, no DataParallel)')

    flops_g = bench_flops_g(msfin, args)
    if flops_g is not None:
        print(f'[bench] FLOPs (post-backbone, eval path): {flops_g:.4f} G')

    mem_g = bench_peak_mem_g(args)
    print(f'[bench] Peak memory (one episode, eval+no_grad, single GPU full model): {mem_g:.4f} GB')


if __name__ == '__main__':
    main()
