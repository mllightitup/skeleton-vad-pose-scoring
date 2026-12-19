"""
Training and evaluation loop, based on https://github.com/amirmk89/gepc.

Batches come from dataset.DeviceBatches and are already on the device. The per-step loss stays on
the GPU and is copied to the host once per epoch, so a step never waits for the CPU. On CUDA the
forward+backward pass of full-size training batches is replayed from a CUDA graph: the same kernels
run, only the per-kernel launch overhead of this small, launch-bound model is removed.
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm


def adjust_lr(optimizer, epoch, lr=None, lr_decay=None, scheduler=None):
    if scheduler is not None:
        scheduler.step()
        return scheduler.get_last_lr()[0]
    if lr is None or lr_decay is None:
        raise ValueError('Missing parameters for LR adjustment')
    new_lr = lr * (lr_decay ** epoch)
    for param_group in optimizer.param_groups:
        param_group['lr'] = new_lr
    return new_lr


class _TrainNLL(nn.Module):
    """x, label -> per-sample NLL; the callable that gets CUDA-graphed."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, label):
        return self.model(x, label=label)[1]


class Trainer:
    def __init__(self, args, model, train_loader, test_loader, optimizer_f, scheduler_f=None):
        self.model = model
        self.args = args
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.optimizer = optimizer_f(self.model.parameters())
        self.scheduler = None if scheduler_f is None else scheduler_f(self.optimizer)
        self.loss_history = None

    def adjust_lr(self, epoch):
        return adjust_lr(self.optimizer, epoch, self.args.model_lr, self.args.model_lr_decay, self.scheduler)

    def save_checkpoint(self, epoch, filename='checkpoint.pth.tar'):
        state = {'epoch': epoch + 1, 'state_dict': self.model.state_dict(),
                 'optimizer': self.optimizer.state_dict(), 'args': self.args}
        torch.save(state, os.path.join(self.args.ckpt_dir, filename))

    def load_checkpoint(self, filename):
        # Released checkpoints also pickle the training argparse.Namespace; allow just that class.
        with torch.serialization.safe_globals([argparse.Namespace]):
            checkpoint = torch.load(filename, map_location=self.args.device, weights_only=True)
        self.model.load_state_dict(checkpoint['state_dict'], strict=False)
        self.model.set_actnorm_init()
        print("Checkpoint loaded successfully from '{}' at (epoch {})\n".format(filename, checkpoint['epoch']))

    def _graph_train_step(self, first_x, first_label):
        """CUDA-graph the training forward+backward for full batches, before the first step.

        Capture must happen before any eager backward, but the first forward is also where ActNorm
        initialises itself from data. So: (1) a no-grad forward on the first batch performs exactly
        that initialisation, (2) make_graphed_callables warms up and captures, and (3) every buffer
        those extra passes touched (BatchNorm running statistics) is restored. The first real step
        then runs through the graph and sees the same state as the original eager first step."""
        buffers = list(self.model.buffers())
        saved = [b.clone() for b in buffers]
        with torch.no_grad():
            self.model(first_x, label=first_label)  # ActNorm data-dependent init, same values as eager
        graphed = torch.cuda.make_graphed_callables(_TrainNLL(self.model), (first_x, first_label))
        with torch.no_grad():
            for b, s in zip(buffers, saved):
                b.copy_(s)
        torch.cuda.synchronize()
        return graphed

    def train(self, log_writer=None, clip=100):
        args = self.args
        checkpoint_filename = time.strftime("%b%d_%H%M_") + '_checkpoint.pth.tar'
        self.model.train()
        eager = _TrainNLL(self.model)
        graphed = None
        use_graphs = args.cuda_graphs and str(args.device).startswith('cuda')
        bs = self.train_loader.batch_size
        losses_all = []
        for epoch in range(args.epochs):
            losses = torch.empty(len(self.train_loader), device=args.device)
            pbar = tqdm(self.train_loader, desc='Epoch {} / {}'.format(epoch + 1, args.epochs), mininterval=1.0)
            try:
                for itern, (samp, label, score) in enumerate(pbar):
                    if use_graphs and graphed is None and epoch == 0 and itern == 0 and samp.shape[0] == bs:
                        graphed = self._graph_train_step(samp, label)
                    fn = graphed if (graphed is not None and samp.shape[0] == bs) else eager
                    nll = fn(samp, label)
                    if args.model_confidence:
                        nll = nll * score
                    loss = torch.mean(nll)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip)
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                    losses[itern] = loss.detach()
            except KeyboardInterrupt:
                print('Interrupted: saving the current model and stopping')
                self.save_checkpoint(epoch, filename=checkpoint_filename)
                break
            epoch_losses = losses.cpu().numpy()
            losses_all.append(epoch_losses)
            if log_writer is not None:
                for itern, value in enumerate(epoch_losses.tolist()):
                    log_writer.add_scalar('NLL Loss', value, epoch * len(self.train_loader) + itern)
            self.save_checkpoint(epoch, filename=checkpoint_filename)
            new_lr = self.adjust_lr(epoch)
            print('Epoch {}: mean loss {:.4f}, last {:.4f}. Checkpoint saved. New LR: {:.3e}'.format(
                epoch + 1, epoch_losses.mean(), epoch_losses[-1], new_lr))
        self.loss_history = np.concatenate(losses_all) if losses_all else np.empty(0)

    def _graph_eval_forward(self, sample_x):
        """CUDA-graph the eval forward for full test batches (eval mode has no state to disturb)."""
        static_x = sample_x.clone()
        static_label = torch.ones(static_x.shape[0], device=static_x.device)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):  # warmup: lazy cuDNN/cuBLAS initialisation must not land in the capture
                self.model(static_x, label=static_label)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_nll = self.model(static_x, label=static_label)[1]

        def run(x, _keep_alive=(static_label,)):
            # static_label must stay referenced: the graph reads its memory on every replay
            static_x.copy_(x)
            graph.replay()
            return static_nll.clone()
        return run

    @torch.inference_mode()
    def test(self):
        self.model.eval()
        bs = self.test_loader.batch_size
        graphed = None
        scores = []
        for samp, _, score in tqdm(self.test_loader, desc='Test', mininterval=1.0):
            if samp.shape[0] == bs and self.args.cuda_graphs and samp.is_cuda:
                if graphed is None:
                    graphed = self._graph_eval_forward(samp)
                nll = graphed(samp)
            else:
                label = torch.ones(samp.shape[0], device=samp.device)  # the original scores everything as "normal"
                nll = self.model(samp, label=label)[1]
            if self.args.model_confidence:
                nll = nll * score
            scores.append(-1 * nll)
        return torch.cat(scores).cpu().numpy().squeeze().copy(order='C')
