import importlib
import os
import random
import threading

import numpy as np
import torch

from args import create_exp_dirs, init_parser, init_sub_args
from dataset import get_dataset_and_loader
from models.STG_NF.model_pose import STG_NF
from models.training import Trainer
from utils.data_utils import trans_list
from utils.optim_init import init_optimizer, init_scheduler
from utils.scoring_utils import score_dataset
from utils.train_utils import calc_num_of_params, dump_args, init_model_params


def main():
    # scikit-learn (for the final AUC) is the slowest import; load it in the background while data and GPU work
    threading.Thread(target=importlib.import_module, args=('sklearn.metrics',), daemon=True).start()
    parser = init_parser()
    args = parser.parse_args()

    if args.seed == 999:  # Record and init seed
        args.seed = torch.initial_seed()
        np.random.seed(0)
    else:
        random.seed(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False  # benchmark=True picks conv algorithms by timing and breaks reproducibility
        torch.manual_seed(args.seed)
        np.random.seed(0)

    args, model_args = init_sub_args(args)
    args.ckpt_dir = create_exp_dirs(args.exp_dir, dirmap=args.dataset)

    pretrained = vars(args).get('checkpoint', None)
    dataset, loader = get_dataset_and_loader(args, trans_list=trans_list, only_test=(pretrained is not None))

    model = STG_NF(**init_model_params(args, dataset['test'].sample_shape)).to(args.device)
    calc_num_of_params(model)
    trainer = Trainer(args, model, loader['train'], loader['test'],
                      optimizer_f=init_optimizer(args.model_optimizer, lr=args.model_lr),
                      scheduler_f=init_scheduler(args.model_sched, lr=args.model_lr, epochs=args.epochs))
    if pretrained:
        trainer.load_checkpoint(pretrained)
    else:
        from torch.utils.tensorboard import SummaryWriter  # only needed for training
        writer = SummaryWriter(log_dir=os.path.join(args.ckpt_dir, 'tb'))
        trainer.train(log_writer=writer)
        writer.close()
        dump_args(args, args.ckpt_dir)

    normality_scores = trainer.test()
    auc, scores = score_dataset(normality_scores, dataset["test"].metadata, args=args)

    print("\n-------------------------------------------------------")
    print("\033[92m Done with {}% AuC for {} samples\033[0m".format(auc * 100, scores.shape[0]))
    print("-------------------------------------------------------\n\n")


if __name__ == '__main__':
    main()
