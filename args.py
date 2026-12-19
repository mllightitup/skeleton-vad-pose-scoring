import argparse
import os
import time


def init_sub_args(args):
    """Fill in the pose/video paths derived from --data_dir and --dataset."""
    dataset = "UBnormal" if args.dataset == "UBnormal" else "ShanghaiTech"
    args.pose_path = {'train': args.pose_path_train or os.path.join(args.data_dir, dataset, 'pose', 'train/'),
                      'test': args.pose_path_test or os.path.join(args.data_dir, dataset, 'pose', 'test/')}
    args.vid_path_train = args.vid_path_train or os.path.join(args.data_dir, dataset, 'videos/')
    args.gt_path = os.path.join(args.data_dir, dataset, 'gt', '' if dataset == 'UBnormal' else 'test_frame_mask')
    if args.test_batch_size is None:
        args.test_batch_size = args.batch_size
    args.ckpt_dir = None
    return args, args_rm_prefix(args, 'model_')


def init_parser(default_data_dir='data/', default_exp_dir='data/exp_dir'):
    parser = argparse.ArgumentParser(prog="STG-NF")
    # General
    parser.add_argument('--dataset', type=str, default='ShanghaiTech',
                        choices=['ShanghaiTech', 'ShanghaiTech-HR', 'UBnormal'], help='Dataset for Eval')
    parser.add_argument('--device', type=str, default='cuda:0', metavar='DEV', help="Device (default: 'cuda:0')")
    parser.add_argument('--seed', type=int, metavar='S', default=999,
                        help='Random seed, use 999 for random (default: 999). A fixed seed makes training deterministic')
    parser.add_argument('--data_dir', type=str, default=default_data_dir, metavar='DATA_DIR',
                        help="Directory holding the pose data and ground truth (default: {})".format(default_data_dir))
    parser.add_argument('--exp_dir', type=str, default=default_exp_dir, metavar='EXP_DIR',
                        help="Directory where models are saved (default: {})".format(default_exp_dir))
    parser.add_argument('--pose_path_train', type=str, default=None, help='Override the training pose directory')
    parser.add_argument('--pose_path_test', type=str, default=None, help='Override the test pose directory')
    parser.add_argument('--pose_path_train_abnormal', type=str, default=None,
                        help='Abnormal training poses (supervised UBnormal)')
    parser.add_argument('--vid_path_train', type=str, default=None,
                        help='UBnormal videos with *_annotations masks (supervised UBnormal only)')

    # Data
    parser.add_argument('--cache_dir', type=str, default='data/cache',
                        help='Where preprocessed model inputs are cached (default: data/cache; empty: no cache, the '
                             'inputs are rebuilt in a few seconds)')
    parser.add_argument('--cache_max_gb', type=float, default=20.0,
                        help='After a new cache entry is written, the least recently used entries are deleted until '
                             'the cache is at most this size (about 1.5 GB per pose set; default 20)')
    parser.add_argument('--num_workers', type=int, default=min(16, os.cpu_count() or 1), metavar='W',
                        help='Processes used to parse the pose JSON when the cache is built (default: up to 16)')
    parser.add_argument('--num_transform', type=int, default=2, metavar='T',
                        help='number of transformations to use for augmentation (default: 2)')
    parser.add_argument('--train_seg_conf_th', '-th', type=float, default=0.0, metavar='CONF_TH',
                        help='Training set threshold Parameter (default: 0.0)')
    parser.add_argument('--seg_len', type=int, default=24, metavar='SGLEN',
                        help='Number of frames for training segment sliding window (default: 24)')
    parser.add_argument('--seg_stride', type=int, default=6, metavar='SGST', help='Stride for training segment sliding window')
    parser.add_argument('--specific_clip', type=int, default=None, help='Train and Eval on Specific Clip')
    parser.add_argument('--global_pose_segs', action='store_false', help='Use unnormalized pose segs')

    # Model and training
    parser.add_argument('--checkpoint', type=str, metavar='model', help="Path to a pretrained model")
    parser.add_argument('--batch_size', type=int, default=256, metavar='B', help='Batch size for train')
    parser.add_argument('--test_batch_size', type=int, default=None, metavar='B',
                        help='Batch size for evaluation (default: --batch_size)')
    parser.add_argument('--epochs', '-model_e', type=int, default=8, metavar='E', help='Number of epochs per cycle')
    parser.add_argument('--no_cuda_graphs', dest='cuda_graphs', action='store_false',
                        help='Run every training step eagerly instead of replaying a CUDA graph')
    parser.add_argument('--model_optimizer', '-model_o', type=str, default='adamx', metavar='model_OPT', help="Optimizer")
    parser.add_argument('--model_sched', '-model_s', type=str, default='exp_decay', metavar='model_SCH',
                        help="Optimization LR scheduler")
    parser.add_argument('--model_lr', type=float, default=5e-4, metavar='LR', help='Optimizer Learning Rate Parameter')
    parser.add_argument('--model_lr_decay', '-model_ld', type=float, default=0.99, metavar='LD',
                        help='Optimizer Learning Rate Decay Parameter')
    parser.add_argument('--model_hidden_dim', type=int, default=0, help='Hidden channels of the ST-GCN (0 = none)')
    parser.add_argument('--model_confidence', action='store_true', help='Feed the keypoint confidence as a third channel')
    parser.add_argument('--K', type=int, default=8, help='Flow steps per level')
    parser.add_argument('--L', type=int, default=1, help='Flow levels')
    parser.add_argument('--R', type=float, default=3., help='Mean of the normal-sample prior')
    parser.add_argument('--temporal_kernel', type=int, default=None, help='Odd integer, temporal conv size')
    parser.add_argument('--edge_importance', action='store_true', help='Adjacency matrix edge weights')
    parser.add_argument('--flow_permutation', type=str, default='permute', help='Permutation layer type')
    parser.add_argument('--adj_strategy', type=str, default='uniform', help='Adjacency matrix strategy')
    parser.add_argument('--max_hops', type=int, default=8, help='Adjacency matrix neighbours')
    return parser


def args_rm_prefix(args, prefix):
    wp_args = argparse.Namespace(**vars(args))
    for key, value in vars(args).items():
        if key.startswith(prefix):
            vars(wp_args)[key[len(prefix):]] = value
    return wp_args


def create_exp_dirs(experiment_dir, dirmap=''):
    experiment_dir = os.path.join(experiment_dir, dirmap, time.strftime("%b%d_%H%M"))
    os.makedirs(experiment_dir, exist_ok=True)
    print("Experiment directories created")
    return experiment_dir
