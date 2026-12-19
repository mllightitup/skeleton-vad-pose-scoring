import json
import os


def init_model_params(args, pose_shape):
    return {
        'pose_shape': pose_shape,
        'hidden_channels': args.model_hidden_dim,
        'K': args.K,
        'L': args.L,
        'R': args.R,
        'actnorm_scale': 1.0,
        'flow_permutation': args.flow_permutation,
        'LU_decomposed': True,
        'edge_importance': args.edge_importance,
        'temporal_kernel_size': args.temporal_kernel,
        'strategy': args.adj_strategy,
        'max_hops': args.max_hops,
    }


def dump_args(args, ckpt_dir):
    with open(os.path.join(ckpt_dir, "args.json"), 'w') as fp:
        json.dump(vars(args), fp)


def calc_num_of_params(net):
    num_params = sum(p.numel() for p in net.parameters())
    print("Number of params in net: {}K".format(num_params / 1e3))
    return num_params / 1e3
