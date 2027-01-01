import argparse
import os
from distutils.util import strtobool

# fmt: off
parser = argparse.ArgumentParser()
parser.add_argument("--exp-name", type=str, default='Exp',
    help="the name of this experiment")
parser.add_argument("--use_dataset", type=str, default='res_Exp_120',
    help="dataset used to train model")
parser.add_argument("--seed", type=int, default=2,
    help="seed of the experiment")
parser.add_argument("--torch-deterministic", type=lambda x: bool(strtobool(x)), default=True, nargs="?", const=True,
    help="if toggled, `torch.backends.cudnn.deterministic=False`")
parser.add_argument("--cuda", type=lambda x: bool(strtobool(x)), default=True, nargs="?", const=True,
    help="if toggled, cuda will be enabled by default")
parser.add_argument("--track", type=lambda x: bool(strtobool(x)), default=False, nargs="?", const=True,
    help="if toggled, this experiment will be tracked with Weights and Biases")
parser.add_argument("--gnn_layer", type=int, default=3,
    help="dataset used to train model")
parser.add_argument("--fea_extract_layer", type=int, default=1,
    help="dataset used to train model")
parser.add_argument("--repeat_times", type=str, default=1,
    help="how many times a same instance used to train")
# Algorithm specific arguments
parser.add_argument("--num-envs", type=int, default=1,
    help="the number of parallel game environments")
parser.add_argument("--total-timesteps", type=int, default=1000000,
    help="total timesteps of the experiments")
parser.add_argument("--learning-rate", type=float, default=1e-5,
    help="the learning rate of the optimizer")
parser.add_argument("--num-steps", type=int, default=64,
    help="the number of steps to run in each environment per policy rollout")
parser.add_argument("--anneal-lr", type=lambda x: bool(strtobool(x)), default=True, nargs="?", const=True,
    help="Toggle learning rate annealing for policy and value networks")
parser.add_argument("--gamma", type=float, default=0.99,
    help="the discount factor gamma")
parser.add_argument("--gae-lambda", type=float, default=0.95,
    help="the lambda for the general advantage estimation")
parser.add_argument("--num-minibatches", type=int, default=16,
    help="the number of mini-batches")
parser.add_argument("--update-epochs", type=int, default=4,
    help="the K epochs to update the policy")
parser.add_argument("--norm-adv", type=lambda x: bool(strtobool(x)), default=True, nargs="?", const=True,
    help="Toggles advantages normalization")
parser.add_argument("--clip-coef", type=float, default=0.1,
    help="the surrogate clipping coefficient")
parser.add_argument("--clip-vloss", type=lambda x: bool(strtobool(x)), default=True, nargs="?", const=True,
    help="Toggles whether or not to use a clipped loss for the value function, as per the paper.")
parser.add_argument("--ent-coef", type=float, default=0.01,
    help="coefficient of the entropy")
parser.add_argument("--vf-coef", type=float, default=0.5,
    help="coefficient of the value function")
parser.add_argument("--max-grad-norm", type=float, default=0.5,
    help="the maximum norm for the gradient clipping")
parser.add_argument("--target-kl", type=float, default=None,
    help="the target KL divergence threshold")
#==========================================================================================================

# parser.add_argument('-env', help='Environment Choices: (Swimmer-v2) (HalfCheetah-v2) (Hopper-v2) ' + '(Walker2d-v2) (Ant-v2)', required=True, type=str)
parser.add_argument('-pr', help='pr', type=int, default=128)
parser.add_argument('-pop_size', help='pop_size', type=int, default=10)
# parser.add_argument('-disable_cuda', help='Disables CUDA', action='store_true')
# parser.add_argument('-render', help='Render gym episodes', action='store_true')
# parser.add_argument('-sync_period', help="How often to sync to population", type=int)
# parser.add_argument('-novelty', help='Use novelty exploration', action='store_true')
# parser.add_argument('-proximal_mut', help='Use safe mutation', action='store_true')
# parser.add_argument('-distil', help='Use distilation crossover', action='store_true')
# parser.add_argument('-distil_type', help='Use distilation crossover. Choices: (fitness) (distance)', type=str, default='fitness')
# parser.add_argument('-EA', help='Use ea', action='store_true')
# parser.add_argument('-RL', help='Use rl', action='store_true')

parser.add_argument('-EA', help='Use ea', type=bool, default=True)
parser.add_argument('-RL', help='Use rl', type=bool, default=True)


# parser.add_argument('-detach_z', help='detach_z', action='store_true')
# parser.add_argument('-random_choose', help='Use random_choose', action='store_true')

# parser.add_argument('-per', help='Use Prioritised Experience Replay', action='store_true')

# parser.add_argument('-use_all', help='Use all', action='store_true')
# parser.add_argument('-intention', help='intention', action='store_true')
parser.add_argument('-mut_mag', help='The magnitude of the mutation', type=float, default=0.05)
parser.add_argument('-tau', help='tau', type=float, default=0.005)
parser.add_argument('-prob_reset_and_sup', help='prob_reset_and_sup', type=float, default=0.05)
parser.add_argument('-frac', help='frac', type=float, default=0.1)


parser.add_argument('-TD3_noise', help='tau', type=float, default=0.2)
# parser.add_argument('-mut_noise', help='Use a random mutation magnitude', action='store_true')
# parser.add_argument('-verbose_mut', help='Make mutations verbose', action='store_true')
# parser.add_argument('-verbose_crossover', help='Make crossovers verbose', action='store_true')
# # parser.add_argument('-logdir', help='Folder where to save results', type=str, required=True)
# parser.add_argument('-opstat', help='Store statistics for the variation operators', action='store_true')
parser.add_argument('-opstat_freq', help='Frequency (in generations) to store operator statistics', type=int, default=1)
# parser.add_argument('-save_periodic', help='Save actor, critic and memory periodically', action='store_true')
parser.add_argument('-next_save', help='Generation save frequency for save_periodic', type=int, default=200)
parser.add_argument('-K', help='K', type=int, default=5)
parser.add_argument('-OFF_TYPE', help='OFF_TYPE', type=int, default=1)
parser.add_argument('-num_evals', help='num_evals', type=int, default=1)
parser.add_argument('-version', help='version', type=int, default=1)
parser.add_argument('-time_steps', help='time_steps', type=int, default=1)
# parser.add_argument('-test_operators', help='Runs the operator runner to test the operators', action='store_true')
parser.add_argument('-EA_actor_alpha', help='EA_actor_alpha', type=float, default=1.0)
parser.add_argument('-state_alpha', help='state_alpha', type=float, default=1.0)
parser.add_argument('-actor_alpha', help='actor_alpha', type=float, default=1.0)
parser.add_argument('-theta', help='theta', type=float, default=0.5)

# parser.add_argument('-gamma', help='gamma', type=float, default=0.99)


parser.add_argument('-scale', help='scale', type=float, default=1.0)
parser.add_argument('-EA_tau', help='EA_tau', type=float, default=0.3)
parser.add_argument('-Soft_Update', default=1, type=int)
parser.add_argument('-Value_Function', default=1, type=int)
# CEM args
#parser.add_argument('-pop_size', help='pop_size', type=int, default=10)     ### 种群大小
parser.add_argument('-n_grad', default=3, type=int)                         ### 种群中的RL actor个数
parser.add_argument('-sigma_init', default=1e-3, type=float)                ### 初始sigma大小
parser.add_argument('-damp', default=1e-3, type=float)                      ### 噪声大小
parser.add_argument('-damp_limit', default=1e-5, type=float)                ### 噪声衰减因子
parser.add_argument('-elitism', action='store_true')                        ### 保护1st精英
parser.add_argument('-mult_noise', action='store_true')


# In this part, we combine all the arguments from the above two snippets
args = parser.parse_args()
args.batch_size = int(args.num_envs * args.num_steps)
args.minibatch_size = int(args.batch_size // args.num_minibatches)
    # fmt: on
