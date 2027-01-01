import numpy as np
import random
import time
from Params import args
from model.actor_critic import Agent
# from RL_RCPSP.env_wp_uu.normal_env import Normal_environment
from env_wp_uu.Skip_res_env import Skip_res_environment
import numpy as np
import torch
import copy


device = torch.device('cuda:0')
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.backends.cudnn.deterministic = args.torch_deterministic

def greedy_average_makespan(agent, dataloader, feature_extract, EA):
    dataloader_for_test = copy.deepcopy(dataloader)
    dataloader_for_test.repeat_times = 1
    # if normal_env == True:
    #     env = Normal_environment()
    # else:
    #     env = Skip_environment()

    # project_data = dataloader.read_instance(0)
    # env=Normal_environment(project_data)
    agent = agent

    all_data_store = []
    all_reward_store = []
    all_objective_store = []

    all_wp_number = []


    for instance_idx in range(dataloader.num_instances):
        print("instance_idx:", instance_idx)
        if EA and len(all_data_store) > 0 and random.uniform(0, 1) > 1:
            continue
        # if not EA and len(all_data_store) > 0 and random.uniform(0, 1) > 0.2:
        #     continue
        project_data, variant_data = dataloader.read_instance(instance_idx)
        env=Skip_res_environment(project_data, variant_data)
        state = env.reset()
        for step in range(100000):
            action = agent.get_action(state, feature_extract, greedy_test=True)
            state, reward, done = env.step(torch.tensor(action).cpu().numpy())
            if done == 1:
                break

        all_wp_number.append(len(env.executor.jobdag.adj_mat)-len(env.executor.merged_nodes))

        all_data_store.append(int(env.executor.walltime))
        all_reward_store.append(env.global_reward)
        all_objective_store.append(env.global_objection)
    # end_time = time.time()

    average_makespan = sum(all_data_store) / len(all_data_store)
    average_reward = sum(all_reward_store) / len(all_reward_store)
    average_objective = sum(all_objective_store) / len(all_objective_store)
    average_wp_number = sum(all_wp_number) / len(all_wp_number) if all_wp_number else 0
    return average_makespan, average_reward, average_objective, average_wp_number




