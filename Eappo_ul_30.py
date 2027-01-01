# docs and experiment results can be found at https://docs.cleanrl.dev/rl-algorithms/ppo/#ppo_ataripy
import random
import time
from Params import args
from model.actor_critic import Agent, PPO, GeneticAgent, Champion
from env_wp_uu.Skip_res_env import Skip_res_environment
from DataLoader import Dataloader
from dataset_info import *
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import copy
from test_funcs.compute_greedy_makespan import greedy_average_makespan
from tqdm import tqdm
from EvoRainbow_core.ES import sepCEM


import json



# def make_env(n_env, adj, fea, resource, variant):
#     all_env = []
#     all_ini_state = []
#     for i in range(n_env):
#         env = Skip_res_environment()
#         ini_state = env.reset(adj, fea, resource, variant)
#         all_env.append(env)
#         all_ini_state.append(ini_state)
#     return all_env, all_ini_state


def make_env(n_env, project_data,variant_data):
    all_env = []
    all_ini_state = []
    for i in range(n_env):
        env = Skip_res_environment(project_data,variant_data)
        ini_state = env.reset()
        all_env.append(env)
        all_ini_state.append(ini_state)
    return all_env, all_ini_state


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


data= time.strftime("%Y-%m-%d-%H-%M", time.localtime())
writer = SummaryWriter(f"runs/{args.use_dataset}_{data}_redistribution")
writer.add_text(
    "hyperparameters",
    "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
)

# TRY NOT TO MODIFY: seeding
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.backends.cudnn.deterministic = args.torch_deterministic

device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

# ini dataset
repeat_times = args.repeat_times
if args.use_dataset == 'res_U1_30':
    dataloader_train = Dataloader(train_set_U1_30, repeat_times=repeat_times)
    dataloader_val = Dataloader(val_set_U1_30)
    dataloader_test = Dataloader(test_set_U1_30)
elif args.use_dataset == 'res_U1_60':
    dataloader_train = Dataloader(train_set_U1_60, repeat_times=repeat_times)
    dataloader_val = Dataloader(val_set_U1_60)
    dataloader_test = Dataloader(test_set_U1_60)
elif args.use_dataset == 'res_U1_90':
    dataloader_train = Dataloader(train_set_U1_90, repeat_times=repeat_times)
    dataloader_val = Dataloader(val_set_U1_90)
    dataloader_test = Dataloader(test_set_U1_90)
elif args.use_dataset == 'res_U1_120':
    dataloader_train = Dataloader(train_set_U1_120, repeat_times=repeat_times)
    dataloader_val = Dataloader(val_set_U1_120)
    dataloader_test = Dataloader(test_set_U1_120)
elif args.use_dataset == 'res_U1_mix':
    dataloader_train = Dataloader(train_set_U1_mix, repeat_times=repeat_times)
    dataloader_val = Dataloader(val_set_U1_mix)
    dataloader_test = Dataloader(test_set_U1_mix)


if args.use_dataset == 'res_B1_30':
    dataloader_train = Dataloader(train_set_B1_30, repeat_times=repeat_times)
    dataloader_val = Dataloader(val_set_B1_30)
    dataloader_test = Dataloader(test_set_B1_30)
elif args.use_dataset == 'res_B1_60':
    dataloader_train = Dataloader(train_set_B1_60, repeat_times=repeat_times)
    dataloader_val = Dataloader(val_set_B1_60)
    dataloader_test = Dataloader(test_set_B1_60)
elif args.use_dataset == 'res_B1_90':
    dataloader_train = Dataloader(train_set_B1_90, repeat_times=repeat_times)
    dataloader_val = Dataloader(val_set_B1_90)
    dataloader_test = Dataloader(test_set_B1_90)
elif args.use_dataset == 'res_B1_120':
    dataloader_train = Dataloader(train_set_B1_120, repeat_times=repeat_times)
    dataloader_val = Dataloader(val_set_B1_120)
    dataloader_test = Dataloader(test_set_B1_120)
elif args.use_dataset == 'res_B1_mix':
    dataloader_train = Dataloader(train_set_B1_mix, repeat_times=repeat_times)
    dataloader_val = Dataloader(val_set_B1_mix)
    dataloader_test = Dataloader(test_set_B1_mix)

if args.use_dataset == 'res_Exp_30':
    dataloader_train = Dataloader(train_set_Exp_30, repeat_times=repeat_times)
    dataloader_val = Dataloader(val_set_Exp_30)
    dataloader_test = Dataloader(test_set_Exp_30)
elif args.use_dataset == 'res_Exp_60':
    dataloader_train = Dataloader(train_set_Exp_60, repeat_times=repeat_times)
    dataloader_val = Dataloader(val_set_Exp_60)
    dataloader_test = Dataloader(test_set_Exp_60)
elif args.use_dataset == 'res_Exp_90':
    dataloader_train = Dataloader(train_set_Exp_90, repeat_times=repeat_times)
    dataloader_val = Dataloader(val_set_Exp_90)
    dataloader_test = Dataloader(test_set_Exp_90)
elif args.use_dataset == 'res_Exp_120':
    dataloader_train = Dataloader(train_set_Exp_120, repeat_times=repeat_times)
    dataloader_val = Dataloader(val_set_Exp_120)
    dataloader_test = Dataloader(test_set_Exp_120)
elif args.use_dataset == 'res_Exp_mix':
    dataloader_train = Dataloader(train_set_Exp_mix, repeat_times=repeat_times)
    dataloader_val = Dataloader(val_set_Exp_mix)
    dataloader_test = Dataloader(test_set_Exp_mix)

project_data,variant_data = dataloader_train.read_instance(0)
envs, all_ini_states = make_env(args.num_envs, project_data, variant_data)


# env setup
with open("./config.json", 'r') as load_f:
    load_dict = json.load(load_f)

env_paras = load_dict["env_paras"]
model_paras = load_dict["model_paras"]
train_paras = load_dict["train_paras"]

model_paras["actor_in_dim"] = model_paras["out_size_ma"] * 3
model_paras["critic_in_dim"] = model_paras["out_size_ma"] * 2


# class EA_optimizer:

#     def __init__(self, args, model_paras,
#                  num_mlp_layers_actor,
#                  hidden_dim_actor,
#                  # actor net MLP attributes:
#                  num_mlp_layers_critic,
#                  hidden_dim_critic,
#                  # actor/critic/feature_extraction shared attribute
#                  device='cuda:0'):
#         self.args = args
#         self.device = device

#         # Init population
#         self.pop = []
#         self.all_actors = []


#         for _ in range(args.pop_size):
#             genetic = GeneticAgent(model_paras, num_mlp_layers_actor, hidden_dim_actor, device=self.device)
#             self.pop.append(genetic)

#         # The champion agent is a copy of the RL actor including the state embedding
#         self.Champion = Champion(model_paras, num_mlp_layers_actor, hidden_dim_actor, device=self.device)
#         self.rl_agent = PPO(model_paras,
#                  num_mlp_layers_actor,
#                  hidden_dim_actor,
#                  # actor net MLP attributes:
#                  num_mlp_layers_critic,
#                  hidden_dim_critic,
#                  # actor/critic/feature_extraction shared attribute
#                  lr=3e-4,
#                  weight_decay=0,
#                  device=self.device)


#         ### CEM (a smple operator that work as an evolution policy )
#         self.CEM = sepCEM(self.pop[0].get_size(), scale= args.scale, mu_init=self.pop[0].get_params(),
#                           sigma_init=args.sigma_init, damp=args.damp,
#                           damp_limit=args.damp_limit,
#                           pop_size=args.pop_size, antithetic=not args.pop_size % 2, parents=args.pop_size // 2,
#                           elitism=args.elitism)


#         ### avarage agent
#         self.muagent = GeneticAgent(model_paras, num_mlp_layers_actor, hidden_dim_actor, device=self.device)

#         # Population novelty (leave for further improvement)
#         self.old_fitness = None
#         self.previous_eval = 0

#         self.RL2EA = False
#         self.rl_index = None

#         self.rl2eo = 0
#         self.ev2rl = 0

#         self.previous_pop_info = None
#         self.current_pop_info = None


#     # This function can be used for the shared mode as the state embedding is shared with the RL feature extraction
#     def evo_evaluate(self, agent: GeneticAgent or PPO, feature_extract, data_input, EA):
#         # Evaluate the agent on the test environment
#         val_makespan, val_reward, val_objection = greedy_average_makespan(agent, data_input, feature_extract, EA)

#         return val_makespan, val_reward, val_objection

#     def rl_to_evo(self, rl_agent: PPO, evo_net: GeneticAgent):
#         for target_param, param in zip(evo_net.actor.parameters(), rl_agent.actor.parameters()):
#             target_param.data.copy_(param.data)

#         for target_param, param in zip(evo_net.feature_extract.parameters(), rl_agent.feature_extract.parameters()):
#             target_param.data.copy_(param.data)

#     def evo_to_rl(self, rl_agent: PPO, evo_net: GeneticAgent):
#         for target_param, param in zip(rl_agent.actor.parameters(),evo_net.actor.parameters()):
#             target_param.data.copy_(param.data)

#         for target_param, param in zip(rl_agent.feature_extract.parameters(),evo_net.feature_extract.parameters()):
#             target_param.data.copy_(param.data)

#     def evo_train(self):
#         # ========================== EVOLUTION  ==========================
#         # Evaluate genomes/individual
#         fake_rewards = np.zeros(len(self.pop))
#         fake_makespan = np.zeros(len(self.pop))
#         fake_objective = np.zeros(len(self.pop))


#         es_params = self.CEM.ask(self.args.pop_size)

#         if not self.RL2EA:
#             for i in range(self.args.pop_size):
#                 self.pop[i].set_params(es_params[i])
#         else:
#             for i in range(self.args.pop_size):
#                 if i != self.rl_index:
#                     self.pop[i].set_params(es_params[i])
#                 else:
#                     es_params[i] = self.pop[i].get_params()

#         self.RL2EA = False

#         if self.args.EA:
#             for i, net in enumerate(self.pop):
#                     makespan, reward, objective = self.evo_evaluate(net, self.pop[i].feature_extract, dataloader_train, EA=True)
#                     fake_rewards[i] += reward
#                     fake_makespan[i] += makespan
#                     fake_objective[i] += objective
#             all_fitness = fake_rewards
#         else:
#             all_fitness = np.zeros(len(self.pop))

#         # CEM update
#         self.CEM.tell(es_params, all_fitness)

#         # all_fitness = 0.8 * rankdata(rewards) + 0.2 * rankdata(errors)


#         # Validation test for NeuroEvolution champion
#         best_train_fitness = np.max(all_fitness)
#         best_train_objection = np.max(fake_objective)
#         best_train_makespan = np.max(fake_makespan)
#         champion = self.pop[np.argmax(all_fitness)]

#         if self.rl_index is not None:
#             best_index = np.argmax(all_fitness)
#             print("best index ", best_index, np.max(all_fitness), " RL index ", self.rl_index, all_fitness[self.rl_index])
#             if best_index != self.rl_index and self.args.Soft_Update == 1 and self.args.EA_tau > 0.0:
#                 # perform soft update
#                 for param, target_param in zip(self.pop[best_index].actor.parameters(),
#                                                self.rl_agent.actor.parameters()):
#                     target_param.data.copy_(self.args.EA_tau * param.data + (1 - self.args.EA_tau) * target_param.data)

#                 for param, target_param in zip(self.pop[best_index].feature_extract.parameters(), self.rl_agent.feature_extract.parameters()):
#                     target_param.data.copy_(self.args.EA_tau * param.data + (1 - self.args.EA_tau) * target_param.data)
#                 print('Sync from Population --> RL')
#                 self.ev2rl += 1


#         # test_score = 0
#         # if self.args.EA:
#         #     for eval in range(3):
#         #         makespan, reward, objective = self.evo_evaluate(champion, champion.feature_extract, EA=True)
#         #         test_score += reward
#         # test_score /= 3.0

#         ### CEM mean actor
#         # mu_score = 0
#         # # print(f"self.CEM.mu:{self.CEM.mu}")
#         # self.muagent.set_params(self.CEM.mu)
#         # if self.args.EA :
#         #     for eval in range(3):
#         #         makespan, reward, objective = self.evo_evaluate(self.muagent, self.muagent.feature_extract, EA=True)
#         #         mu_score += reward
#         # mu_score /= 3.0


#         self.old_fitness = all_fitness
#         # -------------------------- Collect statistics --------------------------


#         return {
#             # 'previous_info': self.previous_pop_info,  # the previous population info
#             # 'current_info': self.current_pop_info,    # the current population info including the mean, max, min rewards
#             'best_train_fitness': best_train_fitness, # the best fitness of the current population
#             'best_train_objection': best_train_objection,
#             'best_train_makespan': best_train_makespan,
#             # 'test_score': test_score,                 # the score of the champion on the test set
#             # 'mu_score': mu_score,                     # illustrate the mean performance of the distribution
#             # 'elite_index': elite_index,
#             # 'RL_reward': testr,                       # the rl's performance on the test set
#             'before_rewards': all_fitness,            # the rewards of the current population
#             'eo2rl': self.ev2rl,                      # the number of times the evolution policy sync to the rl policy
#             'rl2eo': self.rl2eo,                      # the number of times the rl policy sync to the evolution policy
#             'champion': champion                    # the champion of the current population
#         }

# ea_optimizer = EA_optimizer(args, model_paras,  num_mlp_layers_actor=3, hidden_dim_actor=32,
#         num_mlp_layers_critic=3, hidden_dim_critic=32, device='cuda:0')



class EA_optimizer:

    def __init__(self, args, model_paras,
                 num_mlp_layers_actor,
                 hidden_dim_actor,
                 # actor net MLP attributes:
                 num_mlp_layers_critic,
                 hidden_dim_critic,
                 # actor/critic/feature_extraction shared attribute
                 device='cuda:0'):
        self.args = args
        self.device = device

        # Init population
        self.pop = []
        self.all_actors = []


        for _ in range(args.pop_size):
            genetic = GeneticAgent(model_paras, num_mlp_layers_actor, hidden_dim_actor, device=self.device)
            self.pop.append(genetic)

        # The champion agent is a copy of the RL actor including the state embedding
        self.Champion = Champion(model_paras, num_mlp_layers_actor, hidden_dim_actor, device=self.device)
        self.rl_agent = PPO(model_paras,
                 num_mlp_layers_actor,
                 hidden_dim_actor,
                 # actor net MLP attributes:
                 num_mlp_layers_critic,
                 hidden_dim_critic,
                 # actor/critic/feature_extraction shared attribute
                 lr=3e-4,
                 weight_decay=0,
                 device=self.device)


        ### CEM (a smple operator that work as an evolution policy )
        self.CEM = sepCEM(self.pop[0].get_size(), scale= args.scale, mu_init=self.pop[0].get_params(),
                          sigma_init=args.sigma_init, damp=args.damp,
                          damp_limit=args.damp_limit,
                          pop_size=args.pop_size, antithetic=not args.pop_size % 2, parents=args.pop_size // 2,
                          elitism=args.elitism)


        ### avarage agent
        self.muagent = GeneticAgent(model_paras, num_mlp_layers_actor, hidden_dim_actor, device=self.device)

        # Population novelty (leave for further improvement)
        self.old_fitness = None
        self.previous_eval = 0

        self.RL2EA = False
        self.rl_index = None

        self.rl2eo = 0
        self.ev2rl = 0

        self.previous_pop_info = None
        self.current_pop_info = None


    # This function can be used for the shared mode as the state embedding is shared with the RL feature extraction
    def evo_evaluate(self, agent: GeneticAgent or PPO, feature_extract, data_input, EA):
        # Evaluate the agent on the test environment
        val_makespan, val_reward, val_objection = greedy_average_makespan(agent, data_input, feature_extract, EA)

        return val_makespan, val_reward, val_objection

    def rl_to_evo(self, rl_agent: PPO, evo_net: GeneticAgent):
        for target_param, param in zip(evo_net.actor.parameters(), rl_agent.actor.parameters()):
            target_param.data.copy_(param.data)

        for target_param, param in zip(evo_net.feature_extract.parameters(), rl_agent.feature_extract.parameters()):
            target_param.data.copy_(param.data)

    def evo_to_rl(self, rl_agent: PPO, evo_net: GeneticAgent):
        for target_param, param in zip(rl_agent.actor.parameters(),evo_net.actor.parameters()):
            target_param.data.copy_(param.data)

        for target_param, param in zip(rl_agent.feature_extract.parameters(),evo_net.feature_extract.parameters()):
            target_param.data.copy_(param.data)

    def evo_train(self):
        # ========================== EVOLUTION  ==========================
        # Evaluate genomes/individual
        fake_rewards = np.zeros(len(self.pop))
        fake_makespan = np.zeros(len(self.pop))
        fake_objective = np.zeros(len(self.pop))


        es_params = self.CEM.ask(self.args.pop_size)

        if not self.RL2EA:
            for i in range(self.args.pop_size):
                self.pop[i].set_params(es_params[i])
        else:
            for i in range(self.args.pop_size):
                if i != self.rl_index:
                    self.pop[i].set_params(es_params[i])
                else:
                    es_params[i] = self.pop[i].get_params()

        self.RL2EA = False

        if self.args.EA:
            for i, net in enumerate(self.pop):
                    makespan, reward, objective = self.evo_evaluate(net, self.pop[i].feature_extract, dataloader_train, EA=True)
                    fake_rewards[i] += reward
                    fake_makespan[i] += makespan
                    fake_objective[i] += objective
            all_fitness = fake_rewards
        else:
            all_fitness = np.zeros(len(self.pop))

        # CEM update
        self.CEM.tell(es_params, all_fitness)

        # all_fitness = 0.8 * rankdata(rewards) + 0.2 * rankdata(errors)


        # Validation test for NeuroEvolution champion
        best_train_fitness = np.max(all_fitness)
        best_train_objection = np.max(fake_objective)
        best_train_makespan = np.max(fake_makespan)
        champion = self.pop[np.argmax(all_fitness)]

        if self.rl_index is not None:
            best_index = np.argmax(all_fitness)
            print("best index ", best_index, np.max(all_fitness), " RL index ", self.rl_index, all_fitness[self.rl_index])
            if best_index != self.rl_index and self.args.Soft_Update == 1 and self.args.EA_tau > 0.0:
                # perform soft update
                for param, target_param in zip(self.pop[best_index].actor.parameters(),
                                               self.rl_agent.actor.parameters()):
                    target_param.data.copy_(self.args.EA_tau * param.data + (1 - self.args.EA_tau) * target_param.data)
        
                for param, target_param in zip(self.pop[best_index].feature_extract.parameters(), self.rl_agent.feature_extract.parameters()):
                    target_param.data.copy_(self.args.EA_tau * param.data + (1 - self.args.EA_tau) * target_param.data)
                print('Sync from Population --> RL')
                self.ev2rl += 1


        # test_score = 0
        # if self.args.EA:
        #     for eval in range(3):
        #         makespan, reward, objective = self.evo_evaluate(champion, champion.feature_extract, EA=True)
        #         test_score += reward
        # test_score /= 3.0

        ### CEM mean actor
        # mu_score = 0
        # # print(f"self.CEM.mu:{self.CEM.mu}")
        # self.muagent.set_params(self.CEM.mu)
        # if self.args.EA :
        #     for eval in range(3):
        #         makespan, reward, objective = self.evo_evaluate(self.muagent, self.muagent.feature_extract, EA=True)
        #         mu_score += reward
        # mu_score /= 3.0


        self.old_fitness = all_fitness
        # -------------------------- Collect statistics --------------------------


        return {
            # 'previous_info': self.previous_pop_info,  # the previous population info
            # 'current_info': self.current_pop_info,    # the current population info including the mean, max, min rewards
            'best_train_fitness': best_train_fitness, # the best fitness of the current population
            'best_train_objection': best_train_objection,
            'best_train_makespan': best_train_makespan,
            # 'test_score': test_score,                 # the score of the champion on the test set
            # 'mu_score': mu_score,                     # illustrate the mean performance of the distribution
            # 'elite_index': elite_index,
            # 'RL_reward': testr,                       # the rl's performance on the test set
            'before_rewards': all_fitness,            # the rewards of the current population
            'eo2rl': self.ev2rl,                      # the number of times the evolution policy sync to the rl policy
            'rl2eo': self.rl2eo,                      # the number of times the rl policy sync to the evolution policy
            'champion': champion                    # the champion of the current population
        }

ea_optimizer = EA_optimizer(args, model_paras,  num_mlp_layers_actor=3, hidden_dim_actor=32,
        num_mlp_layers_critic=3, hidden_dim_critic=32, device='cuda:0')


# agent = Agent(model_paras,
#         num_mlp_layers_actor=2, hidden_dim_actor=32,
#         num_mlp_layers_critic=3, hidden_dim_critic=32,
#         device='cuda:0').to(device)

# 读取模型
# agent.load_state_dict(torch.load('saves/model.pt'))
# optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

# ALGO Logic: Storage setup
# data shape info

# use list to storage state
obs = [[0 for j in range(args.num_envs)] for i in range(args.num_steps)]
actions = torch.zeros((args.num_steps, args.num_envs), dtype=torch.int64).to(device)
logprobs = torch.zeros((args.num_steps, args.num_envs)).to(device)
rewards = torch.zeros((args.num_steps, args.num_envs)).to(device)
dones = torch.zeros((args.num_steps, args.num_envs)).to(device)
values = torch.zeros((args.num_steps, args.num_envs)).to(device)


# TRY NOT TO MODIFY: start the game
# modified obs
global_step = 0
start_time = time.time()

all_next_obs = copy.deepcopy(all_ini_states)
next_done = torch.zeros(args.num_envs).to(device)
num_updates = args.total_timesteps // args.batch_size


print("The experiment will be conducted on the following dataset: ", args.use_dataset, " with ", args.num_envs, " environments.")
print("The total timestep is: ", args.total_timesteps)
print("The batch size is: ", args.batch_size)
print("The num_updates is: ", num_updates)


print('============================== start training! ==============================')

best_objection = 1000000

data=None
best_model = None

# In this test, test the hard update for the policy learning (decreasing the gradient update step size to make the policy learning stable)

if __name__ == '__main__':
    for update in tqdm(range(1, num_updates + 1)):
        model_path = f"para_model/{args.use_dataset}_{update}_cem"
        if update < 150:
            data = ea_optimizer.evo_train()
            replace_index = np.argmin(ea_optimizer.old_fitness)
            ea_optimizer.rl_to_evo(ea_optimizer.rl_agent, ea_optimizer.pop[replace_index])
            ea_optimizer.RL2EA = True
            ea_optimizer.rl_index = replace_index
            # self.evolver.rl_policy = replace_index
            print('Sync from RL --> Nevo')
            ea_optimizer.rl2eo += 1
            if update >=145:
                best_model = data['champion']
                torch.save(best_model.state_dict(), model_path)
        else:
            if update>=150 and update % 20 == 0:
                data = ea_optimizer.evo_train()
                replace_index = np.argmin(ea_optimizer.old_fitness)
                ea_optimizer.rl_to_evo(ea_optimizer.rl_agent, ea_optimizer.pop[replace_index])
                ea_optimizer.RL2EA = True
                ea_optimizer.rl_index = replace_index
                # self.evolver.rl_policy = replace_index
                print('Sync from RL --> Nevo')
                ea_optimizer.rl2eo += 1

            # Annealing the rate if instructed to do so.
            if args.anneal_lr:
                frac = 1.0 - (update + 3000) / num_updates
                lrnow = frac * args.learning_rate
                ea_optimizer.rl_agent.optimizer.param_groups[0]["lr"] = lrnow
            for step in range(0, args.num_steps):
                global_step += 1 * args.num_envs
                # attention storage method of obs!
                obs[step] = copy.deepcopy(all_next_obs)
                dones[step] = copy.deepcopy(next_done)

                # ALGO LOGIC: action logic
                with torch.no_grad():
                    # multi env
                    for env_idx in range(args.num_envs):
                        action, logprob, _, value = ea_optimizer.rl_agent.get_action_and_value(all_next_obs[env_idx])
                        values[step][env_idx] = value.flatten()
                        actions[step][env_idx] = action
                        logprobs[step][env_idx] = logprob

                # TRY NOT TO MODIFY: execute program and log data.
                all_next_obs = []
                next_done = []

                for env_idx in range(args.num_envs):
                    a = copy.deepcopy(actions[step][env_idx].cpu().numpy())
                    next_obs, reward, done = envs[env_idx].step(a)
                    if done == 1:
                        project_data_temp, variant_data = dataloader_train.next_instance()
                        envs[env_idx]= Skip_res_environment(project_data_temp, variant_data)
                        next_obs = envs[env_idx].reset()

                    all_next_obs.append(next_obs)
                    rewards[step][env_idx] = torch.tensor(reward).to(device).view(-1)
                    next_done.append(done)
                next_done = torch.tensor(next_done).to(device)
            # bootstrap value if not done
            # ************************************************
            with torch.no_grad():
                all_next_values = []
                for env_idx in range(args.num_envs):
                    next_value = ea_optimizer.rl_agent.get_value(all_next_obs[env_idx])
                    all_next_values.append(next_value)
                all_next_values = torch.tensor(all_next_values).to(device)

                advantages = torch.zeros_like(rewards).to(device)
                lastgaelam = 0
                for t in reversed(range(args.num_steps)):
                    if t == args.num_steps - 1:
                        nextnonterminal = 1.0 - next_done
                        nextvalues = all_next_values
                    else:
                        nextnonterminal = 1.0 - dones[t + 1]
                        nextvalues = values[t + 1]
                    delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                    advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
                returns = advantages + values
            # flatten the batch
            b_obs = []
            for row_idx in range(len(obs)):
                for col_idx in range(len(obs[0])):
                    b_obs.append(obs[row_idx][col_idx])

            b_logprobs = logprobs.reshape(-1)
            b_actions = actions.reshape(-1)
            b_advantages = advantages.reshape(-1)
            b_returns = returns.reshape(-1)
            b_values = values.reshape(-1)

            # Optimizing the policy and value network
            ea_optimizer.rl_agent.train_rl(args, b_obs, b_actions, b_logprobs, b_returns, b_advantages, b_values)

        # save model and test
        if update==1 or (update<150 and update % 20 ==0) or update % 150 == 0:

            # Test thee trained model
            train_makespan,train_reward,train_objection = greedy_average_makespan(ea_optimizer.rl_agent, dataloader_train, ea_optimizer.rl_agent.feature_extract, EA=False)
            val_makespan,val_reward,val_objection = greedy_average_makespan(ea_optimizer.rl_agent, dataloader_val, ea_optimizer.rl_agent.feature_extract, EA=False)

            # if val_objection < best_objection:
            #     best_objection = val_objection
            #     print('saved')
            #     # save_model_name = 'saves/' + args.use_dataset + str(update) + '_'+\
            #     #                 str(args.gnn_layer)+ str(args.fea_extract_layer)+str(time.time()) +'.pt'
            #     save_model_name = 'saves/' + args.use_dataset + '_'+ str(time.time()) +'.pt'
            #     torch.save(ea_optimizer.rl_agent, save_model_name)

            writer.add_scalar("losses/train_average_makespan", train_makespan, update)
            writer.add_scalar("losses/val_average_makespan", val_makespan, update)
            writer.add_scalar("losses/train_average_reward", train_reward, update)
            writer.add_scalar("losses/val_average_reward", val_reward, update)
            writer.add_scalar("losses/train_average_objection", train_objection, update)
            writer.add_scalar("losses/val_average_objection", val_objection, update)


            #         return {
            #             'previous_info': self.previous_pop_info,  # the previous population info
            #             'current_info': self.current_pop_info,    # the current population info including the mean, max, min rewards
            #             'best_train_fitness': best_train_fitness, # the best fitness of the current population
            #             'test_score': test_score,                 # the score of the champion on the test set
            #             'mu_score': mu_score,                     # illustrate the mean performance of the distribution
            #             # 'elite_index': elite_index,
            #             'RL_reward': testr,                       # the rl's performance on the test set
            #             'before_rewards': all_fitness,            # the rewards of the current population
            #             'eo2rl': self.ev2rl,                      # the number of times the evolution policy sync to the rl policy
            #             'rl2eo': self.rl2eo,                      # the number of times the rl policy sync to the evolution policy
            #         }
            # Update the information from the population

            # writer.add_scalar("losses/population_best_fitness", data['best_train_fitness'], update)
            # writer.add_scalar("losses/population_champion_fitness", data['test_score'], update)
            # writer.add_scalar("losses/population_average_fitness", data['mu_score'], update)
            # writer.add_scalar("losses/rl_fitness", data['RL_reward'], update)
            # writer.add_scalar("losses/rl2eo", data['rl2eo'], update)
            # writer.add_scalar("losses/eo2rl", data['eo2rl'], update)


        # y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        # var_y = np.var(y_true)
        # explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        print("SPS:", int(global_step / (time.time() - start_time)))
        writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)

    writer.close()
