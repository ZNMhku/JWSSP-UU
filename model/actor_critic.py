import torch.nn as nn
from model.mlp import MLPActor
from model.mlp import MLPCritic
import torch.nn.functional as F
from model.graphcnn import GraphGNN
from torch.distributions.categorical import Categorical
import torch
import numpy as np

import torch
import numpy as np
import torch.optim as optim
from copy import deepcopy


class Agent(nn.Module):
    def __init__(self, model_paras,
                 # actor net MLP attributes:
                 num_mlp_layers_actor,
                 hidden_dim_actor,
                 # actor net MLP attributes:
                 num_mlp_layers_critic,
                 hidden_dim_critic,
                 # actor/critic/feature_extraction shared attribute
                 device):
        super(Agent, self).__init__()

        # The modified version of the node and resource embedding
        self.device = device
        self.actor_in_size = model_paras['actor_in_dim']
        self.critic_in_size = model_paras['critic_in_dim']


        self.feature_extract = GraphGNN(model_paras).to(device)
        self.actor = MLPActor(num_mlp_layers_actor, self.actor_in_size, hidden_dim_actor, 1).to(device)
        self.critic = MLPCritic(num_mlp_layers_critic, self.critic_in_size, hidden_dim_critic, 1).to(device)


    def feature_normalize(self, data):
        return (data - torch.mean(data)) / ((data.std() + 1e-5))

    '''
        raw_opes: shape: [num_ndoes, in_size_ope]
        raw_mas: shape: [num_nodes, in_size_ma]
        proc_time: shape: [max(num_opes), num_mas]
    '''
    def get_normalized(self, raw_opes, raw_mas, proc_time):
        '''
        :param raw_opes: Raw feature vectors of operation nodes
        :param raw_mas: Raw feature vectors of machines nodes
        :param proc_time: Processing time
        :param nums_opes: The number of operations for each instance
        :return: Normalized feats, including operations, machines and edges
        '''

        raw_mas_temp = raw_mas.unsqueeze(-1)

        mean_opes = torch.mean(raw_opes, dim=-2, keepdim=True)  # shape: [len(batch_idxes), 1, in_size_ope]
        mean_mas = torch.mean(raw_mas_temp, dim=-2, keepdim=True)  # shape: [len(batch_idxes), 1, in_size_ma]
        std_opes = torch.std(raw_opes, dim=-2, keepdim=True)  # shape: [len(batch_idxes), 1, in_size_ope]
        std_mas = torch.std(raw_mas_temp, dim=-2, keepdim=True)  # shape: [len(batch_idxes), 1, in_size_ma]

        proc_time_norm = self.feature_normalize(proc_time)  # shape: [len(batch_idxes), num_opes, num_mas]
        normal_opes = (raw_opes - mean_opes) / (std_opes + 1e-5)  # shape: [len(batch_idxes), num_opes, in_size_ope]
        normal_mas = (raw_mas_temp - mean_mas) / (std_mas + 1e-5)  # shape: [len(batch_idxes), num_mas, in_size_ma]
        normal_mas = normal_mas.squeeze(-1)

        return normal_opes, normal_mas, proc_time_norm


    def get_value(self, state):

        adj= torch.FloatTensor(state[0]).to(self.device)
        x = torch.FloatTensor(state[1]).to(self.device)
        resource = torch.cat((torch.FloatTensor(state[2]), torch.FloatTensor(state[3])), dim=0).to(self.device)
        proc_time = torch.FloatTensor(state[1][:, 0]).unsqueeze(-1).to(self.device)

        x_temp, resource_temp, proc_time_temp = self.get_normalized(x, resource, proc_time)
        feats=(x_temp, resource_temp, proc_time_temp)

        # num_nodes = adj.shape[0]
        # resource_adj = torch.FloatTensor(np.ones(num_nodes)).unsqueeze(-1).to(self.device)

        inactive_connection = torch.LongTensor(state[6]).to(self.device)
        num_nodes = adj.shape[0]
        resource_adj = torch.FloatTensor(np.ones(num_nodes)).unsqueeze(-1).to(self.device)
        resource_adj[inactive_connection, :] = 0

        wp_matrix = torch.FloatTensor(state[7]).to(self.device)

        graph_pool = torch.full(size=[1, num_nodes], fill_value=1 / num_nodes, dtype=torch.float32, device=self.device)

        wp_embedding, resource_embedding, g_pool = self.feature_extract(feats=feats,
                                                 node_adj=adj,
                                                 resource_adj=resource_adj,
                                                 graph_pool=graph_pool,
                                                 wp_matrix=wp_matrix)

        h_pooled_concat_reource = torch.cat((g_pool, resource_embedding), dim=-1)
        value = self.critic(h_pooled_concat_reource)
        return value


    def get_action_and_value(self,
                state,
                action_dist = None,
                greedy_test = False
                ):

        # This is the new part of the state transfer
        adj= torch.FloatTensor(state[0]).to(self.device)
        x = torch.FloatTensor(state[1]).to(self.device)
        resource = torch.cat((torch.FloatTensor(state[2]), torch.FloatTensor(state[3])), dim=0).to(self.device)
        proc_time = torch.FloatTensor(state[1][:, 0]).unsqueeze(-1).to(self.device)

        x_temp, resource_temp, proc_time_temp = self.get_normalized(x, resource, proc_time)
        feats=(x_temp, resource_temp, proc_time_temp)
        # feats=(x, resource, proc_time)


        # num_nodes = adj.shape[0]
        # resource_adj = torch.FloatTensor(np.ones(num_nodes)).unsqueeze(-1).to(self.device)

        inactive_connection = torch.LongTensor(state[6]).to(self.device)
        num_nodes = adj.shape[0]
        resource_adj = torch.FloatTensor(np.ones(num_nodes)).unsqueeze(-1).to(self.device)
        resource_adj[inactive_connection, :] = 0

        wp_matrix = torch.FloatTensor(state[7]).to(self.device)

        graph_pool = torch.full(size=[1, num_nodes], fill_value=1 / num_nodes, dtype=torch.float32, device=self.device)


        wp_embedding, resource_embedding, g_pool = self.feature_extract(feats=feats,
                                                 node_adj=adj,
                                                 resource_adj=resource_adj,
                                                 graph_pool=graph_pool,
                                                 wp_matrix=wp_matrix)



        # The runnable nodes should be modified to the new state as the new state representation
        runable_nodes = torch.LongTensor(state[5]).to(self.device)
        runable_schedule = torch.LongTensor(state[4]).to(self.device)

        runable_nodes_idx = torch.nonzero(runable_schedule).squeeze(-1)
        runable_nodes_idx_wp = torch.nonzero(runable_nodes[0]).squeeze(-1)



        action_dict=[]

        for i in range(len(runable_nodes_idx)):
            action_dict.append((-1, runable_nodes_idx[i].item()))

        # runable_nodes_features = h_nodes[runable_nodes_idx]
        runable_nodes_features = torch.index_select(wp_embedding, 0, runable_nodes_idx)
        resource_embedding_repeated = resource_embedding.repeat(len(runable_nodes_idx), 1)
        wp_embedding_repeated = torch.zeros(resource_embedding_repeated.shape, device=self.device)
        concateFea = torch.cat((resource_embedding_repeated, runable_nodes_features, wp_embedding_repeated), dim=-1)


        runable_nodes_features_wp = torch.index_select(wp_embedding, 0, runable_nodes_idx_wp)

        temp_action_set = []

        for i in range(len(runable_nodes)-1):
            index = torch.nonzero(runable_nodes[i+1]).squeeze(-1)
            for j in range(len(index)):
                if index[j] in temp_action_set:
                    continue
                else:
                    concateFea = torch.cat((concateFea, torch.cat((resource_embedding, runable_nodes_features_wp[i].unsqueeze(0), wp_embedding[index[j]].unsqueeze(0)), dim=-1)), dim=0)
                    action_dict.append((runable_nodes_idx_wp[i].item(), index[j].item()))
            temp_action_set.append(runable_nodes_idx_wp[i])


        candidate_scores = self.actor(concateFea)
        pi = F.softmax(candidate_scores, dim=0)
        h_pooled_concat_resource = torch.cat((g_pool, resource_embedding), dim=-1)
        value = self.critic(h_pooled_concat_resource)

        pi = torch.squeeze(pi, dim=1)
        probs = Categorical(pi)


        # print("probs: ", probs)
        if action_dist is None and greedy_test is False:
            sample_idx = probs.sample()
            action = action_dict[sample_idx]

            dict_action = {}
            if action[0] == -1:
                dict_action['resource'] = True
                dict_action['task_active'] = action[1]
                dict_action['task_passive'] = -1
                action_dist = action[1]
            else:
                dict_action['resource'] = False
                dict_action['task_active'] = action[0]
                dict_action['task_passive'] = action[1]
                action_dist = num_nodes + action[0]*num_nodes + action[1]

            # the log_prob is needed
            log_prob = probs.log_prob(sample_idx)



        if action_dist is None and greedy_test is True:
            _, sample_idx = pi.squeeze().max(0)
            action = action_dict[sample_idx]
            dict_action = {}

            if action[0] == -1:
                dict_action['resource'] = True
                dict_action['task_active'] = action[1]
                dict_action['task_passive'] = -1
                action_dist = action[1]
            else:
                dict_action['resource'] = False
                dict_action['task_active'] = action[0]
                dict_action['task_passive'] = action[1]
                action_dist = num_nodes + action[0]*num_nodes + action[1]
            log_prob = False
        else:
            if action_dist < num_nodes:
                action = (-1, action_dist)
            else:
                task_active = (action_dist - num_nodes) // num_nodes
                task_passive = (action_dist - num_nodes) % num_nodes
                action = (task_active, task_passive)


            action_idx = torch.tensor([i for i, a in enumerate(action_dict) if a == action], device=probs.logits.device)
            if action_idx.numel() > 0:
                log_prob = probs.log_prob(action_idx[0])
            else:
                raise ValueError("Action not found in action_dict")
        return action_dist, log_prob, probs.entropy(), value

class PPO(nn.Module):
    def __init__(self, model_paras,
                 # actor net MLP attributes:
                 num_mlp_layers_actor,
                 hidden_dim_actor,
                 # actor net MLP attributes:
                 num_mlp_layers_critic,
                 hidden_dim_critic,
                 # actor/critic/feature_extraction shared attribute
                 lr=3e-4,
                 weight_decay=0,
                 device=None):
        super(PPO, self).__init__()

        # The modified version of the node and resource embedding
        self.device = device
        self.actor_in_size = model_paras['actor_in_dim']
        self.critic_in_size = model_paras['critic_in_dim']
        self.feature_extract = GraphGNN(model_paras).to(device)
        self.actor = MLPActor(num_mlp_layers_actor, self.actor_in_size, hidden_dim_actor, 1).to(device)
        self.critic = MLPCritic(num_mlp_layers_critic, self.critic_in_size, hidden_dim_critic, 1).to(device)
        self.optimizer = optim.Adam(self.parameters(), lr=lr, weight_decay=weight_decay)

    def feature_normalize(self, data):
        return (data - torch.mean(data)) / ((data.std() + 1e-5))

    '''
        raw_opes: shape: [num_ndoes, in_size_ope]
        raw_mas: shape: [num_nodes, in_size_ma]
        proc_time: shape: [max(num_opes), num_mas]
    '''
    def get_normalized(self, raw_opes, raw_mas, proc_time):
        '''
        :param raw_opes: Raw feature vectors of operation nodes
        :param raw_mas: Raw feature vectors of machines nodes
        :param proc_time: Processing time
        :param nums_opes: The number of operations for each instance
        :return: Normalized feats, including operations, machines and edges
        '''

        raw_mas_temp = raw_mas.unsqueeze(-1)

        mean_opes = torch.mean(raw_opes, dim=-2, keepdim=True)  # shape: [len(batch_idxes), 1, in_size_ope]
        mean_mas = torch.mean(raw_mas_temp, dim=-2, keepdim=True)  # shape: [len(batch_idxes), 1, in_size_ma]
        std_opes = torch.std(raw_opes, dim=-2, keepdim=True)  # shape: [len(batch_idxes), 1, in_size_ope]
        std_mas = torch.std(raw_mas_temp, dim=-2, keepdim=True)  # shape: [len(batch_idxes), 1, in_size_ma]

        proc_time_norm = self.feature_normalize(proc_time)  # shape: [len(batch_idxes), num_opes, num_mas]
        normal_opes = (raw_opes - mean_opes) / (std_opes + 1e-5)  # shape: [len(batch_idxes), num_opes, in_size_ope]
        normal_mas = (raw_mas_temp - mean_mas) / (std_mas + 1e-5)  # shape: [len(batch_idxes), num_mas, in_size_ma]
        normal_mas = normal_mas.squeeze(-1)

        return normal_opes, normal_mas, proc_time_norm

    def get_value(self, state):

        adj= torch.FloatTensor(state[0]).to(self.device)
        x = torch.FloatTensor(state[1]).to(self.device)
        resource = torch.cat((torch.FloatTensor(state[2]), torch.FloatTensor(state[3])), dim=0).to(self.device)
        proc_time = torch.FloatTensor(state[1][:, 0]).unsqueeze(-1).to(self.device)

        x_temp, resource_temp, proc_time_temp = self.get_normalized(x, resource, proc_time)
        feats=(x_temp, resource_temp, proc_time_temp)

        # num_nodes = adj.shape[0]
        # resource_adj = torch.FloatTensor(np.ones(num_nodes)).unsqueeze(-1).to(self.device)

        inactive_connection = torch.LongTensor(state[6]).to(self.device)
        num_nodes = adj.shape[0]
        resource_adj = torch.FloatTensor(np.ones(num_nodes)).unsqueeze(-1).to(self.device)
        resource_adj[inactive_connection, :] = 0

        wp_matrix = torch.FloatTensor(state[7]).to(self.device)

        graph_pool = torch.full(size=[1, num_nodes], fill_value=1 / num_nodes, dtype=torch.float32, device=self.device)

        wp_embedding, resource_embedding, g_pool = self.feature_extract(feats=feats,
                                                 node_adj=adj,
                                                 resource_adj=resource_adj,
                                                 graph_pool=graph_pool,
                                                 wp_matrix=wp_matrix)

        h_pooled_concat_reource = torch.cat((g_pool, resource_embedding), dim=-1)
        value = self.critic(h_pooled_concat_reource)
        return value



    def get_action_and_value(self,
                state,
                action_dist = None,
                greedy_test = False
                ):

        # This is the new part of the state transfer
        adj= torch.FloatTensor(state[0]).to(self.device)
        x = torch.FloatTensor(state[1]).to(self.device)
        resource = torch.cat((torch.FloatTensor(state[2]), torch.FloatTensor(state[3])), dim=0).to(self.device)
        proc_time = torch.FloatTensor(state[1][:, 0]).unsqueeze(-1).to(self.device)

        x_temp, resource_temp, proc_time_temp = self.get_normalized(x, resource, proc_time)
        feats=(x_temp, resource_temp, proc_time_temp)
        # feats=(x, resource, proc_time)


        # num_nodes = adj.shape[0]
        # resource_adj = torch.FloatTensor(np.ones(num_nodes)).unsqueeze(-1).to(self.device)

        inactive_connection = torch.LongTensor(state[6]).to(self.device)
        num_nodes = adj.shape[0]
        resource_adj = torch.FloatTensor(np.ones(num_nodes)).unsqueeze(-1).to(self.device)
        resource_adj[inactive_connection, :] = 0

        wp_matrix = torch.FloatTensor(state[7]).to(self.device)

        graph_pool = torch.full(size=[1, num_nodes], fill_value=1 / num_nodes, dtype=torch.float32, device=self.device)


        wp_embedding, resource_embedding, g_pool = self.feature_extract(feats=feats,
                                                 node_adj=adj,
                                                 resource_adj=resource_adj,
                                                 graph_pool=graph_pool,
                                                 wp_matrix=wp_matrix)



        # The runnable nodes should be modified to the new state as the new state representation
        runable_nodes = torch.LongTensor(state[5]).to(self.device)
        runable_schedule = torch.LongTensor(state[4]).to(self.device)

        runable_nodes_idx = torch.nonzero(runable_schedule).squeeze(-1)
        runable_nodes_idx_wp = torch.nonzero(runable_nodes[0]).squeeze(-1)



        action_dict=[]

        for i in range(len(runable_nodes_idx)):
            action_dict.append((-1, runable_nodes_idx[i].item()))

        # runable_nodes_features = h_nodes[runable_nodes_idx]
        runable_nodes_features = torch.index_select(wp_embedding, 0, runable_nodes_idx)
        resource_embedding_repeated = resource_embedding.repeat(len(runable_nodes_idx), 1)
        wp_embedding_repeated = torch.zeros(resource_embedding_repeated.shape, device=self.device)
        concateFea = torch.cat((resource_embedding_repeated, runable_nodes_features, wp_embedding_repeated), dim=-1)


        runable_nodes_features_wp = torch.index_select(wp_embedding, 0, runable_nodes_idx_wp)

        temp_action_set = []

        for i in range(len(runable_nodes)-1):
            index = torch.nonzero(runable_nodes[i+1]).squeeze(-1)
            for j in range(len(index)):
                if index[j] in temp_action_set:
                    continue
                else:
                    concateFea = torch.cat((concateFea, torch.cat((resource_embedding, runable_nodes_features_wp[i].unsqueeze(0), wp_embedding[index[j]].unsqueeze(0)), dim=-1)), dim=0)
                    action_dict.append((runable_nodes_idx_wp[i].item(), index[j].item()))
            temp_action_set.append(runable_nodes_idx_wp[i])


        candidate_scores = self.actor(concateFea)
        pi = F.softmax(candidate_scores, dim=0)
        h_pooled_concat_resource = torch.cat((g_pool, resource_embedding), dim=-1)
        value = self.critic(h_pooled_concat_resource)

        pi = torch.squeeze(pi, dim=1)
        probs = Categorical(pi)


        # print("probs: ", probs)
        if action_dist is None and greedy_test is False:
            sample_idx = probs.sample()
            action = action_dict[sample_idx]

            dict_action = {}
            if action[0] == -1:
                dict_action['resource'] = True
                dict_action['task_active'] = action[1]
                dict_action['task_passive'] = -1
                action_dist = action[1]
            else:
                dict_action['resource'] = False
                dict_action['task_active'] = action[0]
                dict_action['task_passive'] = action[1]
                action_dist = num_nodes + action[0]*num_nodes + action[1]

            # the log_prob is needed
            log_prob = probs.log_prob(sample_idx)



        if action_dist is None and greedy_test is True:
            _, sample_idx = pi.squeeze().max(0)
            action = action_dict[sample_idx]
            dict_action = {}

            if action[0] == -1:
                dict_action['resource'] = True
                dict_action['task_active'] = action[1]
                dict_action['task_passive'] = -1
                action_dist = action[1]
            else:
                dict_action['resource'] = False
                dict_action['task_active'] = action[0]
                dict_action['task_passive'] = action[1]
                action_dist = num_nodes + action[0]*num_nodes + action[1]
            log_prob = False
        else:
            if action_dist < num_nodes:
                action = (-1, action_dist)
            else:
                task_active = (action_dist - num_nodes) // num_nodes
                task_passive = (action_dist - num_nodes) % num_nodes
                action = (task_active, task_passive)


            action_idx = torch.tensor([i for i, a in enumerate(action_dict) if a == action], device=probs.logits.device)
            if action_idx.numel() > 0:
                log_prob = probs.log_prob(action_idx[0])
            else:
                raise ValueError("Action not found in action_dict")
        return action_dist, log_prob, probs.entropy(), value
    def get_action(self,
                state,
                state_embedding_net,
                action_dist = None,
                greedy_test = False
                ):

        # This is the new part of the state transfer
        adj= torch.FloatTensor(state[0]).to(self.device)
        x = torch.FloatTensor(state[1]).to(self.device)
        resource = torch.cat((torch.FloatTensor(state[2]), torch.FloatTensor(state[3])), dim=0).to(self.device)
        proc_time = torch.FloatTensor(state[1][:, 0]).unsqueeze(-1).to(self.device)

        x_temp, resource_temp, proc_time_temp = self.get_normalized(x, resource, proc_time)
        feats=(x_temp, resource_temp, proc_time_temp)
        # feats=(x, resource, proc_time)


        # num_nodes = adj.shape[0]
        # resource_adj = torch.FloatTensor(np.ones(num_nodes)).unsqueeze(-1).to(self.device)

        inactive_connection = torch.LongTensor(state[6]).to(self.device)
        num_nodes = adj.shape[0]
        resource_adj = torch.FloatTensor(np.ones(num_nodes)).unsqueeze(-1).to(self.device)
        resource_adj[inactive_connection, :] = 0

        wp_matrix = torch.FloatTensor(state[7]).to(self.device)

        graph_pool = torch.full(size=[1, num_nodes], fill_value=1 / num_nodes, dtype=torch.float32, device=self.device)


        wp_embedding, resource_embedding, g_pool = state_embedding_net(feats=feats,
                                                 node_adj=adj,
                                                 resource_adj=resource_adj,
                                                 graph_pool=graph_pool,
                                                 wp_matrix=wp_matrix)



        # The runnable nodes should be modified to the new state as the new state representation
        runable_nodes = torch.LongTensor(state[5]).to(self.device)
        runable_schedule = torch.LongTensor(state[4]).to(self.device)

        runable_nodes_idx = torch.nonzero(runable_schedule).squeeze(-1)
        runable_nodes_idx_wp = torch.nonzero(runable_nodes[0]).squeeze(-1)



        action_dict=[]

        for i in range(len(runable_nodes_idx)):
            action_dict.append((-1, runable_nodes_idx[i].item()))

        # runable_nodes_features = h_nodes[runable_nodes_idx]
        runable_nodes_features = torch.index_select(wp_embedding, 0, runable_nodes_idx)
        resource_embedding_repeated = resource_embedding.repeat(len(runable_nodes_idx), 1)
        wp_embedding_repeated = torch.zeros(resource_embedding_repeated.shape, device=self.device)
        concateFea = torch.cat((resource_embedding_repeated, runable_nodes_features, wp_embedding_repeated), dim=-1)


        runable_nodes_features_wp = torch.index_select(wp_embedding, 0, runable_nodes_idx_wp)

        temp_action_set = []

        for i in range(len(runable_nodes)-1):
            index = torch.nonzero(runable_nodes[i+1]).squeeze(-1)
            for j in range(len(index)):
                if index[j] in temp_action_set:
                    continue
                else:
                    concateFea = torch.cat((concateFea, torch.cat((resource_embedding, runable_nodes_features_wp[i].unsqueeze(0), wp_embedding[index[j]].unsqueeze(0)), dim=-1)), dim=0)
                    action_dict.append((runable_nodes_idx_wp[i].item(), index[j].item()))
            temp_action_set.append(runable_nodes_idx_wp[i])


        candidate_scores = self.actor(concateFea)
        pi = F.softmax(candidate_scores, dim=0)
        # h_pooled_concat_resource = torch.cat((g_pool, resource_embedding), dim=-1)
        # value = self.critic(h_pooled_concat_resource)

        pi = torch.squeeze(pi, dim=1)
        probs = Categorical(pi)


        # print("probs: ", probs)
        if action_dist is None and greedy_test is False:
            sample_idx = probs.sample()
            action = action_dict[sample_idx]

            dict_action = {}
            if action[0] == -1:
                dict_action['resource'] = True
                dict_action['task_active'] = action[1]
                dict_action['task_passive'] = -1
                action_dist = action[1]
            else:
                dict_action['resource'] = False
                dict_action['task_active'] = action[0]
                dict_action['task_passive'] = action[1]
                action_dist = num_nodes + action[0]*num_nodes + action[1]

            # the log_prob is needed
            log_prob = probs.log_prob(sample_idx)



        if action_dist is None and greedy_test is True:
            _, sample_idx = pi.squeeze().max(0)
            action = action_dict[sample_idx]
            dict_action = {}

            if action[0] == -1:
                dict_action['resource'] = True
                dict_action['task_active'] = action[1]
                dict_action['task_passive'] = -1
                action_dist = action[1]
            else:
                dict_action['resource'] = False
                dict_action['task_active'] = action[0]
                dict_action['task_passive'] = action[1]
                action_dist = num_nodes + action[0]*num_nodes + action[1]
            log_prob = False
        else:
            if action_dist < num_nodes:
                action = (-1, action_dist)
            else:
                task_active = (action_dist - num_nodes) // num_nodes
                task_passive = (action_dist - num_nodes) % num_nodes
                action = (task_active, task_passive)


            action_idx = torch.tensor([i for i, a in enumerate(action_dict) if a == action], device=probs.logits.device)
            if action_idx.numel() > 0:
                log_prob = probs.log_prob(action_idx[0])
            else:
                raise ValueError("Action not found in action_dict")
        return action_dist



    def train_rl(self, args, b_obs, b_actions, b_logprobs, b_returns, b_advantages, b_values):
        # args= args
        # b_obs = b_obs
        # b_logprobs = b_logprobs
        # b_actions = b_actions
        # b_advantages = b_advantages
        # b_returns = b_returns
        # b_values = b_values

        b_inds = np.arange(args.batch_size)
        clipfracs = []
        for epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, args.batch_size, args.minibatch_size):
                end = start + args.minibatch_size
                mb_inds = b_inds[start:end]

                newlogprob = torch.zeros(len(mb_inds)).to(self.device)
                newvalue = torch.zeros(len(mb_inds)).to(self.device)
                entropy = torch.zeros(len(mb_inds)).to(self.device)
                for idx, item in enumerate(mb_inds):
                    _, new_lp, ent, new_v = self.get_action_and_value(b_obs[item], b_actions[item])
                    newlogprob[idx] = new_lp
                    newvalue[idx] = new_v
                    entropy[idx] = ent

                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs += [((ratio - 1.0).abs() > args.clip_coef).float().mean().item()]

                mb_advantages = b_advantages[mb_inds]
                if args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                # Policy loss
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss
                newvalue = newvalue.view(-1)
                if args.clip_vloss:
                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds],
                        -args.clip_coef,
                        args.clip_coef,
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                    v_loss = 0.5 * v_loss_max.mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), args.max_grad_norm)
                self.optimizer.step()

            if args.target_kl is not None:
                if approx_kl > args.target_kl:
                    break

# This is the population individuals that contains the actor only and do not conduct the learning process.
class GeneticAgent(nn.Module):
    def __init__(self, model_paras,
                 # actor net MLP attributes:
                 num_mlp_layers_actor,
                 hidden_dim_actor,
                 device):
        super(GeneticAgent, self).__init__()

        self.device = device
        self.actor_in_size = model_paras['actor_in_dim']
        self.actor = MLPActor(num_mlp_layers_actor, self.actor_in_size, hidden_dim_actor, 1).to(device)
        self.feature_extract = GraphGNN(model_paras).to(device)

    def get_size(self):
        return sum(p.numel() for p in self.parameters())

    def get_params(self):
        """
        Returns parameters of the actor
        """
        return deepcopy(np.hstack([v.detach().cpu().numpy().flatten() for v in self.parameters()]))

    def set_params(self, params):
        """
        Set the params of the network to the given parameters
        """
        cpt = 0
        for param in self.parameters():
            tmp = np.prod(param.size())

            # if torch.cuda.is_available():
            #     param.data.copy_(torch.from_numpy(
            #         params[cpt:cpt + tmp]).view(param.size()).cuda())
            # else:
            param.data.copy_(torch.from_numpy(
                params[cpt:cpt + tmp]).view(param.size()))
            cpt += tmp

    def feature_normalize(self, data):
        return (data - torch.mean(data)) / ((data.std() + 1e-5))

    '''
        raw_opes: shape: [num_ndoes, in_size_ope]
        raw_mas: shape: [num_nodes, in_size_ma]
        proc_time: shape: [max(num_opes), num_mas]
    '''
    def get_normalized(self, raw_opes, raw_mas, proc_time):
        '''
        :param raw_opes: Raw feature vectors of operation nodes
        :param raw_mas: Raw feature vectors of machines nodes
        :param proc_time: Processing time
        :param nums_opes: The number of operations for each instance
        :return: Normalized feats, including operations, machines and edges
        '''

        raw_mas_temp = raw_mas.unsqueeze(-1)

        mean_opes = torch.mean(raw_opes, dim=-2, keepdim=True)  # shape: [len(batch_idxes), 1, in_size_ope]
        mean_mas = torch.mean(raw_mas_temp, dim=-2, keepdim=True)  # shape: [len(batch_idxes), 1, in_size_ma]
        std_opes = torch.std(raw_opes, dim=-2, keepdim=True)  # shape: [len(batch_idxes), 1, in_size_ope]
        std_mas = torch.std(raw_mas_temp, dim=-2, keepdim=True)  # shape: [len(batch_idxes), 1, in_size_ma]

        proc_time_norm = self.feature_normalize(proc_time)  # shape: [len(batch_idxes), num_opes, num_mas]
        normal_opes = (raw_opes - mean_opes) / (std_opes + 1e-5)  # shape: [len(batch_idxes), num_opes, in_size_ope]
        normal_mas = (raw_mas_temp - mean_mas) / (std_mas + 1e-5)  # shape: [len(batch_idxes), num_mas, in_size_ma]
        normal_mas = normal_mas.squeeze(-1)

        return normal_opes, normal_mas, proc_time_norm

    def get_action(self,
                state,
                state_embedding_net,
                action_dist = None,
                greedy_test = False
                ):

        # This is the new part of the state transfer
        adj= torch.FloatTensor(state[0]).to(self.device)
        x = torch.FloatTensor(state[1]).to(self.device)
        resource = torch.cat((torch.FloatTensor(state[2]), torch.FloatTensor(state[3])), dim=0).to(self.device)
        proc_time = torch.FloatTensor(state[1][:, 0]).unsqueeze(-1).to(self.device)

        x_temp, resource_temp, proc_time_temp = self.get_normalized(x, resource, proc_time)
        feats=(x_temp, resource_temp, proc_time_temp)
        # feats=(x, resource, proc_time)


        # num_nodes = adj.shape[0]
        # resource_adj = torch.FloatTensor(np.ones(num_nodes)).unsqueeze(-1).to(self.device)

        inactive_connection = torch.LongTensor(state[6]).to(self.device)
        num_nodes = adj.shape[0]
        resource_adj = torch.FloatTensor(np.ones(num_nodes)).unsqueeze(-1).to(self.device)
        resource_adj[inactive_connection, :] = 0

        wp_matrix = torch.FloatTensor(state[7]).to(self.device)

        graph_pool = torch.full(size=[1, num_nodes], fill_value=1 / num_nodes, dtype=torch.float32, device=self.device)


        wp_embedding, resource_embedding, g_pool = state_embedding_net(feats=feats,
                                                 node_adj=adj,
                                                 resource_adj=resource_adj,
                                                 graph_pool=graph_pool,
                                                 wp_matrix=wp_matrix)



        # The runnable nodes should be modified to the new state as the new state representation
        runable_nodes = torch.LongTensor(state[5]).to(self.device)
        runable_schedule = torch.LongTensor(state[4]).to(self.device)

        runable_nodes_idx = torch.nonzero(runable_schedule).squeeze(-1)
        runable_nodes_idx_wp = torch.nonzero(runable_nodes[0]).squeeze(-1)



        action_dict=[]

        for i in range(len(runable_nodes_idx)):
            action_dict.append((-1, runable_nodes_idx[i].item()))

        # runable_nodes_features = h_nodes[runable_nodes_idx]
        runable_nodes_features = torch.index_select(wp_embedding, 0, runable_nodes_idx)
        resource_embedding_repeated = resource_embedding.repeat(len(runable_nodes_idx), 1)
        wp_embedding_repeated = torch.zeros(resource_embedding_repeated.shape, device=self.device)
        concateFea = torch.cat((resource_embedding_repeated, runable_nodes_features, wp_embedding_repeated), dim=-1)


        runable_nodes_features_wp = torch.index_select(wp_embedding, 0, runable_nodes_idx_wp)

        temp_action_set = []

        for i in range(len(runable_nodes)-1):
            index = torch.nonzero(runable_nodes[i+1]).squeeze(-1)
            for j in range(len(index)):
                if index[j] in temp_action_set:
                    continue
                else:
                    concateFea = torch.cat((concateFea, torch.cat((resource_embedding, runable_nodes_features_wp[i].unsqueeze(0), wp_embedding[index[j]].unsqueeze(0)), dim=-1)), dim=0)
                    action_dict.append((runable_nodes_idx_wp[i].item(), index[j].item()))
            temp_action_set.append(runable_nodes_idx_wp[i])


        candidate_scores = self.actor(concateFea)
        pi = F.softmax(candidate_scores, dim=0)
        # h_pooled_concat_resource = torch.cat((g_pool, resource_embedding), dim=-1)
        # value = self.critic(h_pooled_concat_resource)

        pi = torch.squeeze(pi, dim=1)
        probs = Categorical(pi)


        # print("probs: ", probs)
        if action_dist is None and greedy_test is False:
            sample_idx = probs.sample()
            action = action_dict[sample_idx]

            dict_action = {}
            if action[0] == -1:
                dict_action['resource'] = True
                dict_action['task_active'] = action[1]
                dict_action['task_passive'] = -1
                action_dist = action[1]
            else:
                dict_action['resource'] = False
                dict_action['task_active'] = action[0]
                dict_action['task_passive'] = action[1]
                action_dist = num_nodes + action[0]*num_nodes + action[1]

            # the log_prob is needed
            log_prob = probs.log_prob(sample_idx)



        if action_dist is None and greedy_test is True:
            _, sample_idx = pi.squeeze().max(0)
            action = action_dict[sample_idx]
            dict_action = {}

            if action[0] == -1:
                dict_action['resource'] = True
                dict_action['task_active'] = action[1]
                dict_action['task_passive'] = -1
                action_dist = action[1]
            else:
                dict_action['resource'] = False
                dict_action['task_active'] = action[0]
                dict_action['task_passive'] = action[1]
                action_dist = num_nodes + action[0]*num_nodes + action[1]
            log_prob = False
        else:
            if action_dist < num_nodes:
                action = (-1, action_dist)
            else:
                task_active = (action_dist - num_nodes) // num_nodes
                task_passive = (action_dist - num_nodes) % num_nodes
                action = (task_active, task_passive)


            action_idx = torch.tensor([i for i, a in enumerate(action_dict) if a == action], device=probs.logits.device)
            if action_idx.numel() > 0:
                log_prob = probs.log_prob(action_idx[0])
            else:
                raise ValueError("Action not found in action_dict")
        return action_dist

# This is the elite in the population that can be used for the soft iupdate for the RL agent
class Champion(object):
    def __init__(self, model_paras,
                 # actor net MLP attributes:
                 num_mlp_layers_actor,
                 hidden_dim_actor,
                 device=None):
        self.device = device
        self.actor_in_size = model_paras['actor_in_dim']
        # self.feature_extract = GraphGNN(model_paras).to(device)
        self.actor = MLPActor(num_mlp_layers_actor, self.actor_in_size, hidden_dim_actor, 1).to(device)
        self.feature_extract = GraphGNN(model_paras).to(device)


    def get_size(self):
        return sum(p.numel() for p in self.parameters())

    def get_params(self):
        """
        Returns parameters of the actor
        """
        return deepcopy(np.hstack([v.detach().cpu().numpy().flatten() for v in self.parameters()]))

    def set_params(self, params):
        """
        Set the params of the network to the given parameters
        """
        cpt = 0
        for param in self.parameters():
            tmp = np.prod(param.size())

            # if torch.cuda.is_available():
            #     param.data.copy_(torch.from_numpy(
            #         params[cpt:cpt + tmp]).view(param.size()).cuda())
            # else:
            param.data.copy_(torch.from_numpy(
                params[cpt:cpt + tmp]).view(param.size()))
            cpt += tmp

    def feature_normalize(self, data):
        return (data - torch.mean(data)) / ((data.std() + 1e-5))

    '''
        raw_opes: shape: [num_ndoes, in_size_ope]
        raw_mas: shape: [num_nodes, in_size_ma]
        proc_time: shape: [max(num_opes), num_mas]
    '''
    def get_normalized(self, raw_opes, raw_mas, proc_time):
        '''
        :param raw_opes: Raw feature vectors of operation nodes
        :param raw_mas: Raw feature vectors of machines nodes
        :param proc_time: Processing time
        :param nums_opes: The number of operations for each instance
        :return: Normalized feats, including operations, machines and edges
        '''

        raw_mas_temp = raw_mas.unsqueeze(-1)

        mean_opes = torch.mean(raw_opes, dim=-2, keepdim=True)  # shape: [len(batch_idxes), 1, in_size_ope]
        mean_mas = torch.mean(raw_mas_temp, dim=-2, keepdim=True)  # shape: [len(batch_idxes), 1, in_size_ma]
        std_opes = torch.std(raw_opes, dim=-2, keepdim=True)  # shape: [len(batch_idxes), 1, in_size_ope]
        std_mas = torch.std(raw_mas_temp, dim=-2, keepdim=True)  # shape: [len(batch_idxes), 1, in_size_ma]

        proc_time_norm = self.feature_normalize(proc_time)  # shape: [len(batch_idxes), num_opes, num_mas]
        normal_opes = (raw_opes - mean_opes) / (std_opes + 1e-5)  # shape: [len(batch_idxes), num_opes, in_size_ope]
        normal_mas = (raw_mas_temp - mean_mas) / (std_mas + 1e-5)  # shape: [len(batch_idxes), num_mas, in_size_ma]
        normal_mas = normal_mas.squeeze(-1)

        return normal_opes, normal_mas, proc_time_norm

    def get_action(self,
                state,
                state_embedding_net,
                action_dist = None,
                greedy_test = False
                ):

        # This is the new part of the state transfer
        adj= torch.FloatTensor(state[0]).to(self.device)
        x = torch.FloatTensor(state[1]).to(self.device)
        resource = torch.cat((torch.FloatTensor(state[2]), torch.FloatTensor(state[3])), dim=0).to(self.device)
        proc_time = torch.FloatTensor(state[1][:, 0]).unsqueeze(-1).to(self.device)

        x_temp, resource_temp, proc_time_temp = self.get_normalized(x, resource, proc_time)
        feats=(x_temp, resource_temp, proc_time_temp)
        # feats=(x, resource, proc_time)


        # num_nodes = adj.shape[0]
        # resource_adj = torch.FloatTensor(np.ones(num_nodes)).unsqueeze(-1).to(self.device)

        inactive_connection = torch.LongTensor(state[6]).to(self.device)
        num_nodes = adj.shape[0]
        resource_adj = torch.FloatTensor(np.ones(num_nodes)).unsqueeze(-1).to(self.device)
        resource_adj[inactive_connection, :] = 0

        wp_matrix = torch.FloatTensor(state[7]).to(self.device)

        graph_pool = torch.full(size=[1, num_nodes], fill_value=1 / num_nodes, dtype=torch.float32, device=self.device)


        wp_embedding, resource_embedding, g_pool = state_embedding_net(feats=feats,
                                                 node_adj=adj,
                                                 resource_adj=resource_adj,
                                                 graph_pool=graph_pool,
                                                 wp_matrix=wp_matrix)



        # The runnable nodes should be modified to the new state as the new state representation
        runable_nodes = torch.LongTensor(state[5]).to(self.device)
        runable_schedule = torch.LongTensor(state[4]).to(self.device)

        runable_nodes_idx = torch.nonzero(runable_schedule).squeeze(-1)
        runable_nodes_idx_wp = torch.nonzero(runable_nodes[0]).squeeze(-1)



        action_dict=[]

        for i in range(len(runable_nodes_idx)):
            action_dict.append((-1, runable_nodes_idx[i].item()))

        # runable_nodes_features = h_nodes[runable_nodes_idx]
        runable_nodes_features = torch.index_select(wp_embedding, 0, runable_nodes_idx)
        resource_embedding_repeated = resource_embedding.repeat(len(runable_nodes_idx), 1)
        wp_embedding_repeated = torch.zeros(resource_embedding_repeated.shape, device=self.device)
        concateFea = torch.cat((resource_embedding_repeated, runable_nodes_features, wp_embedding_repeated), dim=-1)


        runable_nodes_features_wp = torch.index_select(wp_embedding, 0, runable_nodes_idx_wp)

        temp_action_set = []

        for i in range(len(runable_nodes)-1):
            index = torch.nonzero(runable_nodes[i+1]).squeeze(-1)
            for j in range(len(index)):
                if index[j] in temp_action_set:
                    continue
                else:
                    concateFea = torch.cat((concateFea, torch.cat((resource_embedding, runable_nodes_features_wp[i].unsqueeze(0), wp_embedding[index[j]].unsqueeze(0)), dim=-1)), dim=0)
                    action_dict.append((runable_nodes_idx_wp[i].item(), index[j].item()))
            temp_action_set.append(runable_nodes_idx_wp[i])


        candidate_scores = self.actor(concateFea)
        pi = F.softmax(candidate_scores, dim=0)
        # h_pooled_concat_resource = torch.cat((g_pool, resource_embedding), dim=-1)
        # value = self.critic(h_pooled_concat_resource)

        pi = torch.squeeze(pi, dim=1)
        probs = Categorical(pi)


        # print("probs: ", probs)
        if action_dist is None and greedy_test is False:
            sample_idx = probs.sample()
            action = action_dict[sample_idx]

            dict_action = {}
            if action[0] == -1:
                dict_action['resource'] = True
                dict_action['task_active'] = action[1]
                dict_action['task_passive'] = -1
                action_dist = action[1]
            else:
                dict_action['resource'] = False
                dict_action['task_active'] = action[0]
                dict_action['task_passive'] = action[1]
                action_dist = num_nodes + action[0]*num_nodes + action[1]

            # the log_prob is needed
            log_prob = probs.log_prob(sample_idx)



        if action_dist is None and greedy_test is True:
            _, sample_idx = pi.squeeze().max(0)
            action = action_dict[sample_idx]
            dict_action = {}

            if action[0] == -1:
                dict_action['resource'] = True
                dict_action['task_active'] = action[1]
                dict_action['task_passive'] = -1
                action_dist = action[1]
            else:
                dict_action['resource'] = False
                dict_action['task_active'] = action[0]
                dict_action['task_passive'] = action[1]
                action_dist = num_nodes + action[0]*num_nodes + action[1]
            log_prob = False
        else:
            if action_dist < num_nodes:
                action = (-1, action_dist)
            else:
                task_active = (action_dist - num_nodes) // num_nodes
                task_passive = (action_dist - num_nodes) % num_nodes
                action = (task_active, task_passive)


            action_idx = torch.tensor([i for i, a in enumerate(action_dict) if a == action], device=probs.logits.device)
            if action_idx.numel() > 0:
                log_prob = probs.log_prob(action_idx[0])
            else:
                raise ValueError("Action not found in action_dict")
        return action_dist