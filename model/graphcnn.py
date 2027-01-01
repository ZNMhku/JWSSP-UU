import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from model.mlp import MLP
from networkx.classes import edges
from torch.nn import Identity
from torch_geometric.io.planetoid import edge_index_from_dict
from torch_geometric.nn import GATConv
import torch.nn.functional as F
from model.mlp import MLPsim


# The class for resource embedding
class GATedge(nn.Module):
    '''
    Resource node embedding
    For this part, we use a modified GAT with the work package and resource matrix
    '''
    def __init__(self,
                 in_feats,
                 out_feats,
                 num_head,
                 feat_drop=0.,
                 attn_drop=0.,
                 negative_slope=0.2,
                 residual=False,
                 activation=None,
                 device=None):
        '''
        :param in_feats: tuple, input dimension of (operation node, machine node)
        :param out_feats: Dimension of the output (machine embedding)
        :param num_head: Number of heads, if we want to use multi-head attention parallelly
        '''
        super(GATedge, self).__init__()
        self._num_heads = num_head  # single head is used in the actual experiment
        self._in_src_feats = in_feats[0]
        self._in_dst_feats = in_feats[1]
        self._out_feats = out_feats
        self.device = device

        if isinstance(in_feats, tuple):
            self.fc_src = nn.Linear(
                self._in_src_feats, out_feats * num_head, bias=False)
            self.fc_dst = nn.Linear(
                self._in_dst_feats, out_feats * num_head, bias=False)
            self.fc_edge = nn.Linear(
                1, out_feats * num_head, bias=False)
        else:
            self.fc = nn.Linear(
                self._in_src_feats, out_feats * num_head, bias=False)


        # This part is used for the new version without batchsize
        self.attn_l = nn.Parameter(torch.rand(size=(num_head, out_feats), dtype=torch.float))
        self.attn_r = nn.Parameter(torch.rand(size=(num_head, out_feats), dtype=torch.float))
        self.attn_e = nn.Parameter(torch.rand(size=(num_head, out_feats), dtype=torch.float))
        self.feat_drop = nn.Dropout(feat_drop)
        self.attn_drop = nn.Dropout(attn_drop)
        self.leaky_relu = nn.LeakyReLU(negative_slope)

        # Deprecated in final experiment
        if residual:
            if self._in_dst_feats != out_feats:
                self.res_fc = nn.Linear(
                    self._in_dst_feats, num_head * out_feats, bias=False)
            else:
                self.res_fc = Identity()
        else:
            self.register_buffer('res_fc', None)
        self.reset_parameters()
        self.activation = activation

    def reset_parameters(self):
        gain = nn.init.calculate_gain('relu')
        if hasattr(self, 'fc'):
            nn.init.xavier_normal_(self.fc.weight, gain=gain)
        else:
            nn.init.xavier_normal_(self.fc_src.weight, gain=gain)
            nn.init.xavier_normal_(self.fc_dst.weight, gain=gain)
            nn.init.xavier_normal_(self.fc_edge.weight, gain=gain)
        nn.init.xavier_normal_(self.attn_l, gain=gain)
        nn.init.xavier_normal_(self.attn_r, gain=gain)
        nn.init.xavier_normal_(self.attn_e, gain=gain)

    def forward(self, ope_ma_adj_batch, feat):
        # Two linear transformations are used for the machine nodes and operation nodes, respective
        # In linear transformation, an W^O (\in R^{d \times 7}) for \mu_{ijk} is equivalent to
        #   W^{O'} (\in R^{d \times 6}) and W^E (\in R^{d \times 1}) for the nodes and edges respectively
        if isinstance(feat, tuple):
            h_src = self.feat_drop(feat[0])
            h_dst = self.feat_drop(feat[1])
            if not hasattr(self, 'fc_src'):
                self.fc_src, self.fc_dst = self.fc, self.fc
            feat_src = self.fc_src(h_src)
            feat_dst = self.fc_dst(h_dst)
        else:
            # Deprecated in final experiment
            h_src = h_dst = self.feat_drop(feat)
            feat_src = feat_dst = self.fc(h_src).view(
                -1, self._num_heads, self._out_feats)
        feat_edge = self.fc_edge(feat[2].unsqueeze(-1))

        # print("feat[2].shape", feat[2].shape)

        # Calculate attention coefficients
        # This is the importance score for the operation node, machine node and edge node
        el = (feat_src * self.attn_l).sum(dim=-1).unsqueeze(-1)
        er = (feat_dst * self.attn_r).sum(dim=-1).unsqueeze(-1)
        ee = (feat_edge * self.attn_l).sum(dim=-1).unsqueeze(-1)


        # Score aggregation
        el_add_ee = ope_ma_adj_batch.unsqueeze(-1) * el.unsqueeze(-2) + ee
        a = el_add_ee + ope_ma_adj_batch.unsqueeze(-1) * er.unsqueeze(-3)

        # Normalize attention coefficients
        eijk = self.leaky_relu(a)
        ekk = self.leaky_relu(er + er)


        # Normalize attention coefficients
        temp1=ope_ma_adj_batch.unsqueeze(-1)==1
        temp2=torch.full(size=(1, ope_ma_adj_batch.size(1), 1), dtype=torch.bool, fill_value=True,device=self.device)

        mask = torch.cat((temp1,temp2), dim=-3)



        e = torch.cat((eijk, ekk.unsqueeze(-3)), dim=-3)
        e[~mask] = float('-inf')
        alpha = F.softmax(e.squeeze(-1), dim=-2)
        alpha_ijk = alpha[..., :-1, :]
        alpha_kk = alpha[..., -1, :].unsqueeze(-2)

        # Calculate an return machine embedding
        Wmu_ijk = feat_edge + feat_src.unsqueeze(-2)
        a = Wmu_ijk * alpha_ijk.unsqueeze(-1)
        b = torch.sum(a, dim=-3)

        # if len(alpha_kk.squeeze().shape)==1:
        #     c = feat_dst * alpha_kk.squeeze().unsqueeze(-1).unsqueeze(-1)
        # else:
        #     c = feat_dst * alpha_kk.squeeze().unsqueeze(-1)

        c = feat_dst * alpha_kk.squeeze().unsqueeze(-1)
        nu_k_prime = torch.sigmoid(b+c)
        return nu_k_prime

# The class for operation node embedding (work package embedding)
class GAT(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_heads=8, device = None):
        super(GAT, self).__init__()
        self.device = device

        self.gat1 = GATConv(in_channels, hidden_channels, heads=num_heads, dropout=0.6)
        self.gat2 = GATConv(hidden_channels * num_heads, out_channels, heads=1, dropout=0.6)

    def forward(self, x, adj_t):
        edge_index=torch.nonzero(adj_t, as_tuple=False).t().contiguous().to(self.device)
        x = F.elu(self.gat1(x, edge_index)).to(self.device)
        x = self.gat2(x, edge_index).to(self.device)
        return x

# The class for operation node embedding (scheduling emebdding)
class MLPs(nn.Module):
    '''
    MLPs in operation node embedding
    '''
    def __init__(self, W_sizes_ope, hidden_size_ope, out_size_ope, num_head, dropout, device):
        '''
        The multi-head and dropout mechanisms are not actually used in the final experiment.
        :param W_sizes_ope: A list of the dimension of input vector for each type,
        including [machine, operation (pre), operation (sub), operation (self)]
        :param hidden_size_ope: hidden dimensions of the MLPs
        :param out_size_ope: dimension of the embedding of operation nodes
        '''
        super(MLPs, self).__init__()
        self.in_sizes_ope = W_sizes_ope
        self.hidden_size_ope = hidden_size_ope
        self.out_size_ope = out_size_ope
        self.num_head = num_head
        self.dropout = dropout
        self.gnn_layers = nn.ModuleList()
        self.device = device

        # A total of five MLPs and MLP_0 (self.project) aggregates information from other MLPs
        for i in range(len(self.in_sizes_ope)):
            self.gnn_layers.append(MLPsim(self.in_sizes_ope[i], self.out_size_ope, self.hidden_size_ope, self.num_head,
                                          self.dropout, self.dropout, device=self.device))
        self.project = nn.Sequential(
            nn.ELU(),
            nn.Linear(self.out_size_ope * len(self.in_sizes_ope), self.hidden_size_ope),
            nn.ELU(),
            nn.Linear(self.hidden_size_ope, self.hidden_size_ope),
            nn.ELU(),
            nn.Linear(self.hidden_size_ope, self.out_size_ope),
        )


    def forward(self, ope_ma_adj_batch, ope_pre_adj_batch, ope_sub_adj_batch, feats):
        '''
        :param ope_ma_adj_batch: Adjacency matrix of operation and machine nodes
        :param ope_pre_adj_batch: Adjacency matrix of operation and pre-operation nodes
        :param ope_sub_adj_batch: Adjacency matrix of operation and sub-operation nodes
        :param batch_idxes: Uncompleted instances
        :param feats: Contains operation, machine and edge features
        '''
        h = (feats[1], feats[0], feats[0], feats[0])
        self_adj = torch.eye(feats[0].size(0), dtype=torch.int64)
        adj = (ope_ma_adj_batch, ope_pre_adj_batch,
               ope_sub_adj_batch, self_adj)

        MLP_embeddings = []
        for i in range(len(adj)):
            MLP_embeddings.append(self.gnn_layers[i](h[i], adj[i]))
        MLP_embedding_in = torch.cat(MLP_embeddings, dim=-1)
        mu_ij_prime = self.project(MLP_embedding_in)
        return mu_ij_prime

# This calss is uded for combining the work packaging and scheduling embedding
class GATmlps(nn.Module):
    def __init__(self, W_sizes_ope, hidden_size_ope, hidden_size_GAT, out_size_ope, num_head, dropout, device):
        '''
        The multi-head and dropout mechanisms are not actually used in the final experiment.
        :param W_sizes_ope: A list of the dimension of input vector for each type,
        including [machine, operation (pre), operation (sub), operation (self)]
        :param hidden_size_ope: hidden dimensions of the MLPs
        :param out_size_ope: dimension of the embedding of operation nodes
        '''
        super(GATmlps, self).__init__()
        self.in_sizes_ope = W_sizes_ope
        self.hidden_size_ope = hidden_size_ope
        self.hidden_size_gat = hidden_size_GAT
        self.out_size_ope = out_size_ope
        self.num_head = num_head
        self.dropout = dropout
        self.device = device

        self.mlp_layers = nn.ModuleList()
        self.gat_layers = nn.ModuleList()

        self.gat_layers.append(GAT(self.in_sizes_ope[1], self.hidden_size_gat, self.out_size_ope ,self.num_head))

        self.mlp_layers.append(MLPs(self.in_sizes_ope, self.out_size_ope, hidden_size_ope,  self.num_head, self.dropout, self.device))

        # A total of five MLPs and MLP_0 (self.project) aggregates information from other MLPs
        # for i in range(len(self.in_sizes_ope)):
        #     self.gnn_layers.append(MLPsim(self.out_size_ope, self.out_size_ope, self.hidden_size_ope, self.num_head,
        #                                   self.dropout, self.dropout))

        self.project = nn.Sequential(
            nn.ELU(),
            nn.Linear(self.out_size_ope * 2, self.hidden_size_ope),
            nn.ELU(),
            nn.Linear(self.hidden_size_ope, self.hidden_size_ope),
            nn.ELU(),
            nn.Linear(self.hidden_size_ope, self.out_size_ope),
        )
    def forward(self, task_adj, resource_adj, wp_matrix, feats):
        '''
        :param ope_ma_adj_batch: Adjacency matrix of operation and machine nodes
        :param ope_pre_adj_batch: Adjacency matrix of operation and pre-operation nodes
        :param ope_sub_adj_batch: Adjacency matrix of operation and sub-operation nodes
        :param batch_idxes: Uncompleted instances
        :param feats: Contains operation, machine and edge features
        '''
        h = (feats[0], feats[1])
        # Identity matrix for self-loop of nodes
        adj = (task_adj, resource_adj, wp_matrix)
        MLP_embeddings = []
        MLP_embeddings.append(self.gat_layers[0](h[0], adj[2]))
        MLP_embeddings.append(self.mlp_layers[0](adj[1], adj[0].T, adj[0], h))

        MLP_embedding_in = torch.cat(MLP_embeddings, dim=-1)
        mu_ij_prime = self.project(MLP_embedding_in)
        return mu_ij_prime

# The feature extraction network for our joint work packaging and scheduling problem with the resource constraints and resource breakdowns;
class GraphGNN(nn.Module):
    def __init__(self, model_paras):
        super(GraphGNN, self).__init__()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device

        self.in_size_ma = model_paras["in_size_ma"]  # Dimension of the raw feature vectors of machine nodes (batch_size, 8)
        self.out_size_ma = model_paras["out_size_ma"]  # Dimension of the embedding of machine nodes (batch_size, 12)
        self.in_size_ope = model_paras["in_size_ope"]  # Dimension of the raw feature vectors of operation nodes (batch_size, 9)
        self.out_size_ope = model_paras["out_size_ope"]  # Dimension of the embedding of operation nodes (batch_size, 12)


        self.hidden_size_ope = model_paras["hidden_size_ope"]  # Hidden dimensions of the MLPs
        self.hidden_size_ma = model_paras["hidden_size_ma"]  # Hidden dimensions of the MLPs
        self.hidden_size_gat = model_paras["hidden_size_gat"]  # Hidden dimensions of the GAT

        self.actor_dim = model_paras["actor_in_dim"]  # Input dimension of actor
        self.critic_dim = model_paras["critic_in_dim"]  # Input dimension of critic
        self.n_latent_actor = model_paras["n_latent_actor"]  # Hidden dimensions of the actor
        self.n_latent_critic = model_paras["n_latent_critic"]  # Hidden dimensions of the critic
        self.n_hidden_actor = model_paras["n_hidden_actor"]  # Number of layers in actor
        self.n_hidden_critic = model_paras["n_hidden_critic"]  # Number of layers in critic
        self.action_dim = model_paras["action_dim"]  # Output dimension of actor

        # len() means of the number of TripleHGNN iterations
        # and the element means the number of heads of each HGNN (=1 in final experiment)
        self.num_heads = model_paras["num_heads"]
        self.dropout = model_paras["dropout"]

        # Resource node embedding
        self.get_machines = nn.ModuleList()
        self.get_machines.append(GATedge((self.in_size_ope, self.in_size_ma), self.out_size_ma, self.num_heads[0],
                                    self.dropout, self.dropout, activation=F.elu, device=device))
        for i in range(1,len(self.num_heads)):
            self.get_machines.append(GATedge((self.out_size_ope, self.out_size_ma), self.out_size_ma, self.num_heads[i],
                                    self.dropout, self.dropout, activation=F.elu, device=device))

        # Work package embedding
        self.get_operations = nn.ModuleList()
        self.get_operations.append(GATmlps([self.out_size_ma, self.in_size_ope, self.in_size_ope, self.in_size_ope],
                                        self.out_size_ope, self.hidden_size_gat, self.out_size_ope, self.num_heads[0], self.dropout, self.device))
        for i in range(len(self.num_heads)-1):
            self.get_operations.append(GATmlps([self.out_size_ma, self.out_size_ope, self.out_size_ope, self.out_size_ope],
                                            self.out_size_ope,self.hidden_size_gat, self.out_size_ope, self.num_heads[i], self.dropout, self.device))


    def forward(self, feats, node_adj, resource_adj, graph_pool, wp_matrix):
        '''
        :param node_adj: Adjacency matrix of work packages
        :param resource_adj: Adjacency matrix of resource and work packages
        :param feats: Contains operation, resource and edge features
        :param graph_pool: used for the calculation of the global feature based on the graph data structure
        '''
        # Something should be known
        # The resource node is updated first, and then the operation node is updated
        # A loop is used for this process (In the paper L level embedding is used) (In this experiment, two levels are used)
        for i in range(len(self.num_heads)):
            resource_feature_temp = self.get_machines[i](resource_adj, feats)
            feats = (feats[0], resource_feature_temp, feats[2])

            node_feature_temp = self.get_operations[i](node_adj, resource_adj, wp_matrix, feats)
            feats = (node_feature_temp, feats[1], feats[2])

        h_nodes = feats[0].clone()
        pooled_h = torch.sparse.mm(graph_pool, h_nodes)
        return feats[0], feats[1], pooled_h






# This class is not used in the final experiment as we modified the design of the joint work package and resource embedding
# This part  also have some benefits in dealing with some new problems, such as the unblanca between the operation and machine nodes
class GraphCNN(nn.Module):
    def __init__(self,
                 num_layers,
                 num_mlp_layers,
                 input_dim,
                 hidden_dim,
                 # final_dropout,
                 learn_eps,
                 neighbor_pooling_type,
                 device):
        '''
        num_layers: number of layers in the neural networks (INCLUDING the input layer)
        num_mlp_layers: number of layers in mlps (EXCLUDING the input layer)
        input_dim: dimensionality of input features
        hidden_dim: dimensionality of hidden units at ALL layers
        output_dim: number of classes for prediction
        final_dropout: dropout ratio on the final linear layer
        learn_eps: If True, learn epsilon to distinguish center nodes from neighboring nodes. If False, aggregate neighbors and center nodes altogether.
        neighbor_pooling_type: how to aggregate neighbors (mean, average, or max)
        device: which device to use
        '''
        super(GraphCNN, self).__init__()

        # self.final_dropout = final_dropout
        self.device = device
        self.num_layers = num_layers
        self.neighbor_pooling_type = neighbor_pooling_type
        self.learn_eps = learn_eps
        self.mlps = torch.nn.ModuleList()

        for layer in range(self.num_layers-1):
            if layer == 0:
                self.mlps.append(MLP(num_mlp_layers, input_dim, hidden_dim, hidden_dim))
            else:
                self.mlps.append(MLP(num_mlp_layers, hidden_dim, hidden_dim, hidden_dim))

    def next_layer(self, h, layer, padded_neighbor_list = None, Adj_block = None):
        pooled = torch.mm(Adj_block, h)
        pooled_rep = self.mlps[layer](pooled)
        h = pooled_rep

        h = F.leaky_relu(h)
        return h


    def forward(self, x, adj, graph_pool ):
        padded_nei = None,
        x_concat = x
        graph_pool = graph_pool
        Adj_block = adj
        h = x_concat

        for layer in range(self.num_layers-1):
            h = self.next_layer(h, layer, Adj_block=Adj_block)

        h_nodes = h.clone()
        pooled_h = torch.sparse.mm(graph_pool, h)
        return pooled_h, h_nodes








