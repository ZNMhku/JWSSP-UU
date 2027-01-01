# import numpy as np
from RL_RCPSP.env_wp_uu.node import *
import copy
import networkx as nx

class Jobdag(object):
    def __init__(self, graph):

        self.graph = graph
        self.nodes = []
        self.state=[]


        # For the complie of the project instance
        self.original_task_adj_mat=copy.deepcopy(graph[0]) #the original task adj matrix


        self.original_adj_mat = copy.deepcopy(graph[0])
        self.original_feature_mat = copy.deepcopy(graph[1])
        self.original_resource_exec=copy.deepcopy(graph[2])

        temp = np.delete(self.original_adj_mat, [0, -1], axis=0)
        temp = np.delete(temp, [0, -1], axis=1)

        self.adj_mat_node = copy.deepcopy(temp)

        #this is the work package adj matrix(changing when work packaging)
        self.adj_mat = copy.deepcopy(temp)

        # Add a graph data sturcture to store the graph
        self.G= nx.from_numpy_array(self.adj_mat_node, create_using=nx.DiGraph)

        # Add a reversed adj matrix
        self.reversed_adj_mat = copy.deepcopy(self.adj_mat.T)
        self.adj_mat_line_shape = self.adj_mat.shape[0]



        self.feature_mat = copy.deepcopy(np.delete(self.original_feature_mat, [0, -1], axis=0))
        self.resource_exec= copy.deepcopy(graph[2])

        self.lag_time=self.graph[3]
        self.random_node=self.graph[4]


        self.random_node = np.delete(self.random_node, [0, -1], axis=0)-1

        # This is the modified feature matrix of the work package, a
        temp_inactive_nodes = np.zeros(self.adj_mat_line_shape, dtype=int)
        temp_inactive_nodes[self.random_node] = 1

        self.feature_mat = np.insert(self.feature_mat, 7, temp_inactive_nodes, axis=1)

        self.done_nodes = []
        self.tasks=[]

        # with the initial settings, every node contains the corresponding task.

        for idx, info in zip(range(self.feature_mat.shape[0]), self.feature_mat):
            task_duration,resource1, resource2, resource3, resource4, _, _, _ = info
            new_task = Task(idx, task_duration, resource1, resource2, resource3, resource4)

            new_task.task_child_nodes = [idx_temp for idx_temp, var in zip(range(self.adj_mat_line_shape), self.adj_mat[new_task.task_idx]) if var == 1 and idx_temp != idx]
            new_task.task_parent_nodes = [idx_temp for idx_temp, var in zip(range(self.adj_mat_line_shape), self.reversed_adj_mat[new_task.task_idx]) if var == 1 and idx_temp != idx]

            new_task.task_parent_set= list(set(self.graph_predecessor(idx))-set([idx]))
            new_task.task_child_set = list(set(self.graph_successor(idx))-set([idx]))

            new_node = Node(idx, new_task)
            self.nodes.append(new_node)
            self.tasks.append(new_task)

        temp_work_content = np.zeros(self.adj_mat_line_shape, dtype=int)
        for i in range(self.adj_mat_line_shape):
            temp_work_content[i] = self.tasks[i].task_content

        self.feature_mat = np.insert(self.feature_mat, 1, temp_work_content, axis=1)

        temp_num_nodes = np.ones(self.adj_mat_line_shape, dtype=int)
        self.feature_mat = np.insert(self.feature_mat, 8, temp_num_nodes, axis=1)


        #
        # print("self.feature_mat",self.feature_mat)
        # print("self.random",self.random_node)



    def graph_predecessor(self, node):
        parent_nodes = []
        for i in range(len(self.adj_mat)):
            if self.adj_mat[i][node] == 1:
                parent_nodes.append(i)
                parent_nodes.extend(self.graph_predecessor(i))
        return parent_nodes


    def graph_successor(self, node):
        child_nodes = []
        for i in range(len(self.adj_mat)):
            if self.adj_mat[node][i] == 1:
                child_nodes.append(i)
                child_nodes.extend(self.graph_successor(i))
        return child_nodes



    def node_merge(self, i, j, runable_nodes_idx):
        j=int(j)
        a=copy.deepcopy(self.adj_mat)

        self.nodes[i].parent_nodes=[]
        self.nodes[i].child_nodes=[]
        self.nodes[i].work_parent_set=[]
        self.nodes[i].work_child_set=[]

        for k in range(len(self.adj_mat)):
            if a[j][k]==1:
                self.adj_mat[i][k]=1
            if a[k][j]==1:
                self.adj_mat[k][i]=1
            self.adj_mat[i][i]=0
        self.nodes[i].node_add_node(self.nodes[j],self.lag_time, self.adj_mat_node, runable_nodes_idx,self.tasks,self.original_resource_exec)

        for k in range(len(self.adj_mat[0])):
            self.adj_mat[j][k]=0
            self.adj_mat[k][j]=0


        # print("self.adj_mat",self.adj_mat)

        for node in self.nodes:
            # print("node.idx",node.idx)
            node.parent_nodes=[]
            node.child_nodes=[]
            node.work_parent_set=[]
            node.work_child_set=[]

            for v in range(len(self.adj_mat)):
                if self.adj_mat[node.idx][v] == 1:
                    node.child_nodes.append(v)
                if self.adj_mat[v][node.idx] == 1:
                    node.parent_nodes.append(v)
            node.work_parent_set=list(set(self.graph_predecessor(node.idx))-set([node.idx]))
            node.work_child_set=list(set(self.graph_successor(node.idx))-set([node.idx]))

        self.nodes[j].node_clear()

        self.feature_mat[i][0]=self.nodes[i].work_duration
        self.feature_mat[i][1]=self.nodes[i].work_content
        self.feature_mat[i][2]=self.nodes[i].resource1
        self.feature_mat[i][3]=self.nodes[i].resource2
        self.feature_mat[i][4]=self.nodes[i].resource3
        self.feature_mat[i][5]=self.nodes[i].resource4
        self.feature_mat[i][6]=0
        self.feature_mat[i][7]=0
        self.feature_mat[i][8]=len(self.nodes[i].task_list)

        # Update the feature matrix of the merged node
        self.feature_mat[j][6] = 1
        self.feature_mat[j][7] = 0
        self.feature_mat[j][8] = 0

    # The improved method with one loop search
    def node_merge_oneloop(self, i, j):
        j=int(j)
        a=copy.deepcopy(self.adj_mat)

        # This is the old version of the node_merge function, with a global update of the graph structure (Part A)
        # self.nodes[i].parent_nodes=[]
        # self.nodes[i].child_nodes=[]
        # self.nodes[i].work_parent_set=[]
        # self.nodes[i].work_child_set=[]

        for k in range(len(self.adj_mat)):
            if a[j][k]==1:
                self.adj_mat[i][k]=1
            if a[k][j]==1:
                self.adj_mat[k][i]=1
            self.adj_mat[i][i]=0
        self.nodes[i].shortest_time_and_peak_resource(self.G, self.nodes[j], self.lag_time, self.tasks, self.original_resource_exec)

        for k in range(len(self.adj_mat[0])):
            self.adj_mat[j][k]=0
            self.adj_mat[k][j]=0


        # This is the old version of the node_merge function, with a global update of the graph structure (Part B)
        # for node in self.nodes:
        #     # print("node.idx",node.idx)
        #     node.parent_nodes=[]
        #     node.child_nodes=[]
        #     node.work_parent_set=[]
        #     node.work_child_set=[]
        #
        #     for v in range(len(self.adj_mat)):
        #         if self.adj_mat[node.idx][v] == 1:
        #             node.child_nodes.append(v)
        #         if self.adj_mat[v][node.idx] == 1:
        #             node.parent_nodes.append(v)
        #     node.work_parent_set=list(set(self.graph_predecessor(node.idx))-set([node.idx]))
        #     node.work_child_set=list(set(self.graph_successor(node.idx))-set([node.idx]))


        # This is the improved version of the node_merge function, with a local update of the graph structure(One loop search)

        # Maybe the update of wp can be conducted only between the two nodes, which may decrease the time complexity dramatically
        # Two aspects should be considered: 1. merged node and merging node 2. the nodes that are affected by the changing nodes\


        for node in self.nodes[j].child_nodes:
            if node != i:
                self.nodes[node].parent_nodes = list(set(self.nodes[node].parent_nodes)-set([j]) | set([i]))
            else:
                continue

        for node in self.nodes[j].parent_nodes:
            if node != i:
                self.nodes[node].child_nodes = list(set(self.nodes[node].child_nodes)-set([j]) | set([i]))
            else:
                continue


        for node in self.nodes[j].work_child_set:
            if node != i:
                self.nodes[node].work_parent_set = list(set(self.nodes[node].work_parent_set)-set([j]) | set([i]) |set(self.nodes[i].work_parent_set))
            else:
                continue

        for node in self.nodes[j].work_parent_set:
            if node != i:
                self.nodes[node].work_child_set = list(set(self.nodes[node].work_child_set)-set([j]) | set([i]) | set(self.nodes[i].work_child_set))
            else:
                continue

        for node in self.nodes[i].work_child_set:
            self.nodes[node].work_parent_set = list(set(self.nodes[node].work_parent_set)-set([j]) | set(self.nodes[j].work_parent_set))

        for node in self.nodes[i].work_parent_set:
            self.nodes[node].work_child_set = list(set(self.nodes[node].work_child_set)-set([j]) | set(self.nodes[j].work_child_set))


        self.nodes[i].child_nodes = list(set(self.nodes[i].child_nodes) | set(self.nodes[j].child_nodes) - set([i]))
        self.nodes[i].parent_nodes = list(set(self.nodes[i].parent_nodes) | set(self.nodes[j].parent_nodes) - set([i]))
        self.nodes[i].work_child_set = list(set(self.nodes[i].work_child_set) | set(self.nodes[j].work_child_set)-set([i]))
        self.nodes[i].work_parent_set = list(set(self.nodes[i].work_parent_set) | set(self.nodes[j].work_parent_set)-set([i]))


        self.nodes[j].node_clear()

        self.feature_mat[i][0]=self.nodes[i].work_duration
        self.feature_mat[i][1]=self.nodes[i].work_content
        self.feature_mat[i][2]=self.nodes[i].resource1
        self.feature_mat[i][3]=self.nodes[i].resource2
        self.feature_mat[i][4]=self.nodes[i].resource3
        self.feature_mat[i][5]=self.nodes[i].resource4
        self.feature_mat[i][6]=0
        self.feature_mat[i][7]=0
        self.feature_mat[i][8]=len(self.nodes[i].task_list)

        # Update the feature matrix of the merged node
        self.feature_mat[j][0]=-1
        self.feature_mat[j][1]=0
        self.feature_mat[j][2]=0
        self.feature_mat[j][3]=0
        self.feature_mat[j][4]=0
        self.feature_mat[j][5]=0
        self.feature_mat[j][6] = 1
        self.feature_mat[j][7] = 0
        self.feature_mat[j][8] = 0


    def legal_action_pairs(self):
        active_nodes = list(set(range(self.adj_mat_line_shape)) - set(self.random_node))

        work_packaging_constraints=np.zeros((self.adj_mat_line_shape,self.adj_mat_line_shape))

        # for node in self.nodes:
        #     if node.idx not in self.random_node:
        #         if node.condition=='not_start':
        #             pre_temp=[]
        #             suc_temp=[]
        #             for i in node.work_parent_set:
        #                 pre_temp=list(set(pre_temp).union(set(self.graph_predecessor(i))-set([i])))
        #             for i in node.work_child_set:
        #                 suc_temp=list(set(suc_temp).union(set(self.graph_successor(i))-set([i])))
        #             total_node=list(set(pre_temp).union(set(suc_temp)))
        #             total_node=list(set(active_nodes)-set(total_node)-set([node.idx]))
        #             for i in total_node:
        #                 if self.nodes[i].condition=='not_start' and i not in self.random_node:
        #                     work_packaging_constraints[node.idx][i]=1
        #             work_packaging_constraints[node.idx][node.idx]=1
        #     else:
        #         pass


        # This part can also do some optimization
        # For this part, some nodes can be instant nodes, and some edges can be also non-exist edges as an extra edge

        for node in self.nodes:
            if node.idx not in self.random_node:
                if node.condition == 'not_start':
                    temp_child = []
                    for index in node.child_nodes:
                        flag=True
                        for child in self.nodes[node.idx].work_child_set:
                            if index in self.nodes[child].work_child_set:
                                flag=False
                                break
                        if flag == True:
                            temp_child.append(index)


                    pre_temp1 = list(set(node.work_parent_set)-set(node.parent_nodes))
                    suc_temp1 = list(set(node.work_child_set)-set(temp_child))

                    total_node1 = list(set(pre_temp1).union(set(suc_temp1)))
                    total_node1 = list(set(active_nodes) - set(total_node1) - set([node.idx]))


                    for i in total_node1:
                        if self.nodes[i].condition == 'not_start' and i not in self.random_node:
                            work_packaging_constraints[node.idx][i] = 1

                    work_packaging_constraints[node.idx][node.idx] = 1

            else:
                continue

        return work_packaging_constraints







