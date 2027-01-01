
import copy
import numpy as np
from env_wp_uu.Task_Ongoing import Node_Ongoing
import math

class Skip_res_executor(object):
    def __init__(self, jobdag):

        self.jobdag = jobdag

        # the list for work packages that do not make
        self.work_package_set = []

        # Fot the reward function
        self.work_package_cost = 50
        self.a1=0.8
        self.a2=0.8
        self.a3=1.2
        self.cash=0.001
        self.cash1=100

        # 时间信息
        self.walltime = 0

        # 原始资源矩阵，不会变
        self.original_resource_exec = copy.deepcopy(jobdag.resource_exec)
        self.resource_exec = copy.deepcopy(jobdag.resource_exec)


        # all the tasks that can be executed at a time step t
        self.runable_nodes_idx = self.ini_runable_nodes_idx()
        self.runable_nodes_idx_ws = self.ini_runable_nodes_idx()


        # the work packages that have been scheduled
        self.running_work_packages=[]

        # the work packages are running but maybe interrupted
        self.running_work_packages_uu = []


        #the noded that have been merged
        self.merged_nodes=[]
        self.done_nodes = []

        self.feature_mat = jobdag.feature_mat

        self.complete_node = 0
        self.complete_task = 0
        self.action_sequence = []

        self.resource_occupied = np.zeros(4)

        self.wp_nodes_connection = []


    def ini_runable_nodes_idx(self):
        adj_mat = np.array(self.jobdag.adj_mat)
        index = (adj_mat.sum(axis=0) == 0).nonzero()[0].tolist()
        return index


    # the action for our joint work package and scheduling problem
    def assign_task_ws(self, node_idx):
            assert node_idx in self.runable_nodes_idx_ws, 'can not assign input node idx'

            self.action_sequence.append(node_idx)
            self.running_work_packages.append(node_idx)
            self.wp_nodes_connection.append(node_idx)

            self.runable_nodes_idx_ws.remove(node_idx)

            node = self.jobdag.nodes[node_idx]
            node.start_time = self.walltime

            node_going = Node_Ongoing(node_idx, node, self.walltime)
            self.running_work_packages_uu.append(node_going)

            node.condition = 'running'
            self.feature_mat[node_idx][7] = 1
            self.feature_mat[node_idx][8] = 0

            self.resource_exec[0] -= node.resource1
            self.resource_exec[1] -= node.resource2
            self.resource_exec[2] -= node.resource3
            self.resource_exec[3] -= node.resource4

            self.resource_occupied[0] += node.resource1
            self.resource_occupied[1] += node.resource2
            self.resource_occupied[2] += node.resource3
            self.resource_occupied[3] += node.resource4



    def resource_interruption(self):
        for i in self.running_work_packages:
            self.jobdag.nodes[i].condition = 'interrupted'
            self.wp_nodes_connection.remove(i)
            self.runable_nodes_idx_ws.append(i)
            self.feature_mat[i][7] = 0
            self.feature_mat[i][8] = 1
            self.resource_occupied[0] -= self.jobdag.nodes[i].resource1
            self.resource_occupied[1] -= self.jobdag.nodes[i].resource2
            self.resource_occupied[2] -= self.jobdag.nodes[i].resource3
            self.resource_occupied[3] -= self.jobdag.nodes[i].resource4


        self.running_work_packages = []
        self.resource_exec = copy.deepcopy(self.jobdag.variant_data[self.walltime])

# By the way, the state of the nodes are not start (0,0), running (0,1), merged (1,0), done (1,1)
# We add an another status to illustrate the active or inactive status of the nodes in last position of the feature matrix

    def work_packaging(self, i, j):
        if i == j:
            self.work_package_set.append(i)
        else:
            self.merged_nodes.append(j)
            self.jobdag.node_merge(i, j, self.runable_nodes_idx)

            if j in self.runable_nodes_idx_ws:
                self.runable_nodes_idx_ws.remove(j)

            self.jobdag.nodes[i].completed_parent_nodes=[]
            for node_id in self.jobdag.nodes[i].parent_nodes:
                if self.jobdag.nodes[node_id].condition == 'done' or self.jobdag.nodes[node_id].condition == 'merged':
                    self.jobdag.nodes[i].completed_parent_nodes.append(node_id)


            if (i in self.runable_nodes_idx_ws and self.jobdag.nodes[i].parent_nodes != self.jobdag.nodes[
                i].completed_parent_nodes):
                self.runable_nodes_idx_ws.remove(i)


    # The improved method with one loop searching for the work packages
    def work_packaging_oneloop(self, i, j):
        if i == j:
            self.work_package_set.append(i)
        else:
            self.merged_nodes.append(j)
            self.wp_nodes_connection.append(j)
            self.jobdag.node_merge_oneloop(i, j)

            if j in self.runable_nodes_idx_ws:
                self.runable_nodes_idx_ws.remove(j)

            self.jobdag.nodes[i].completed_parent_nodes=[]
            for node_id in self.jobdag.nodes[i].parent_nodes:
                if self.jobdag.nodes[node_id].condition == 'done' or self.jobdag.nodes[node_id].condition == 'merged':
                    self.jobdag.nodes[i].completed_parent_nodes.append(node_id)

            if (i in self.runable_nodes_idx_ws and self.jobdag.nodes[i].parent_nodes != self.jobdag.nodes[
                i].completed_parent_nodes):
                self.runable_nodes_idx_ws.remove(i)



    def advance_time_ws(self):
        r_temp=0
        flag = False
        self.walltime += 1
        wait_remove_task = []

        self.resource_exec = copy.deepcopy(self.jobdag.variant_data[self.walltime])

        for wp in self.running_work_packages:
            self.feature_mat[wp][0] -= 1
            if self.feature_mat[wp][0] == 0:
                wait_remove_task.append(wp)


        if len(wait_remove_task) != 0:
            for task in wait_remove_task:
                for child_node in self.jobdag.nodes[task].child_nodes:
                    self.jobdag.nodes[child_node].completed_parent_nodes.append(task)

                self.running_work_packages.remove(task)

                for i in self.jobdag.nodes[task].child_nodes:
                    if set(self.jobdag.nodes[i].parent_nodes)==set(self.jobdag.nodes[i].completed_parent_nodes):
                        self.runable_nodes_idx_ws.append(i)


                self.jobdag.nodes[task].end_time = self.walltime
                for wp in self.running_work_packages_uu:
                    if wp.node_idx == task:
                        wp.end_time = self.walltime
                        wp.duration = self.walltime - wp.start_time
                        break

                self.done_nodes.append(task)
                self.jobdag.nodes[task].condition = 'done'
                # 返还资源
                # self.resource_exec[0] += self.jobdag.nodes[task].resource1
                # self.resource_exec[1] += self.jobdag.nodes[task].resource2
                # self.resource_exec[2] += self.jobdag.nodes[task].resource3
                # self.resource_exec[3] += self.jobdag.nodes[task].resource4

                self.resource_occupied[0] -= self.jobdag.nodes[task].resource1
                self.resource_occupied[1] -= self.jobdag.nodes[task].resource2
                self.resource_occupied[2] -= self.jobdag.nodes[task].resource3
                self.resource_occupied[3] -= self.jobdag.nodes[task].resource4

                # 将特征矩阵one hot编码设置为01(代表已完成)
                self.feature_mat[self.jobdag.nodes[task].idx][6] = 1
                self.feature_mat[self.jobdag.nodes[task].idx][7] = 1
                self.complete_node = len(self.merged_nodes)+len(self.done_nodes)
                self.complete_task += len(self.jobdag.nodes[task].task_list)

                r_temp -= ((self.jobdag.nodes[task].work_content) ** self.a1 + \
                           (self.jobdag.nodes[task].work_content) ** self.a2 + \
                           (self.jobdag.nodes[task].work_content) ** self.a3)/600
                # print("r_temp for wp part1:", ((self.jobdag.nodes[task].work_content) ** self.a1 + \
                #            (self.jobdag.nodes[task].work_content) ** self.a2 + \
                #            (self.jobdag.nodes[task].work_content) ** self.a3)/500)

                r_temp -= self.cash1 * self.jobdag.nodes[task].work_content * (1 - math.exp(-self.cash * (self.walltime)))/600

                # print("r_temp for wp part2:", self.cash1 * self.jobdag.nodes[task].work_content * (1 - math.exp(-self.cash * (self.walltime)))/600)
                ##### r_temp -= self.work_package_cost
                r_temp -= 1/3

            flag = True
        else:
            r_temp-=1/3
            flag = False



        self.resource_exec[0] -= self.resource_occupied[0]
        self.resource_exec[1] -= self.resource_occupied[1]
        self.resource_exec[2] -= self.resource_occupied[2]
        self.resource_exec[3] -= self.resource_occupied[3]

        # print("resource_exec:", self.resource_exec)
        # print("resource_occupied:", self.resource_occupied)
        # print("self.jobdag.variant_data[self.walltime]:", self.jobdag.variant_data[self.walltime])

        if any(exec < 0 for exec in self.resource_exec[:4]):
            self.resource_interruption()

        # print("after self.resource_exec:", self.resource_exec)

        return flag, r_temp







    def get_avail_action_agent(self):
        constraints=self.jobdag.legal_action_pairs()
        wp_constraints_feature = copy.deepcopy(constraints)
        temp_runable=copy.deepcopy(self.runable_nodes_idx_ws)
        temp_runable.sort()

        work_package_space=constraints[temp_runable]

        for i in range(len(work_package_space)):
            if  temp_runable[i] in self.work_package_set or self.jobdag.nodes[temp_runable[i]].condition == 'interrupted':
                work_package_space[i,:]=0
                continue
            else:
                for j in range(len(work_package_space[i])):
                    if j == temp_runable[i]:
                        work_package_space[i][j]=1
                    else:
                        if (work_package_space[i][j]==1 and j not in self.work_package_set \
                                    and self.jobdag.nodes[temp_runable[i]].resource1 + self.jobdag.nodes[j].resource1 <= self.jobdag.Lower_bound_resource[0] \
                                    and self.jobdag.nodes[temp_runable[i]].resource2 + self.jobdag.nodes[j].resource2 <= self.jobdag.Lower_bound_resource[1] \
                                    and self.jobdag.nodes[temp_runable[i]].resource3 + self.jobdag.nodes[j].resource3 <= self.jobdag.Lower_bound_resource[2] \
                                    and self.jobdag.nodes[temp_runable[i]].resource4 + self.jobdag.nodes[j].resource4 <= self.jobdag.Lower_bound_resource[3] \
                                    and temp_runable[i] not in self.running_work_packages):
                            work_package_space[i][j]=1
                        else:
                            work_package_space[i][j]=0

        schedule_constraints = np.zeros(self.jobdag.adj_mat_line_shape)


        for i in self.runable_nodes_idx_ws:
            if  (self.jobdag.nodes[i].resource1 <= self.resource_exec[0] and \
                self.jobdag.nodes[i].resource2 <= self.resource_exec[1] and\
                self.jobdag.nodes[i].resource3 <= self.resource_exec[2] and\
                self.jobdag.nodes[i].resource4 <= self.resource_exec[3]):
                schedule_constraints[i] = 1

        action_space = np.zeros(self.jobdag.adj_mat_line_shape)
        action_space[self.runable_nodes_idx_ws] = 1

        wp_contraints = np.vstack((action_space, work_package_space))

        return wp_contraints, schedule_constraints, wp_constraints_feature









