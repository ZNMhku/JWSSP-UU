import numpy as np
from env_wp_uu.task import *
import copy
import networkx as nx
from collections import deque
# 定义work pacakge的类
# 节点的属性有 1. work content 2.resource  3.duration  4. 前任节点列表  5. 后继节点列表 6. 是否在调度 7. 是否已经完成
class Node(object):
    def __init__(self, idx, task):
        # The self property of the node
        self.idx = idx
        self.task_list = []

        self.work_content = task.task_content
        self.work_duration = task.task_duration

        # work package scheduling related
        self.resource1 = task.resource1
        self.resource2 = task.resource2
        self.resource3 = task.resource3
        self.resource4 = task.resource4

        # work package related
        self.parent_nodes = task.task_parent_nodes
        self.child_nodes = task.task_child_nodes

        # the successor and predecessor set of the work package
        self.work_parent_set = task.task_parent_set
        self.work_child_set = task.task_child_set

        # The initial setting of the work package
        self.task_list.append(task)
        self.completed_parent_nodes = []

        # Five conditions：'running' 'done' 'not_start' 'merged' 'waiting'
        # Waiting means the resource disruption and the work package is waiting
        # In this work, we do not consider the regrouping of the tasks.
        self.condition = 'not_start'


        # Record the start time and end time of the work package
        self.start_time = None
        self.end_time = None


        # The adjacency matrix of the subgraph
        self.adj_mat_subnode = None



        # Not sure if the status can be applied
        self.if_could_run = None
        self.if_need_check = None
        self.descendant_nodes = []
        self.unlocked_parent_nodes = []


    # This is the code for searching the runnable task that grouped in current work package
    # From the initial runnable task, we can search the runnable task step by step



    # The original restruction of the work packa
    def search_runable_task(self, task_id, task_list_idx, done_task_list, tasks):
        runnable_task = []
        task_temp = None
        for task in tasks:
            if task.task_idx == task_id:
                task_temp = task

        if task_id in task_list_idx and all(item in done_task_list for item in task_temp.task_parent_nodes):
            runnable_task.append(task_id)
            return list(set(runnable_task))

        elif task_id in task_list_idx and not all(item in done_task_list for item in task_temp.task_parent_nodes):
            return list(set(runnable_task))

        elif task_id not in task_list_idx:
            if task_temp and task_temp.task_child_nodes:
                for child in task_temp.task_child_nodes:
                    runnable_task.extend(self.search_runable_task(child, task_list_idx, done_task_list, tasks))
            return list(set(runnable_task))

    def node_add_node(self, node, lag_time, adj_mat_node, initial_runnable_task, tasks, resource_exec):
        temp_task_list = copy.deepcopy(self.task_list)
        self.task_list=temp_task_list+node.task_list

        task_list_idx=[]
        for task in self.task_list:
            task_list_idx.append(task.task_idx)


        done_task_list=[item for item in np.arange(0,len(adj_mat_node),1).tolist() if item not in task_list_idx]
        runnable_task=[]

        for i in initial_runnable_task:
            runnable_task.extend(self.search_runable_task(i, task_list_idx, done_task_list, tasks))

        runnable_task=list(set(runnable_task))

        running_task_dict={}
        resource1_dict={}
        resource2_dict={}
        resource3_dict={}
        resource4_dict={}

        clock=0

        temp_resource1=0
        temp_resource2=0
        temp_resource3=0
        temp_resource4=0

        temp=copy.deepcopy(runnable_task)
        for i in runnable_task:
            for task in self.task_list:
                if task.task_idx == i:
                    running_task_dict.update({i: task.task_duration})
                    temp.remove(i)
                    temp_resource1+=task.resource1
                    temp_resource2+=task.resource2
                    temp_resource3+=task.resource3
                    temp_resource4+=task.resource4

        runnable_task=temp

        resource1_dict.update({clock:temp_resource1})
        resource2_dict.update({clock:temp_resource2})
        resource3_dict.update({clock:temp_resource3})
        resource4_dict.update({clock:temp_resource4})



        while len(done_task_list)!=len(adj_mat_node):

            clock+=1

            for i in list(running_task_dict.keys()):
                running_task_dict[i]-=1
                if running_task_dict[i]==0:
                    done_task_list.append(i)
                    running_task_dict.pop(i)
                    for task in tasks:
                        if task.task_idx==i:
                            for child in task.task_child_nodes:
                                runnable_task.extend(self.search_runable_task(child, task_list_idx, done_task_list,tasks))

                            temp=copy.deepcopy(runnable_task)
                            for j in runnable_task:
                                for task_child in tasks:
                                    if (task_child.task_idx==j and temp_resource1+task_child.resource1<=resource_exec[0]
                                            and temp_resource2+task_child.resource2<=resource_exec[1]
                                            and temp_resource3+task_child.resource3<=resource_exec[2]
                                            and temp_resource4+task_child.resource4<=resource_exec[3]):
                                        running_task_dict.update({j:task_child.task_duration-lag_time[i+1][j+1]})
                                        temp.remove(j)

                                        temp_resource1 += task_child.resource1
                                        temp_resource2 += task_child.resource2
                                        temp_resource3 += task_child.resource3
                                        temp_resource4 += task_child.resource4
                                        for t in range(int(clock-lag_time[i+1][j+1]), clock):
                                            resource1_dict.update({t:temp_resource1})
                                            resource2_dict.update({t:temp_resource2})
                                            resource3_dict.update({t:temp_resource3})
                                            resource4_dict.update({t:temp_resource4})
                                    elif task_child.task_idx==j:
                                        running_task_dict.update({j:task_child.task_duration})
                                        temp.remove(j)
                                        temp_resource1 += task_child.resource1
                                        temp_resource2 += task_child.resource2
                                        temp_resource3 += task_child.resource3
                                        temp_resource4 += task_child.resource4

                            runnable_task=temp
                            temp_resource1-=task.resource1
                            temp_resource2-=task.resource2
                            temp_resource3-=task.resource3
                            temp_resource4-=task.resource4

                            resource1_dict.update({clock: temp_resource1})
                            resource2_dict.update({clock: temp_resource2})
                            resource3_dict.update({clock: temp_resource3})
                            resource4_dict.update({clock: temp_resource4})

        self.resource1=max(resource1_dict.values())
        self.resource2=max(resource2_dict.values())
        self.resource3=max(resource3_dict.values())
        self.resource4=max(resource4_dict.values())

        self.work_duration=clock



        for task in node.task_list:
            self.work_content += task.task_content

    # The improved sreaching method with just one-loop method
    def sreach_successors(self, G, node, subset):
        successors = list(G.successors(node))
        if len(successors) == 0:
            return []
        else:
            temp_set = []
            for successor in successors:
                if successor not in subset:
                    temp_set.extend(self.sreach_successors(G, successor, subset))
                else:
                    temp_set.append(successor)
            return temp_set

    def shortest_time_and_peak_resource(self, G, node_input, lag_time, tasks, resource_exec):

        temp_task_list = copy.deepcopy(self.task_list)
        self.task_list=temp_task_list+node_input.task_list

        node_list=list(G.nodes)
        subset = []

        for task in self.task_list:
            subset.append(task.task_idx)

        adj_matrix_wp = np.zeros((len(node_list), len(node_list)))

        front_node = []
        flag = True

        for node in node_list:
            if G.in_degree(node) == 0:
                front_node.append(node)

        while flag:
            if len(front_node) == 0:
                flag = False
                break
            else:
                temp_front_node = copy.deepcopy(front_node)
                for node in temp_front_node:
                    if node in subset:
                        temp_set = self.sreach_successors(G, node, subset)
                        if len(temp_set) == 0:
                            front_node.remove(node)
                            continue
                        else:
                            for i in temp_set:
                                front_node.append(i)
                                adj_matrix_wp[node][i] = 1
                        front_node.remove(node)
                    else:
                        temp_successors = self.sreach_successors(G, node, subset)
                        front_node.remove(node)
                        for successor in temp_successors:
                            front_node.append(successor)


        index_delete = np.setdiff1d(range(len(node_list)), subset)

        adj_matrix_wp = np.delete(adj_matrix_wp, index_delete, axis=0)
        adj_matrix_wp = np.delete(adj_matrix_wp, index_delete, axis=1)

        self.adj_mat_subnode = adj_matrix_wp

        subset.sort()
        subgraph = nx.from_numpy_array(adj_matrix_wp, create_using=nx.DiGraph)

        ready_nodes = deque()
        in_progress = []
        completed = set()
        current_time = 0
        peak_resource1 = 0
        peak_resource2 = 0
        peak_resource3 = 0
        peak_resource4 = 0

        for node in range(len(subset)):
            if subgraph.in_degree(node) == 0:
                ready_nodes.append(node)
                in_progress.append([node, tasks[subset[node]].task_duration])

        # The simulation of the scheduling process of the work package
        while in_progress:
            current_time += 1
            for task in in_progress:
                task[1] -= 1

            current_resource1 = sum(tasks[subset[node]].resource1 for node, _ in in_progress)
            current_resource2 = sum(tasks[subset[node]].resource2 for node, _ in in_progress)
            current_resource3 = sum(tasks[subset[node]].resource3 for node, _ in in_progress)
            current_resource4 = sum(tasks[subset[node]].resource4 for node, _ in in_progress)

            for node, remaining in in_progress[:]:
                if remaining == 0:
                    for successor in subgraph.successors(node):
                        if all(pred in completed for pred in subgraph.predecessors(successor)):
                            if (current_resource1+tasks[subset[successor]].resource1<=resource_exec[0]
                                    and current_resource2+tasks[subset[successor]].resource2<=resource_exec[1]
                                    and current_resource3+tasks[subset[successor]].resource3<=resource_exec[2]
                                    and current_resource4+tasks[subset[successor]].resource4<=resource_exec[3]):
                                in_progress.append([successor, tasks[subset[successor]].task_duration-lag_time[subset[node]+1][subset[successor]+1]])

                                current_resource1 = sum(tasks[subset[node]].resource1 for node, _ in in_progress)
                                current_resource2 = sum(tasks[subset[node]].resource2 for node, _ in in_progress)
                                current_resource3 = sum(tasks[subset[node]].resource3 for node, _ in in_progress)
                                current_resource4 = sum(tasks[subset[node]].resource4 for node, _ in in_progress)

            for node, remaining in in_progress[:]:
                if remaining == 0:
                    in_progress.remove([node, remaining])
                    completed.add(node)

            peak_resource1 = max(peak_resource1, current_resource1)
            peak_resource2 = max(peak_resource2, current_resource2)
            peak_resource3 = max(peak_resource3, current_resource3)
            peak_resource4 = max(peak_resource4, current_resource4)


        self.resource1 = peak_resource1
        self.resource2 = peak_resource2
        self.resource3 = peak_resource3
        self.resource4 = peak_resource4

        self.work_duration = current_time

        for task in node_input.task_list:
            self.work_content += task.task_content


    def node_clear(self):
        # All the states should be resette and the work package calss is empty
        self.task_list = []
        self.work_content = 0
        self.work_duration = 0
        self.resource1 = 0
        self.resource2 = 0
        self.resource3 = 0
        self.resource4 = 0
        self.parent_nodes = []
        self.child_nodes = []
        self.work_parent_set = []
        self.work_child_set = []
        self.descendant_nodes = []
        self.completed_parent_nodes = []
        self.unlocked_parent_nodes = []
        self.condition = 'merged'
        self.if_could_run = None
        self.if_need_check = None
        self.start_time = None
        self.end_time = None










