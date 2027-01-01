from env_wp_uu.jobdag_res import Jobdag_res
from env_wp_uu.Skip_res_executor import Skip_res_executor
import math
import numpy as np
from collections import namedtuple
import copy



class Skip_res_environment(object):
    def __init__(self, data_project, variant_data):

        self.graph=data_project
        self.variant_data=variant_data

        self.work_package_cost = 50
        self.a1=0.8
        self.a2=0.8
        self.a3=1.2
        self.cash=0.001
        self.cash1=100


        self.tep = namedtuple('state', ['adj_mat', 'feature_mat', 'resource_exec','original_reasource',
                                        'scheduling_constraints', 'wp_constraints','wp_nodes_connection','wp_matrix'])



    def reset(self):
        jobdag_res = Jobdag_res(self.graph, self.variant_data)
        self.executor = Skip_res_executor(jobdag_res)
        self.last_decision_time = 0
        self.global_objection=0
        self.global_reward=0

        self.original_reasource = copy.deepcopy(self.executor.original_resource_exec)
        wp_constraints, schedule_constraints, wp_matrix = self.executor.get_avail_action_agent()

        state = self.tep(self.executor.jobdag.adj_mat, self.executor.feature_mat, self.executor.resource_exec,self.original_reasource,
                          schedule_constraints, wp_constraints, self.executor.wp_nodes_connection,wp_matrix)

        return state


    def env_close(self):
        self.executor = None
        self.last_decision_time = 0
        self.global_objection = 0
        self.global_reward = 0
        self.original_reasource = None

    def seed(self, seed):
        pass

    def render(self):
        pass


    def step(self, action):
        # for the action applied including work packaging and assign task
        # this part the scheduling action

        # The action data structure is a dict
        # action = {resource: Boolean, task_active: int, task_passive: int}
        done=0
        r=0

        num_nodes=self.executor.jobdag.adj_mat_line_shape
        action_temp=copy.deepcopy(action)
        action = {}
        if action_temp<num_nodes:
            action['resource'] = True
            action['task_active'] = action_temp
            action['task_passive'] = -1
        else:
            action['resource'] = False
            action['task_active'] = (action_temp-num_nodes)//num_nodes
            action['task_passive'] = (action_temp-num_nodes)%num_nodes



        if action["resource"]==True:
            action_temp=int(action["task_active"])
            self.executor.assign_task_ws(action_temp)
        else:
            action_temp1=action["task_active"]
            action_temp2=action["task_passive"]

            self.executor.work_packaging_oneloop(action_temp1,action_temp2)
            if action_temp1==action_temp2:
                r+=0
                self.global_reward+=0
            else:
                # print("reward for scheduling part1:", self.work_package_cost/10)
                r+=self.work_package_cost/100
                self.global_reward+=self.work_package_cost/100
            # r += self.work_package_cost
            # self.global_reward += self.work_package_cost

        wp_constraints,schedule_constraints,wp_matrix = self.executor.get_avail_action_agent()


        while (np.all(wp_constraints[1:,:] ==0) and np.all(schedule_constraints ==0)):
            # print("no available action")

            if self.executor.complete_task == self.executor.jobdag.adj_mat_line_shape:
                done=1
                self.global_objection=self.episode_obj()
                break
            else:
                flag, reward =self.executor.advance_time_ws()
                r += reward
                self.global_reward += reward
                # while not flag:
                #     flag,reward =self.executor.advance_time_ws()
                #     r += reward
                #     self.global_reward += reward
                wp_constraints, schedule_constraints,wp_matrix = self.executor.get_avail_action_agent()
        self.original_reasource=copy.deepcopy(self.executor.jobdag.variant_data[self.executor.walltime])
        state = self.tep(self.executor.jobdag.adj_mat, self.executor.feature_mat, self.executor.resource_exec, self.original_reasource, schedule_constraints, wp_constraints, self.executor.wp_nodes_connection,wp_matrix)
        return state, r, done



    def episode_obj(self):
        obj=0
        if len(self.executor.done_nodes)==0:
            return 0
        else:
            obj+=len(self.executor.done_nodes)*self.work_package_cost
            for i in self.executor.done_nodes:
                obj+=((self.executor.jobdag.nodes[i].work_content) ** self.a1 + \
                      (self.executor.jobdag.nodes[i].work_content) ** self.a2 + \
                      (self.executor.jobdag.nodes[i].work_content) ** self.a3)

                obj+=self.cash1 * self.executor.jobdag.nodes[i].work_content * (
                        1 - math.exp(-self.cash * self.executor.jobdag.nodes[i].end_time))
            obj+=self.executor.walltime
            return obj


    def episode_individual(self):
        individual=[]
        wp=[]
        task_temp=[]
        resource1=[]
        resource2=[]
        resource3=[]
        resource4=[]
        start_time=[]
        end_time=[]
        if len(self.executor.done_nodes)==0:
            return individual
        else:
            for i in self.executor.done_nodes:
                task=[]
                wp.append(i)
                for j in range(len(self.executor.jobdag.nodes[i].task_list)):
                    task.append(self.executor.jobdag.nodes[i].task_list[j].task_idx)
                task_temp.append(task)
                resource1.append(self.executor.jobdag.nodes[i].resource1)
                resource2.append(self.executor.jobdag.nodes[i].resource2)
                resource3.append(self.executor.jobdag.nodes[i].resource3)
                resource4.append(self.executor.jobdag.nodes[i].resource4)
                start_time.append(self.executor.jobdag.nodes[i].start_time)
                end_time.append(self.executor.jobdag.nodes[i].end_time)

            individual.append(wp)
            individual.append(task_temp)
            individual.append(resource1)
            individual.append(resource2)
            individual.append(resource3)
            individual.append(resource4)
            individual.append(start_time)
            individual.append(end_time)

            return individual






























