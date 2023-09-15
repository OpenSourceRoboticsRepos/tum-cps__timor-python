from __future__ import annotations

import os
import numpy as np
from datetime import datetime
from typing import List, Tuple, Dict
import random
import stl
from stl import mesh
from pathlib import Path
import time
import statistics
import scipy.stats as st
from abc import abstractmethod
from enum import Enum

from timor.task.CostFunctions import CostFunctionBase, CycleTime
from timor.Geometry import Mesh, Box
from timor.task.Obstacle import Obstacle
from timor.task.Constraints import *
from timor.utilities.transformation import Transformation
from timor.utilities.tolerated_pose import ToleratedPose
from timor.utilities.spatial import rotZ, rotY, rotX
from timor.task.Task import Task, TaskHeader
from timor.task.Goals import *
from timor.task.Obstacle import Obstacle
from timor.utilities.prebuilt_robots import get_six_axis_assembly

from mcs.optimize.Sampler import *
from timor.task.Object import Object
from mcs.MRRBenchmarkGeneration.TrajectoryPlanner import TrajectoryPlanner

class AssemblyMode(Enum):
    """Represents possible assembly modes: assembly or disassembly."""
    assembly = 1
    disassembly = 0


class TaskBoard(abc.ABC):
    """
    Abstract Base Class representing a NIST TaskBoard.  
    """
    
    def __init__(self, stl_path: Path, tb_file_name: str, base_placement):
        self._stl_path = stl_path
        self.tb_file_name = tb_file_name
        self._base_placement = base_placement 
        
        # kit tray positions are a fixed grid based on TB
        self.kit_tray_positions = self._create_object_grid()  
        random.shuffle(self.kit_tray_positions) # shuffle so chosen positions are "random"
        # assign kit tray positions to objects
        self._assigned_kit_tray_positions = [] 
        self.kit_tray_positions = self._assign_kit_tray_positions()
        
        # initialize tb positions
        self.tb_positions = self.assign_tb_positions()
        
        # create tb, kittray and all objects required for the TaskBoards assembly
        self.obstacle_tb: Obstacle = self.create_tb_obstacle(self.stl_path, self.tb_file_name )
        kittray = Box(parameters={'x': 0.68, 'y': 0.52, 'z': 0.005}, pose=Transformation.from_translation([0.2, 0.75, -0.003]))
        self.obstacle_kittray: Obstacle = Obstacle(ID='kit_tray_box', collision=kittray)
        
        # objects used for assembly - placed randomly on kit tray
        self._objects_assembly: List[Object] = self.create_objects(self.kit_tray_positions, self.stl_path, assembly_mode=AssemblyMode.assembly) 
        # objects used for disassembly - they are placed on the taskboard
        self._objects_disassembly: List[Object] = self.create_objects(self.tb_positions, self.stl_path, assembly_mode=AssemblyMode.disassembly) 
        
        # list of already assembled/chosen objects - used to not pick the same object twice
        self.chosen_items_assembly: List[Object] = [] 
        self.chosen_items_disassembly: List[Object] = [] 
        
    @property
    def stl_path(self):
        return self._stl_path
    
    @property
    def objects_assembly(self):
        """returns all objects, ready for assembly"""
        return self._objects_assembly
   
    @property
    def objects_disassembly(self):
        """returns all objects, ready for disassembly"""
        return self._objects_disassembly
    
    @property
    def taskboard_obstacle(self):
        return self.obstacle_tb
    
    @property
    def base_placement(self):
        return self._base_placement
    
    @base_placement.setter
    def base_placement(self, base_placement):
        """If base_placement is set (as ToleratedPose, != None), self.sample() adds a BasePlacement constraint to every returned Task."""
        self._base_placement = base_placement
    
    @abstractmethod
    def assign_tb_positions(self) -> Dict[str, Tuple[float, float, float]]:  
        """:return A dict, for each object contains the position where it can be placed based on the Task Board. Format is key: the name of the object, and value: a tuple of (X, Y, Z) positional values."""
        pass
    
    @abstractmethod
    def _create_goals_for_obstacle(self, object: Object, pick_pos, place_pos):
        """Creates all goals for this obstacle in order. Pick and Place positions are based on the specified TaskBoard."""
        pass   
     
    @abstractmethod    
    def create_tb_obstacle(self, stl_path, tb_file_name) -> Obstacle:
        pass
    
    @abstractmethod 
    def _create_object_grid(self):
        """Creates an array of x,y values that represent a grid of places where objects can be placed at on top of the kit tray."""
        pass
    
    def create_objects(self, positions: Dict[str, Tuple[float, float, float]] , stl_path, assembly_mode = AssemblyMode.assembly) -> List(Object):
        """
        Creates for each stl file at stl_path an object. 
        :param positions: a dictionary specifying for each name of an stl file its position.
        :return a list of objects 
        """
        # get all .stl object names for the assembly
        stl_file_names = []
        for path in os.listdir(stl_path):
            if os.path.isfile(os.path.join(stl_path, path)) and not path == self.tb_file_name and (path.endswith('.stl') or path.endswith('.STL')):
                stl_file_names.append(path)

        # generate and save all other assembly objects
        objects = []
        for file_name in stl_file_names:
            if assembly_mode == AssemblyMode.assembly:
                # for assembly, the object should be placed at z=0, bc stl files are snapped to the floor
                (x,y,_) = positions[file_name] 
                z = 0
                initial_pose = Transformation.from_translation([x, y, z]) 
            else:    
                # for disassembly we have to place the obj at the designated tb z
                (x,y,z) = positions[file_name] 
                initial_pose = Transformation.from_translation([x, y, z]) 
            # grasp pose is defined on top of the object (inital z placement + z_obj) 
            (_,_,z_obj) = self._get_stl_dimensions(self.stl_path, file_name) 
            # we rotate 180deg around z so that coordinate sys aligns with robot + the tolerance for picking the object is a default one
            grasp_pose = ToleratedPose(Transformation.from_translation([x, y, z + z_obj]) @ rotY(np.pi) , Tolerance.CartesianSpheric.default()) 
            collision = Mesh(dict(package_dir=Path(stl_path), file=file_name, scale=0.001), pose=initial_pose) 
            objects.append(Object(object_id=file_name, grasp_pose=grasp_pose, collision=collision))  
        return objects 
    
    def nist_benchmark(self, num_trials = 32, cost_function: CostFunctionBase = CycleTime(),
                           module_assembly_func = get_six_axis_assembly,   
                           show_visualization = False, prevent_initial_self_collision = False):
        """ Executes the NIST Benchmark for this taskboard according to instructions from: https://www.nist.gov/el/intelligent-systems-division-73500/robotic-grasping-and-manipulation-assembly/assembly.
            Summary: Executes per default 32 trials of each a full assembly and disassembly of the taskboard. 
            Then measures/calculates the the mean, standard deviation, and 95% confidence interval of the completion times, completion_time_including_overhead (which additionaly takes task, trajectory and robot creation into account), assembly and disassembly completion scores. 
            Also calculates Reliability accoring to NIST as the probability of successfully completing a task or sub-task.
        Args:
            num_trials are per default 32 each of a full assembly and disassembly of the taskboard.
            cost_function (CostFunctionBase, optional) Defaults to CycleTime() to measure exactly how long each task took.
            module_assembly_func (callable, optional): Function that takes no arguments and returns ModuleAssembly, used for TrajectoryPlanner and Solution. Defaults to get_six_axis_assembly.
            show_visualization (bool, optional): Activate this to enable the solutions visualization for every trial. Defaults to False as this will affect the measured completion_time!
            prevent_initial_self_collision (bool, optional): Activate this to prevent the robot from initially being in self collision. Defaults to False.
        """
        assembly_completion = []
        assembly_completion_time = []
        assembly_cost = []
        number_of_successful_assemblies = 0
        
        # 32 trials of taskboard assembly, for each iteration: try to assembly tb and save overall socre of valid tasks, numbers of tasks overall, sum of costs for each task, completion time (measured not by cost_func)
        for i in range(0,num_trials-1):   
            (valid_score, num_tasks, sum_cost, completion_time) = self.dis_or_assemble_taskboard(cost_function, AssemblyMode.assembly, module_assembly_func, show_visualization, prevent_initial_self_collision)
            # calc completion according to NIST formula
            assembly_completion.append((valid_score / num_tasks) * 100) 
            assembly_completion_time.append(completion_time)
            assembly_cost.append(sum_cost)
            # count number attempted full assemblies that were completely succesful
            if assembly_completion[i] == 100:
                number_of_successful_assemblies += 1
            
        # 32 trials of taskboard  disassembly, for each iteration: for each task save time and data 
        disassembly_completion = []
        disassembly_completion_time = []
        disassembly_cost = []
        number_of_successful_disassemblies = 0
        for i in range(0,num_trials-1):    
            (valid_score, num_tasks, sum_cost, completion_time) = self.dis_or_assemble_taskboard(cost_function, AssemblyMode.disassembly, module_assembly_func, show_visualization, prevent_initial_self_collision)
            # calc completion according to NIST formula
            disassembly_completion.append((valid_score / num_tasks) * 100) 
            disassembly_completion_time.append(completion_time)
            disassembly_cost.append(sum_cost)
            # count number attempted full disassemblies that were completely succesful
            if disassembly_completion[i] == 100:
                number_of_successful_disassemblies += 1
                
        # compute mean, standard deviation, 95% confidence interval of completion times, disassembly completion and assembly completion.
        print("================ NIST Assembly Results  ================")
        for i, data in enumerate([assembly_completion, assembly_cost, assembly_completion_time]):
            name = 'assembly_completion' if i == 0 else ('assembly_cost for cost function ' if i == 1 else 'assembly_completion_time')
            print(f">> Results for {name}:")
            print(f"data {data}:")
            print(f"Mean: {statistics.mean(data)}")    
            print(f"Standard deviation: {statistics.pstdev(data)}")  
            # if there is no variability, calculating confidence interval doesnt make sense and leads to (nan,nan)
            if st.sem(data) != 0:
                print(f"95% confidence interval of: {st.t.interval(alpha=0.95, df=len(data)-1, loc=np.mean(data), scale=st.sem(data))}")   
        # calculate Realiability
        reliability = self.calculate_reliability(m=number_of_successful_assemblies, n=num_trials) 
        msg = "Timemout, Reliability took longer than 30s to calculate!" if reliability is None else str(reliability)
        print(f"Reliability for 32 trials of TB Assembly with {number_of_successful_assemblies} successful_assemblies and CL 0.95 is: {msg}")
        
        print("================ NIST Disassembly Results ================")
        for i, data in enumerate([disassembly_completion, disassembly_cost, disassembly_completion_time]):
            name = 'disassembly_completion' if i == 0 else ('disassembly_cost for cost function ' if i == 1 else 'disassembly_completion_time')
            print(f">> Results for {name}:")
            print(f"data {data}:")
            print(f"Mean: {statistics.mean(data)}")   
            print(f"Standard deviation: {statistics.pstdev(data)}")  
            # if there is no variability, calculating confidence interval doesnt make sense and leads to (nan,nan)
            if st.sem(data) != 0:
                print(f"95% confidence interval of: {st.t.interval(alpha=0.95, df=len(data)-1, loc=np.mean(data), scale=st.sem(data))}") 
        # calculate Realiability
        reliability = self.calculate_reliability(m=number_of_successful_disassemblies, n=num_trials) 
        msg = "Timemout, Reliability took longer than 30s to calculate!" if reliability is None else str(reliability)
        print(f"Reliability for 32 trials of TB Disassembly with {number_of_successful_disassemblies} successful_assemblies and CL 0.95 is: {msg}")
    
    def dis_or_assemble_taskboard(self, cost_function: CostFunctionBase, assembly_mode= AssemblyMode.assembly, module_assembly_func = get_six_axis_assembly,   
                           show_visualization = False, prevent_initial_self_collision = False):
        """Call this function to do a full assembly of the taskboard, meaning for every object a task and solution will be created and validated.
            Assembly means that the objects are initially placed on a kittray next to the taskboard and the robot places them on the taskboard, such that afterwards the TB is fully assembled.
            Disassembly means that the objects are initially placed on the taskboard and the robot removes them from the taskboard, such that afterwards it is fully disassembled.
            
            For TaskBoard_NIST_4 and assembly the first sampled objects are always 'wireharness-at06_6s-1at06_6s_c-1.stl' and 'wireharness-at06_6s-3at06_6s_c-1.stl' as described by NIST instructions.
        Args:
            cost_function (CostFunctionBase) used for creating the Task. 
            assembly_mode (AssemblyMode) if set to AssemblyMode.assembly (default), this function performs a full assembly, if set to AssemblyMode.disassembly this func performs a full disassembly.
            module_assembly_func (callable, optional): Function that takes no arguments and returns ModuleAssembly, used for TrajectoryPlanner and Solution. Defaults to get_six_axis_assembly.
            show_visualization (bool, optional): Activate this to visualize the solution if it is valid. For TB4 it also visualizes the trajectory for the goal Follow. Defaults to False.
            prevent_initial_self_collision (bool, optional): Activate this to prevent the robot from initially being in self collision. Defaults to False.
        Returns:
           Tuple(int, int, float, float): (amount of valid assembly tasks, general amount of assembly tasks (which is equal to number of objects), sum of solutions costs (based on cost_function),  completion timemeasured time for whole assembly in seconds)
        """
        if show_visualization:
            vis_mode = input("If you want to only visualize the final task containing all successfully assembled objects, press 'x'. If you want to visualize each individual solution, press any key to start.")
        
        # reset already chosen items so that full dis/assembly takes place
        if assembly_mode == AssemblyMode.assembly:
            self.chosen_items_assembly = [] 
        else:   
            self.chosen_items_disassembly = [] 
            
        valid_score_overall = 0
        cost_overall = 0
        placed_objects = []
        viz = None
        start = time.time()
        
        for i in range(0, len(self.objects_assembly)):
            module_assembly = module_assembly_func()
            robot = module_assembly.to_pin_robot(base_placement=self.base_placement) 
            if prevent_initial_self_collision:
                robot.update_configuration(np.array([np.pi / 2] * 6)) # to prevent the robot from initially being in self collision
            
            task: Task = None
            # for assembly mode and TB4 the six_pin_objects should always be placed first 
            if isinstance(self, TaskBoard_NIST_4) and assembly_mode == AssemblyMode.assembly:
                six_pin_obj_1 = self._object_by_id('wireharness-at06_6s-1at06_6s_c-1.stl', objects=self.objects_assembly)
                six_pin_obj_3 = self._object_by_id('wireharness-at06_6s-3at06_6s_c-1.stl', objects=self.objects_assembly)
                if six_pin_obj_1 is not None and six_pin_obj_1 not in self.chosen_items_assembly: 
                    self.chosen_items_assembly.append(six_pin_obj_1)
                    task = self._create_task_for_object(six_pin_obj_1, assembly_mode=assembly_mode)
                elif six_pin_obj_3 is not None and six_pin_obj_3 not in self.chosen_items_assembly: 
                    self.chosen_items_assembly.append(six_pin_obj_3)
                    task = self._create_task_for_object(six_pin_obj_3, assembly_mode=assembly_mode)
                    
            # sample one random task
            task = self.sample(assembly_mode=assembly_mode) if task is None else task
            logging.debug(f"task choosen: {task.id}")
            
            # add previously placed objects as obstacles to taskboard
            for o in placed_objects:
                task.add_obstacle(o.obstacle)
           
            # create trajectory with TrajectoryPlanner (is adapted to solve Pick/Place Goals)
            trajectory = TrajectoryPlanner(task, robot, module_assembly_func(), trajectory_resolution=.01).solve() 
            
            # create and validate solution
            solution = Solution.SolutionTrajectory(trajectory, {'taskID': task.id}, task=task, assembly= module_assembly_func(), cost_function=cost_function, base_pose=self.base_placement)
            valid = solution.valid 
            logging.debug(f">> Solution for task {task.id} is {'valid' if valid else 'NOT valid'}.")
            
            # visualize if teh solution is valid and visualization is wanted
            if valid:
                placed_objects.append(solution.task.objects[0]) # save current object from task - we want to add it to the next task
                if show_visualization and vis_mode != 'x': 
                    viz = solution.visualize(viz)
                    # for TB4 the trajecotry of the follow goal is visualized additionally, since the TrajPlanner cannot solve Follow goals 
                    if isinstance(self, TaskBoard_NIST_4):
                        follow_goal = self.create_follow_goal(solution.task.objects[0], assembly_mode=assembly_mode)
                        if follow_goal is not None:
                            viz = task.visualize(viz)
                            follow_goal.visualize(viz)
                            input("Currently showing visualization of goal follow. Press any key to continue...")
                            viz.clean()
            else:
                if show_visualization:
                    print(f"Solution for task {task.id} is not valid, skipping visualization.")  
                
            # save data for evaluation of assembly
            cost_overall += solution.cost
            valid_score_overall += 1 if valid else 0
            
            if show_visualization and vis_mode == 'x' and i == len(self.objects_assembly) - 1:
                task.visualize()
                input("Showing visualization for the final task. Press any key to exit.")
            
        stop = time.time()    
        return (valid_score_overall, len(self.objects_assembly), cost_overall, (stop-start))
    
    def sample(self, assembly_mode=AssemblyMode.assembly) -> Task: 
        """
        :param assembly_mode, If set to AssemblyMode.assembly (default), returns a Task that represents a assembly operation (from kittray to TaskBoard). If AssemblyMode.disassembly returns a disassembly operation (from TaskBoard to kittray).
        :return Task for one randomly chosen dis-/asssembly operation, including constraints GoalOrderConstraint, AllGoalsFulfilled and BasePlacement if base_placement is not set to None.
        """
        #chooose random object
        object = self._choose_random_item(self.objects_assembly, self.chosen_items_assembly) if assembly_mode == AssemblyMode.assembly else self._choose_random_item(self.objects_disassembly, self.chosen_items_disassembly) 
        if object is None:
            logging.debug("No object left to sample!")   
            return None   
        else: 
            logging.debug("Object " + object.object_id + " was chosen.")
        return self._create_task_for_object(object, assembly_mode=assembly_mode)    
                   
    def _create_task_for_object(self, object: Object, assembly_mode = AssemblyMode.assembly) -> Task:
        """:returns a Task containing goals (dependend on assembly_mode), contraints, ostacles(TB, kittrayy) and object."""
        if assembly_mode == AssemblyMode.assembly:
            goals = self._create_goals_for_obstacle(object, pick_pos=object.grasp_pose.nominal.translation, place_pos=self.tb_positions[object.object_id])
        else:    
            # we want to create a goal that picks the object from the correct tb position (grasp pose) and places it at the kit_tray 
            (x, y, z) = self.kit_tray_positions[object.object_id]
            goals = self._create_goals_for_obstacle(object, pick_pos=object.grasp_pose.nominal.translation, place_pos=(x,y,0))
        # add constraints, BasePlacement only if base_placement is set
        constraints = [GoalOrderConstraint([goal.id for goal in goals]), AllGoalsFulfilled()] 
        if self.base_placement is not None:
            constraints.append(BasePlacement(ToleratedPose(self.base_placement)))
            
        return Task(self._generateHeader('Task_for_' + object.object_id), [self.obstacle_tb, self.obstacle_kittray], goals, constraints=constraints, objects=[object])
    
    def calculate_reliability(self, m, n, CL = 0.95, timeout_seconds = 30) -> float:
        """
        Calculates the Reliability according to NIST := "the probability of successfully completing a task or sub-task". Formula is F(m-1;n,PS) >= CL.
        :param m: is the number of successes.
        :param n: is the number of independent trials.
        :param CL: is the desired confidence level (CL). Defaults to 0.95.
        :param timeout_seconds: maximum allowable time in seconds for the calculation to run, if longer returns None. Defaults to 30s.
        :return: Reliability as float or None if timeout_seconds is exceeded.
        """     
        start_time = time.time()
        # initial guess for PS 
        PS_guess = 0.001
        delta = 0.0001  # A small increment for refining the guess

        while True:
            elapsed_time = time.time() - start_time

            if elapsed_time > timeout_seconds:
                return None  
            
            # calculate the cumulative distribution function (CDF) using the guess for PS
            CDF = st.binom.cdf(m - 1, n, PS_guess)

            # Check if the CDF is greater than or equal to the confidence level (CL)
            if CDF >= CL:
                return PS_guess
            else:
                # If not, increase the guess for PS
                PS_guess += delta
    
    def task_with_all_objects(self) -> Task: 
        """ :returns a Task containing all objects and goals from this TB."""
        goals = []
        obstacle_list = [self.obstacle_tb, self.obstacle_kittray]
        
        for object in self.objects_assembly:
            place_pos = self.tb_positions[object.object_id]
            goals += self._create_goals_for_obstacle(object, pick_pos=object.grasp_pose.nominal.translation, place_pos=place_pos)
                       
        task = Task(self._generateHeader('TB_all_objects_and_goals'), obstacle_list, goals, objects=self.objects_assembly)
        return task
    
    def _choose_random_item(self, objects: List[Object], chosen_items: List[Object]) -> Object:
        """Returns a random object from the list of objects, given all already chosen objects."""
        available_items = list(set(objects) - set(chosen_items))
        if len(available_items) == 0:
            return None
        random_item = random.choice(available_items)
        chosen_items.append(random_item)
        return random_item
    
    def _assign_kit_tray_positions(self) -> Dict[str, Tuple[float, float, float]]:
        """ For each object (:= for each stl file at stl_path) we assign a free kit tray position."""
        stl_file_names = []
        for path in os.listdir(self.stl_path):
            if os.path.isfile(os.path.join(self.stl_path, path)) and not path == self.tb_file_name and (path.endswith('.stl') or path.endswith('.STL')):
                stl_file_names.append(path)
        
        dict = {}
        for obj_name in stl_file_names:
            (x,y) = self._get_free_kit_tray_position()
            dict[obj_name] = (x,y,0)
        return dict
    
    def _get_free_kit_tray_position(self) -> Tuple[float, float]:
        """Returns a free, not already assigned, kit tray position (x,y)."""
        (x,y) = self.kit_tray_positions.pop()
        while (x, y) in self._assigned_kit_tray_positions:
            if not self.kit_tray_positions:
                raise ValueError("All kit tray positions have been assigned.")
            (x, y) = self.kit_tray_positions.pop()
        self._assigned_kit_tray_positions.append((x, y))
        return (x,y)
    
    def _object_by_id(self, object_id: str, objects: List[Object]) -> Object:
        """Returns first object with matching id, else None."""
        for obj in objects:
            if obj.object_id == object_id:
                return obj    
        return None
        
    def _get_stl_dimensions(self, stl_path, file_name) -> Tuple:
        '''Returns the X, Y and Z dimensions of an STL file in mm.'''
        stl_file = stl_path + "/" + file_name
        body = mesh.Mesh.from_file(stl_file)        
        minx = maxx = miny = maxy = minz = maxz = None
        for p in body.points:
            if minx is None:
                minx = p[stl.Dimension.X]
                maxx = p[stl.Dimension.X]
                miny = p[stl.Dimension.Y]
                maxy = p[stl.Dimension.Y]
                minz = p[stl.Dimension.Z]
                maxz = p[stl.Dimension.Z]
            else:
                maxx = max(p[stl.Dimension.X], maxx)
                minx = min(p[stl.Dimension.X], minx)
                maxy = max(p[stl.Dimension.Y], maxy)
                miny = min(p[stl.Dimension.Y], miny)
                maxz = max(p[stl.Dimension.Z], maxz)
                minz = min(p[stl.Dimension.Z], minz)
        return (maxx - minx) * 0.001, (maxy - miny) * 0.001, (maxz - minz) * 0.001

    def _generateHeader(self, taskID='NIST_Assembly_Benchmark') -> TaskHeader:
        """ Create a task header."""
        now = datetime.now()
        return TaskHeader(
            ID=taskID,
            tags=['NIST', 'benchmark', 'assembly'],
            date=datetime(now.year, now.month, now.day),
            author=['Dominik Garstenauer'],
            email=['dominik.garstenauer@tum.de'],
            affiliation=['Technical University of Munich']
        )
    
    
class TaskBoard_NIST_1(TaskBoard): 
    tb_width_length = 0.384 
    tb_height = 0.0052 
    
    def __init__(self, stl_path: Path, tb_file_name, base_placement = Transformation.from_translation([0.8, .3, 0.025]) @ rotZ(np.pi / 2) @ rotY(np.pi * 1.5)):
        """
        Set up NIST TaskBoard 1.
        :param stl_path is the Path to the .stl (lowercase!) recources including the TaskBoard and all other Assembly Objects
        :param tb_file_name is the file name of the TaskBoard .stl (lowercase!) file.
        :param base_placement: of robot. Set to None if you dont want to add a BasePLacement Constraint to sampled Tasks. Defaults to good placement for TB1 and TB4.
        """    
        super().__init__(stl_path, tb_file_name, base_placement)
        
    def sample(self, assembly_mode= AssemblyMode.assembly) -> Task: 
        return super().sample(assembly_mode)
    
    def _create_goals_for_obstacle(self, object: Object, pick_pos, place_pos) -> List[GoalBase]: 
        """
        For an object and its pick and place positions, creates the following goals: 1.Reach 2.Pick 3.Reach 4.Place.
        
        Reach goals in between pick and place are created to allow a seperated visualization of each goal. Therefore goals 1,2 and 3,4 have the same goal pose.
        Goal Poses are rotated around Y-axis by pi, so that goals are solved from above.
        """
        (x_pick, y_pick, z_pick) = pick_pos
        (x_place, y_place, z_place) = place_pos 
        
        # goal poses have to be rotated around Y so that goals are solved from above 
        # we use a default tolerance for picking
        tol_pose_pick = ToleratedPose(nominal=Transformation.from_translation([x_pick, y_pick, z_pick]) @ rotY(np.pi), tolerance=Tolerance.CartesianSpheric.default())  
        goal_reach1 = Reach(ID='reach1_' + object.object_id, goalPose=tol_pose_pick) 
        goal_pick = Pick(ID='pick_' + object.object_id, goalPose=tol_pose_pick, objectID=object.object_id) 
        
        # we use a specially specified tolerance via the objects id for placing
        tol_pose_place = ToleratedPose(nominal=Transformation.from_translation([x_place, y_place, z_place]) @ rotY(np.pi), tolerance=self.get_object_tolerance(object_id=object.object_id))  
        goal_reach2 = Reach(ID='reach2_' + object.object_id, goalPose=tol_pose_place) 
        goal_place = Place(ID='place_' + object.object_id, goalPose=tol_pose_place, objectID=object.object_id)  

        return [goal_reach1, goal_pick, goal_reach2, goal_place] 
        
    def create_tb_obstacle(self, stl_path: str, tb_file_name: str) -> Obstacle:
        """ 
        Creates an obstacle for the task boards stl file at path stl_path with name tb_file_name. Is positioned such that its upper left corner is at 0,0,0.
        """
        # since the stl file is centered around 0,0,0 we calc the dimensions and move it such that its upper left corner is at 0,0,0 
        dimensions = self._get_stl_dimensions(stl_path, tb_file_name)
        return Obstacle(ID='TaskBoard1', collision=Mesh(dict(package_dir=Path(stl_path), file=tb_file_name, scale=0.001),
                                                          pose=Transformation.from_translation([dimensions[0] / 2, dimensions[1] / 2, self.tb_height]))) 

    def _create_object_grid(self):
        x_values = [-0.05, 0.06, 0.17, 0.28, 0.39, 0.5] 
        y_values = [0.53, 0.63, 0.73, 0.83, 0.93]
        return [(x, y) for x in x_values for y in y_values]

    def assign_tb_positions(self) -> Dict[str, Tuple[float, float, float]]:
        """Returns all place positions based on the Task Board for all assembly objects. Format is a dict, with the key being the filename, and the value being a tuple of (X, Y, Z) values. """
        return {
                "gear_small.stl": (0.221449, 0.336824, 0.0051),
                "gear_medium.stl": (0.191449, 0.336824,0.0051), 
                "gear_large.stl": (0.141449, 0.336824, 0.0051),
                "rgocg4-50_round_4mm.stl": (0.191449, 0.0368242, -self.tb_height), 
                "rgocg8-50_8mm.stl": (0.116449, 0.0368242, -self.tb_height),
                "rgocg12-50_12mm.stl": (0.0414496, 0.261824, -self.tb_height),
                "rgocg16-50_16mm.stl": (0.266449, 0.261824, -self.tb_height),
                "ket4_square_4mm.stl": (0.191449, 0.186824, -self.tb_height), 
                "ket8_square_8mm.stl": (0.266449, 0.111824, -self.tb_height),
                "ket12_square_12mm.stl": (0.0412, 0.186824, -self.tb_height), 
                "ket16_square_16mm.stl": (0.0414496, 0.0368242, -self.tb_height),  
                "bnc_male.stl": (0.191, 0.104, 0.008), 
                "waterproof_male.stl": (0.116449, 0.186824, 0.0193), 
                "dsub_male.stl": (0.266449, 0.186824, 0.0393),  
                "usb_male.stl": (0.0414496, 0.111824, 0.0291),  
                "rj45_male.stl": (0.341449, 0.0388242, 0.016), 
                "m4_hex_nut.stl": (0.191449, 0.261824, 0),  
                "m8_hex_nut.stl": (0.0414496, 0.336824, 0), 
                "m12_hex_nut.stl": (0.266449, 0.0368242, 0),
                "m16_hex_nut.stl": (0.341449, 0.336824, 0)  
        }
        
    def get_object_tolerance(self, object_id: str) -> Tolerance: 
        """
        Returns the tolerance for an object used for placing. Some objects allow for a roation around the z-axis, while others only allow for a default spatial one.
        """        
        rotation_around_z_tolerance = Tolerance.RotationAxisAngle(n_x=(-0.001, 0.001),n_y=(-0.001, 0.001), n_z=(-1, 1), theta_r=(-np.pi, np.pi))
        tolerances_per_object = {
                "gear_small.stl": rotation_around_z_tolerance,
                "gear_medium.stl": rotation_around_z_tolerance,
                "gear_large.stl": rotation_around_z_tolerance,
                "rgocg4-50_round_4mm.stl": rotation_around_z_tolerance,
                "rgocg8-50_8mm.stl":rotation_around_z_tolerance,
                "rgocg12-50_12mm.stl":rotation_around_z_tolerance,
                "rgocg16-50_16mm.stl": rotation_around_z_tolerance,
                "ket4_square_4mm.stl": Tolerance.CartesianSpheric.default(),
                "ket8_square_8mm.stl": Tolerance.CartesianSpheric.default(),
                "ket12_square_12mm.stl": Tolerance.CartesianSpheric.default(),
                "ket16_square_16mm.stl":Tolerance.CartesianSpheric.default(),
                "bnc_male.stl": rotation_around_z_tolerance,
                "waterproof_male.stl": Tolerance.CartesianSpheric.default(),
                "dsub_male.stl": Tolerance.CartesianSpheric.default(),
                "usb_male.stl": Tolerance.CartesianSpheric.default(),
                "rj45_male.stl": Tolerance.CartesianSpheric.default(),
                "m4_hex_nut.stl": rotation_around_z_tolerance,
                "m8_hex_nut.stl": rotation_around_z_tolerance,
                "m12_hex_nut.stl": rotation_around_z_tolerance,
                "m16_hex_nut.stl": rotation_around_z_tolerance,
            }
        return tolerances_per_object[object_id]    
    
    
class TaskBoard_NIST_4(TaskBoard): 
    def __init__(self, stl_path: Path, tb_file_name, base_placement = Transformation.from_translation([0.8, .3, 0.025]) @ rotZ(np.pi / 2) @ rotY(np.pi * 1.5)):
        """
        Set up NIST TaskBoard 4.
        :param stl_path is the Path to the .stl (lowercase!) recources including the TaskBoard and all other Assembly Objects
        :param tb_file_name is the file name of the TaskBoard .stl (lowercase!) file.
        :param base_placement: of robot. Set to None if you dont want to add a BasePLacement Constraint to sampled Tasks. Defaults to good placement for TB1 and TB4.
        """    
        super().__init__(stl_path, tb_file_name, base_placement)
    
    def sample(self, assembly_mode= AssemblyMode.assembly) -> Task: 
        return super().sample(assembly_mode)

    def _create_goals_for_obstacle(self, object: Object, pick_pos, place_pos):
        """Creates all goals for this obstacle in order. Pick and Place positions are based on the TaskBoard.
           Does not include Follow Goal as it is not solvable by all Trajectory Planners.  
           Goal Poses are rotated around Y-axis by pi, so that goals are solved from above.
        """
        (x_pick, y_pick, z_pick) = pick_pos
        (x_place, y_place, z_place) = place_pos 
        
        tol_pose_pick = ToleratedPose(nominal=Transformation.from_translation([x_pick, y_pick, z_pick]) @ rotY(np.pi), tolerance=Tolerance.CartesianSpheric.default()) 
        goal_reach1 = Reach(ID='reach1_' + object.object_id, goalPose=tol_pose_pick) 
        goal_pick = Pick(ID='pick_' + object.object_id, goalPose=goal_reach1.goal_pose, objectID=object.object_id) 
            
        tol_pose_place = ToleratedPose(nominal=Transformation.from_translation([x_place, y_place, z_place]) @ rotY(np.pi), tolerance=Tolerance.CartesianSpheric.default())
        goal_reach2 = Reach(ID='reach2_' + object.object_id, goalPose=tol_pose_place) 
        goal_place = Place(ID='place_' + object.object_id, goalPose=goal_reach2.goal_pose, objectID=object.object_id)  
        
        return [goal_reach1, goal_pick, goal_reach2, goal_place]
    
    def create_follow_goal(self, object:Object, assembly_mode= AssemblyMode.assembly) -> GoalBase:
        """ Creates a follow goal for each object that models "wiring a cable" by following a trajectory as specified by NIST. 
            
            For the objects "wireharness-at06_6s-3at06_6s_c-1.stl" and "wireharness-at06_6s-1at06_6s_c-1.stl" no follow goal should be created, as they are placed first, thus None is returned.
            :return follow goal | None 
        """
            
        # for the initial placement of the 6_pin_objects, we do not wire a cable, so no follow goal
        if object.object_id == "wireharness-at06_6s-3at06_6s_c-1.stl" or object.object_id == "wireharness-at06_6s-1at06_6s_c-1.stl":
            return None 
        
        # otherwise, we "wire a cable" by modeling a trajectory -> to 6 pin , either left one ("1") or right one ("3")
        trajectory: Trajectory = None
        cable_routes = self.cable_routes()
        # get height of object and add a fixed offset to define starting z of traj
        (_,_,z) = self._get_stl_dimensions(stl_path=self.stl_path, file_name=object.object_id)
        z += 0.005 # traj should start above object by fixed amount
        # placepose is left bottom of taskboard 
        if object.object_id == "wireharness-at06_2s_led1220-2at06_2s_led1220_c-1.stl" or object.object_id == "wireharness-at06_2s_led1220-3at06_2s_led1220_c-1.stl":
            positions = ["ElasticRetainerVerticalLeft", "CornerPostBottomLeft","CornerPostBottomMiddlePoint", "ElasticRetainerHorizontalBottomRight",
             "ElasticRetainerHorizontalTopRight","CornerPostTopMiddlePoint", "CornerPostTopLeft"]
            poses = []  # store all poses for this trajectory
            (x,y,_) = self.tb_positions[object.object_id]
            poses.append(ToleratedPose(Transformation.from_translation([x,y,z])))  # first point of traj is the objects position
            for position in positions:
                (x,y,z_cable)= cable_routes[position].nominal.translation
                poses.append(ToleratedPose(Transformation.from_translation([x,y,z_cable])))
            (x,y,_) = self.tb_positions["wireharness-at06_6s-1at06_6s_c-1.stl"]  # end point of traj is the left 6 pin connector housing
            poses.append(ToleratedPose(Transformation.from_translation([x,y,z])))
            trajectory = Trajectory(pose=np.array(poses, dtype= ToleratedPose))
        
        # placepose right bottom of taskboard
        elif object.object_id == "wireharness-at06_2s_led1220-5at06_2s_led1220_c-1.stl" or object.object_id == "wireharness-at06_2s_led1220-4at06_2s_led1220_c-1.stl":
            positions = ["ElasticRetainerVerticalRight", "CornerPostBottomRight", "CornerPostBottomMiddlePoint", "ElasticRetainerHorizontalBottomRight",
             "ElasticRetainerHorizontalTopRight", "CornerPostTopMiddlePoint", "CornerPostTopRight"]
            poses = []  # store all poses for this trajectory
            (x,y,_) = self.tb_positions[object.object_id]
            poses.append(ToleratedPose(Transformation.from_translation([x,y,z]))) # first point of traj is the objects position
            for position in positions:
                (x,y,z_cable)= cable_routes[position].nominal.translation
                poses.append(ToleratedPose(Transformation.from_translation([x,y,z_cable])))
            (x,y,_) = self.tb_positions["wireharness-at06_6s-3at06_6s_c-1.stl"]
            poses.append(ToleratedPose(Transformation.from_translation([x,y,z]))) # end point of traj is the right 6 pin connector housing
            trajectory = Trajectory(pose=np.array(poses, dtype=ToleratedPose))
            
        # placepose middle left of taskboard 
        elif object.object_id == "wireharness-at06_2s_led1220-7at06_2s_led1220_c-1.stl":
            positions = ["ElasticRetainerHorizontalBottomLeft", "CornerPostBottomLeftMiddlePoint", "CornerPostBottomLeft", "CornerPostBottomMiddlePoint", "ElasticRetainerHorizontalBottomRight",
             "ElasticRetainerHorizontalTopRight","CornerPostTopMiddlePoint", "CornerPostTopLeft"]
            poses = []  # store all poses for this trajectory
            (x,y,_) = self.tb_positions[object.object_id]
            poses.append(ToleratedPose(Transformation.from_translation([x,y,z]))) # first point of traj is the objects position
            for position in positions:
                (x,y,z_cable)= cable_routes[position].nominal.translation
                poses.append(ToleratedPose(Transformation.from_translation([x,y,z_cable])))
            (x,y,_) = self.tb_positions["wireharness-at06_6s-1at06_6s_c-1.stl"]
            poses.append(ToleratedPose(Transformation.from_translation([x,y,z]))) # end point of traj is the left 6 pin connector housing
            trajectory = Trajectory(pose=np.array(poses, dtype= ToleratedPose))
            
        # placepose middle right of taskboard 
        elif object.object_id == "wireharness-at06_2s_led1220-6at06_2s_led1220_c-1.stl": 
            positions = ["ElasticRetainerHorizontalBottomLeft","CornerPostBottomLeftMiddlePoint", "CornerPostBottomLeft",  "CornerPostBottomMiddlePoint", "ElasticRetainerHorizontalBottomRight",
             "ElasticRetainerHorizontalTopRight", "CornerPostTopMiddlePoint", "CornerPostTopRight"]     
            poses = []  # store all poses for this trajectory
            (x,y,_) = self.tb_positions[object.object_id]
            poses.append(ToleratedPose(Transformation.from_translation([x,y,z]))) # first point of traj is the objects position
            for position in positions:
                (x,y,z_cable)= cable_routes[position].nominal.translation
                poses.append(ToleratedPose(Transformation.from_translation([x,y,z_cable])))
            (x,y,_) = self.tb_positions["wireharness-at06_6s-1at06_6s_c-1.stl"]
            poses.append(ToleratedPose(Transformation.from_translation([x,y,z]))) # route ends at left "6-pin connector housing"
            trajectory = Trajectory(pose=np.array(poses, dtype= ToleratedPose))
        else:
            logging.warning(f"Object {object.object_id} does not match with any of the base_names in TB4.assign_tb_positions(). Returning empty goal list.")
            return None
        
        trajectory = trajectory if assembly_mode else Trajectory(pose=trajectory.pose[::-1])
        return Follow(ID='follow_cable' + object.object_id, trajectory=trajectory)
       
    def create_tb_obstacle(self, stl_path: str, tb_file_name: str) -> Obstacle:
        return Obstacle(ID='TaskBoard1', collision=Mesh(dict(package_dir=Path(stl_path), file=tb_file_name, scale=0.001), pose=Transformation.from_translation([0, 0, -0.041]))) 
    
    def _create_object_grid(self):
        x_values = [0.1, 0.2, 0.3, 0.4] 
        y_values = [0.53, 0.63, 0.73]
        return [(x, y) for x in x_values for y in y_values]
    
    def assign_tb_positions(self) -> Dict[str, Tuple[float, float, float]]:  
        """Returns dict of all pick and place positions for Task Board4. Key is filename ending with _c-1.stl, value is (x,y,z) in mm. Measured from the top left corner (0,0,0). The NIST AR Tag is bottom middle."""
        positions = { 
            "wireharness-at06_6s-1at06_6s_c-1.stl": (0.038500, 0.0335, 0.004),  # "6-pin connector housing left"  
            "wireharness-at06_6s-3at06_6s_c-1.stl": (0.038500, 0.3488, 0.004),  # "6-pin connector housing right" 
            "wireharness-at06_2s_led1220-2at06_2s_led1220_c-1.stl": (0.288500, 0.0135,  0.004),  # 2-pin connector housing left top  
            "wireharness-at06_2s_led1220-3at06_2s_led1220_c-1.stl": (0.332500, 0.0135, 0.004),  # 2-pin connector housing left bottom 
            "wireharness-at06_2s_led1220-5at06_2s_led1220_c-1.stl": (0.288500, 0.369,  0.004),  # 2-pin connector housing right top 
            "wireharness-at06_2s_led1220-4at06_2s_led1220_c-1.stl": (0.332500, 0.369, 0.004),  # 2-pin connector housing right bottom  
            "wireharness-at06_2s_led1220-7at06_2s_led1220_c-1.stl": (0.1874, 0.114000,  0.004),  # 2-pin connector housing middle left 
            "wireharness-at06_2s_led1220-6at06_2s_led1220_c-1.stl": (0.1874, 0.158000,  0.004)  # 2-pin connector housing middle right 
        }
        return positions
    
    def get_object_tolerance(self, object_id: str) -> Tolerance: 
        """
        Returns the tolerance for an object used for placing. TB4 objects only allow for default tolerance.
        """        
        return Tolerance.CartesianSpheric.default()
    
    def cable_routes(self):
        """
        Poses on TB4 where cables should to be wired through.
        Return: Dict: key=pos_name_on_tb(check code), val=Tolerated """
        return {
            "CornerPostTopLeft": ToleratedPose(Transformation.from_translation([0.02, 0.181750, 0.013])),
            "CornerPostTopRight": ToleratedPose(Transformation.from_translation([0.02, 0.262000, 0.013])),
            "CornerPostTopMiddlePoint": ToleratedPose(Transformation.from_translation([0.02, 0.245, 0.013])),
            
            "CornerPostBottomLeft": ToleratedPose(Transformation.from_translation([0.33, 0.181750, 0.013])),
            "CornerPostBottomLeftMiddlePoint": ToleratedPose(Transformation.from_translation([0.33, 0.136000, 0.013])),
            "CornerPostBottomRight": ToleratedPose(Transformation.from_translation([0.33, 0.255250, 0.013])),
            "CornerPostBottomMiddlePoint": ToleratedPose(Transformation.from_translation([0.33, 0.225, 0.013])),

            "ElasticRetainerVerticalLeft": ToleratedPose(Transformation.from_translation([0.310500, 0.076000, 0.035])),
            "ElasticRetainerVerticalRight": ToleratedPose(Transformation.from_translation([0.310500, 0.306000, 0.035])),
            "ElasticRetainerHorizontalTopRight": ToleratedPose(Transformation.from_translation([0.0975, 0.236000, 0.035])),
            "ElasticRetainerHorizontalBottomRight": ToleratedPose(Transformation.from_translation([0.258500, 0.236000, 0.035])),
            "ElasticRetainerHorizontalBottomLeft": ToleratedPose(Transformation.from_translation([0.250500, 0.136000, 0.035]))
        }
