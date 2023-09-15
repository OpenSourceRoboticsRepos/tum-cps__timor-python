from __future__ import annotations

import numpy as np
import pinocchio as pin
import timor.utilities.logging as logging
from datetime import datetime
from pathlib import Path
from typing import List, Type
from enum import Enum
from copy import deepcopy

from timor.Geometry import Geometry
from timor.Geometry import ComposedGeometry, Mesh
from timor.Geometry import ComposedGeometry, Geometry, _geometry_type2class
from timor.Module import AtomicModule, ModuleHeader
from timor.task.Obstacle import Obstacle
from timor.task.Constraints import *
from timor.Bodies import Body, Connector, Gender

from timor.utilities.jsonable import JSONable_mixin
from timor.utilities.transformation import Transformation
from timor.utilities.tolerated_pose import ToleratedPose
from timor.utilities.spatial import rotX, rotZ


class ObjectState(Enum):
    """Represent possible object states: picked and placed."""
    picked = 0
    placed = 1


class Object(JSONable_mixin): 
    """
    Object as described in Cobra documentation as Draft features.
    A robot is able to interact with an object, by picking and placing it. An object contains an obstacle and a module, representing its two states: picked and placed.
    """

    # parameters
    ROT_X = Transformation.from_rotation(rotX(np.pi)[:3, :3])
    diameter = 80 / 1000  # the diameter of generic_primitive_modules links [m]
    
    def __init__(self, object_id: str, grasp_pose: ToleratedPose, collision: Geometry, visual: Geometry = None, connectors: Iterable[Connector] = None, 
                 mass: float = 0, inertia: pin.Inertia = None, r_com: Transformation = None):  
        """Generate an Object:

        :param object_id: Unique identifier.
        :param grasp_pose: Pose defining where the object can be picked up / grasped from. Should be defined on top surface of the collision. ToleratedPose includes tolerance, which describes how the object can be picked up.
        :param collision: The collision geometry of the object.
        :param visual: The visual geometry of the object. Defaults to the collision geometry.
        :param connectors: The connectors used for the Module representation of the object. Default connectors work with six_axis_robot from geometric_primitive_modules.
        :param mass: optional mass as float.
        :param inertia: optional given as the matrix in the center of mass of the object in a frame aligned with the axis of the object.
        :param r_com: optional center of mass.
        """
        self._object_id = object_id 
        self._grasp_pose = grasp_pose
        self.collision: Geometry = collision
        self.visual: Geometry = visual if visual is not None else collision
        default_connectors = (
            Connector('Connector_for_' + 'ModuleOf' + self.object_id + ('_M' if i == 0 else '_F'),
                    body2connector=self.ROT_X if i == 0 else Transformation.from_translation([0, 0, self.grasp_pose.nominal.translation[2]]), 
                    gender=Gender.m if i == 0 else Gender.f,
                    connector_type='default' if i == 0 else 'eef', 
                    size=[self.diameter])
            for i in range(2))
        self.connectors = connectors if connectors is not None else default_connectors
        self.mass = mass 
        self.inertia: pin.Inertia = inertia
        self.r_com = r_com 
        
        #further variables
        self.now = datetime.now()
        self.object_state = ObjectState.placed
        
        # create obstacle instance representing this Object
        self._obstacle = Obstacle(self.object_id, self.collision, self.visual) 

        # for module: copy collision and visual but with pose at x=0,y=0,z=z_obj 
        collision_and_visual = []
        for geometry in [self.collision, self.visual]:
            # if it is a ComposedGeometry, set every composing geometries poses new
            if isinstance(geometry, ComposedGeometry):  
                new_geometries = []
                # set pose for evey composed geometry
                for composed_geometry in geometry.composing_geometries:
                    # keep the rotation of the composed_geometry and 
                    (_,_,z_obj) = geometry.placement.translation
                    pose = Transformation.from_roto_translation(composed_geometry.placement.rotation, [0, 0, z_obj]) 
                    # TODO BUG: objects module is wrongly rotated by 180deg around Z - thats why we rotate it here
                    pose = pose @ rotZ(np.pi) 
                    new_geometries.append(self.__new_geometry_with_pose__(composed_geometry, pose))
                collision_and_visual.append(ComposedGeometry(new_geometries))
            else:
                # TODO BUG:  tcp of robot is wrong when object is not being picked up from 0,0,0 but 0,0,z. tcp is still at z=0, not z=z
                (_,_,z_obj) = geometry.placement.translation
                # keep the rotation of the geometry  
                pose = Transformation.from_roto_translation(geometry.placement.rotation, [0, 0, z_obj])
                # TODO BUG: objects module is wrongly rotated by 180deg around Z - thats why we rotate it here
                pose = pose @ rotZ(np.pi) 
                collision_and_visual.append(self.__new_geometry_with_pose__(geometry, pose)) 
        self._module: AtomicModule = self.to_atomic_module(self.object_id, collision_and_visual[0], collision_and_visual[1], self.connectors) 
        
    @property
    def object_id(self):
        return self._object_id
    
    @property
    def grasp_pose(self):
        return self._grasp_pose
    
    @property
    def module(self):
        return self._module
    
    @property
    def state(self):
        return self.object_state
    
    @state.setter
    def state(self, new_state: ObjectState):
        self.object_state = new_state
    
    @property
    def obstacle(self):
        return self._obstacle
    
    @obstacle.setter
    def obstacle(self, obstacle):
        self._obstacle = obstacle
        
    def __new_geometry_with_pose__(self, geometry: Geometry, pose: Transformation = Transformation.from_translation([0, 0, 0])) -> Geometry:
        """ 
        Helper function used to create a new geometry with given the geomtris parameters, including adding 'package_dir' if geo is of type Mesh.
        :return new Geometry with the given pose, geometry if it is of type ComposedGeometry.
        """
        if isinstance(geometry, ComposedGeometry):
            logging.warning(f"def set_geometry_pose() cannot be used with Geometry type {type}, returning geometry.")
            return geometry
        geometry_class: Type[Geometry] = _geometry_type2class(geometry.type) 
        parameters = geometry.parameters   
        # if Mesh, parameters needs a extra package_dir 
        if isinstance(geometry, Mesh):
            parameters['package_dir'] = geometry.package_dir
        return geometry_class(parameters, pose, geometry.collision_geometry)   
    
    def to_atomic_module(self, object_id: str, collision: Geometry, visual: Geometry, connectors: List[Connector], module_header: ModuleHeader = None) -> AtomicModule:
        """Creates the module for the current object. Module header is optional, if noone specified default one is used."""
        default_module_header = ModuleHeader(ID='ModuleOf' + object_id,
                                    name='obstacleToModule',
                                    date=datetime(self.now.year,self.now.month, self.now.day),
                                    author=['Dominik Garstenauer'],
                                    email=['dominik.garstenauer@tum.de'],
                                    affiliation=['Technical University of Munich'])
        module_header = module_header if module_header is not None else default_module_header
        body = Body(object_id, collision, visual, connectors)  
        return AtomicModule(module_header, [body])

    def update_obstacle_placement(self, new_placement: Transformation):  
        """Updates the object with id object_id with a new_placement if the object is present in the task's objects."""
        parameters_collision = self.obstacle.collision.parameters
        parameters_visual  = self.obstacle.visual.parameters
        
        # get the package_dir, which is necessary if any obstacle in the task is a Mesh or composed of a Mesh 
        for geometry in [self.obstacle.collision, self.obstacle.visual]:
            if isinstance(geometry, Mesh):
                if geometry == self.obstacle.collision:
                        parameters_collision['package_dir'] = geometry.package_dir 
                if geometry == self.obstacle.visual:
                        parameters_visual['package_dir'] = geometry.package_dir 
            elif isinstance(geometry, ComposedGeometry):
                for composing_geometry in geometry.composing_geometries:
                    if isinstance(composing_geometry, Mesh):
                        if geometry == self.obstacle.collision:
                            parameters_collision['package_dir'] = composing_geometry.package_dir 
                        if geometry == self.obstacle.visual:
                            parameters_visual['package_dir'] = composing_geometry.package_dir 
                        break
                    
        new_collision = _geometry_type2class(self.obstacle.collision.type)(parameters_collision, new_placement) 
        new_visual = _geometry_type2class(self.obstacle.visual.type)(parameters_visual, new_placement)
        self.obstacle = Obstacle(self.obstacle.id, new_collision, new_visual, self.obstacle.name) 

    def to_json_data(self) -> Dict[str, Union[str, dict]]: 
        """
        Interface to write a list of geometry-dictionaries that is serializable to json.

        :return: A dictionary containing all Object info, also inlcuding module and obstacle representation
        """
        json_data = {}
        json_data["object_id"] = self.object_id
        json_data["grasp_pose"] = self.grasp_pose.to_json_data()
        json_data["collision"] = self.collision.serialized
        
        if self.visual: 
            json_data["visual"] = self.visual.serialized
                        
        if self.connectors: 
            json_data["connectors"] = [con.to_json_data() for con in sorted(self.connectors, key=lambda con: con.id)]
            
        if self.mass is not None:
            json_data["mass"] = str(self.mass)
             
        if self.inertia is not None:
            json_data["inertia"] = self.inertia #array -> to list 
             
        if self.r_com is not None:
            json_data["r_com"] = self.r_com.to_json_data() # vector
             
        json_data["obstacle"] = self.obstacle.to_json_data()
        json_data["state"] = "placed" if self.object_state == ObjectState.placed else "picked"
        
        return json_data
    
    @classmethod
    def from_json_data(cls, d: Dict, package_dir: Path): 
        """
        The dictionary will be modified in-place until empty (everything was parsed).
        :param package_dir: Package directory relative to which mesh file paths are defined
        :param d: A dictionary with relevant meta-information
        :return: An instantiated object
        """
        object_id = d['object_id']
        grasp_pose = ToleratedPose.from_json_data(d['grasp_pose'])
        collision_geometry = Geometry.from_json_data(d['collision'], package_dir=package_dir)
        visual_geometry = Geometry.from_json_data(d['visual'], package_dir=package_dir) if 'visual' in d else None
        connectors = [Connector.from_json_data(con) for con in d['connectors']] if 'connectors' in d else None
        mass = float(d['mass'])  if 'mass' in d else None  
        inertia = d['inertia'] if 'inertia' in d else None  #TODO??
        r_com =  Transformation.from_json_data(d.pop('r_com')) if 'r_com' in d else None 
            
        obj = cls(object_id=object_id, grasp_pose=grasp_pose, collision=collision_geometry, visual=visual_geometry, connectors=connectors, mass=mass, inertia=inertia, r_com =r_com)
       
        obj.state = ObjectState.placed if d["state"] == "placed" else ObjectState.picked   
        obj.obstacle = Obstacle.from_json_data({**d['obstacle'], **{'package_dir': package_dir}})  
        return obj
    
    def __str__(self) -> str:
        """The string representation of a object"""
        return f"Object: {self.object_id}"
    
    def __getstate__(self):
        """Return objects which will be pickled and saved."""
        return self.to_json_data() 

    def __setstate__(self, state):
        """Take object from parameter and use it to retrieve class state."""
        cpy = self.__class__.from_json_data(*state)
        self.__dict__ = cpy.__dict__

    def __deepcopy__(self, memodict={}):
        """Custom deepcopy for object class. Experimental, not tested!"""
        cpy = self.__class__(object_id= deepcopy(self._object_id), grasp_pose=deepcopy(self.grasp_pose), collision= deepcopy(self.collision))
        cpy.visual = deepcopy(self.visual)
        cpy.connectors = [deepcopy(c) for c in self.connectors]
        cpy.mass = deepcopy(self.mass)
        cpy.inertia = deepcopy(self.inertia)
        cpy.r_com = deepcopy(self.r_com)
        # further variables
        cpy.object_state = deepcopy(self.object_state)
        cpy.state = deepcopy(self.state)
        cpy._obstacle = deepcopy(self._obstacle)
        cpy._module = deepcopy(self._module)
        return cpy   