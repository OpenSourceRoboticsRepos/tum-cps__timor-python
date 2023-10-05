from __future__ import annotations

import numpy as np
import datetime
import pinocchio as pin
import timor.utilities.logging as logging
from typing import Type, Iterable, Union, Dict
from enum import Enum
from copy import deepcopy

from timor.Geometry import ComposedGeometry, Geometry, _geometry_type2class
from timor.Module import AtomicModule, ModuleHeader
from timor.task.Obstacle import Obstacle
from timor.Bodies import Body, Connector, Gender, ConnectorSet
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
    A robot is able to interact with an object by picking and placing it.
    """

    def __init__(self,
                 object_id: str,
                 grasp_pose: ToleratedPose,
                 collision: Geometry,
                 visual: Geometry = None,
                 connectors: Iterable[Connector] = None,
                 inertia: pin.Inertia = pin.Inertia(0, np.zeros(3), np.zeros((3, 3)))):
        """Generate an Object:

        :param object_id: Unique identifier.
        :param grasp_pose: Defines where the obj can be grasped from incl tolerance.
        :param collision: The collision geometry of the object.
        :param visual: The visual geometry of the object. Defaults to the collision geometry.
        :param connectors: Used for the module of the obj. Default con for six_axis_rob (geo_primitives).
        :param inertia: Optional, matrix in the center of mass r_com of the obj incl mass, r_com, inertia.
        :note: The object is initially placed.
        """
        self._object_id = object_id
        self._grasp_pose = grasp_pose
        self.collision: Geometry = collision
        self.visual: Geometry = visual if visual is not None else collision

        # TODO z rotation is used to match rotation of objects & goals
        # z_grasp - z_obj is the true z dim of the obj, which is where the fem con should be
        z = self.grasp_pose.nominal.translation[2] - self.collision.placement.translation[2]
        fem_body2con = Transformation.from_translation([0, 0, z]) @ rotZ(np.pi)
        diameter = 80 / 1000  # the diameter of generic_primitive_modules links [m]
        default_connectors = (
            Connector('Con_for_Mod_of_' + self.object_id + ('_M' if i == 0 else '_F'),
                      body2connector=Transformation(rotX(np.pi)) if i == 0 else fem_body2con,
                      gender=Gender.m if i == 0 else Gender.f,
                      connector_type='default' if i == 0 else 'eef',
                      size=[diameter])
            for i in range(2))
        self.connectors = ConnectorSet(connectors) if connectors is not None else ConnectorSet(default_connectors)
        self.inertia: pin.Inertia = inertia

        # each object is initially placed
        self.object_state = ObjectState.placed

        # create obstacle instance representing this Object
        self._obstacle = Obstacle(self.object_id, self.collision, self.visual)

        # for module: copy collision and visual but with pose at x=0,y=0,z=0
        collision_and_visual = []
        for geometry in [self.collision, self.visual]:
            # if it is a ComposedGeometry, set every composing geometries poses new
            if isinstance(geometry, ComposedGeometry):
                new_geometries = []
                # set pose for evey composed geometry
                for composed_geometry in geometry.composing_geometries:
                    # keep the rotation of the composed_geometry
                    pose = Transformation.from_roto_translation(composed_geometry.placement.rotation, [0, 0, 0])
                    new_geometries.append(self._new_geometry_with_pose(composed_geometry, pose))
                collision_and_visual.append(ComposedGeometry(new_geometries))
            else:
                # keep the rotation of the geometry
                pose = Transformation.from_roto_translation(geometry.placement.rotation, [0, 0, 0])
                collision_and_visual.append(self._new_geometry_with_pose(geometry, pose))
        collision = collision_and_visual[0]
        visual = collision_and_visual[1]
        self._module = self._to_atomic_module(self.object_id, collision, visual, self.connectors, self.inertia)

    @property
    def object_id(self) -> str:
        """The unique id of an object."""
        return self._object_id

    @property
    def grasp_pose(self) -> ToleratedPose:
        """The pose from where the object can be grasped from."""
        return self._grasp_pose

    @property
    def module(self):
        """The module of the object."""
        return self._module

    @property
    def mass(self) -> float:
        """The mass of the body in [kg]"""
        return self.inertia.mass

    @property
    def r_com(self):
        """The center of mass."""
        return self.inertia.lever

    @property
    def obstacle(self) -> Obstacle:
        """The obstacle of the object."""
        return self._obstacle

    @property
    def state(self) -> ObjectState:
        """The objects state, either placed or picked."""
        return self.object_state

    def pick(self):
        """Sets object state to picked."""
        self.object_state = ObjectState.picked

    def place(self):
        """Sets object state to placed."""
        self.object_state = ObjectState.placed

    def _to_atomic_module(self, id: str, collision: Geometry, visual: Geometry, connectors,
                          inertia: pin.Inertia, module_header: ModuleHeader = None) -> AtomicModule:
        """Creates an atomic module with one body that contains collision, visual, connectors, inertia.

        :note: module_header is optional, if not specified default one is used.
        """
        default_module_header = ModuleHeader(ID='ModuleOf' + id, name='module_of_object',
                                             date=datetime.date.today())
        module_header = module_header if module_header is not None else default_module_header
        body = Body(id, collision, visual, connectors, inertia=inertia)
        return AtomicModule(module_header, [body])

    def _new_geometry_with_pose(self, geometry: Geometry,
                                pose: Transformation = Transformation.neutral()) -> Geometry:
        """
        Helper function used to create a new geometry with given the geometries parameters.

        :note: Returns the given 'geometry' if it is of type ComposedGeometry
        :return: new Geometry with the given pose
        """
        if isinstance(geometry, ComposedGeometry):
            logging.warning(f"def set_geometry_pose() cannot be used with Geometry type {type}, returning geometry.")
            return geometry
        geometry_class: Type[Geometry] = _geometry_type2class(geometry.type)
        return geometry_class(geometry.parameters, pose, geometry.collision_geometry)

    def update_obstacle_placement(self, new_placement: Transformation):
        """Updates the object with id object_id with a new_placement if the object is present in the task's objects."""
        parameters_collision = self.obstacle.collision.parameters
        parameters_visual = self.obstacle.visual.parameters
        new_collision = _geometry_type2class(self.obstacle.collision.type)(parameters_collision, new_placement)
        new_visual = _geometry_type2class(self.obstacle.visual.type)(parameters_visual, new_placement)
        self._obstacle = Obstacle(self.obstacle.id, new_collision, new_visual, self.obstacle.name)

    def to_json_data(self) -> Dict[str, Union[str, dict]]:
        """
        Interface to write a list of geometry-dictionaries that is serializable to json.

        :return: A dictionary containing all Object info, also inlcuding module and obstacle representation
        """
        json_data = {
            'object_id': self.object_id,
            'grasp_pose': self.grasp_pose.to_json_data(),
            'collision': self.collision.serialized
        }

        if self.visual:
            json_data["visual"] = self.visual.serialized

        if self.connectors:
            json_data["connectors"] = [con.to_json_data() for con in sorted(self.connectors, key=lambda con: con.id)]

        if self.mass is not None:
            json_data["mass"] = self.mass

        if self.inertia is not None:
            json_data["inertia"] = self.inertia.inertia.tolist()

        if self.r_com is not None:
            json_data["r_com"] = self.inertia.lever.tolist()

        json_data["obstacle"] = self.obstacle.to_json_data()
        json_data["module"] = self.module.to_json_data()
        json_data["state"] = "placed" if self.object_state == ObjectState.placed else "picked"

        return json_data

    @classmethod
    def from_json_data(cls, d: Dict[str, Union[str, dict]], *args, **kwargs) -> Object:
        """
        Takes a json geometry specification and returns the according Object.

        The dictionary will be modified in-place until empty (everything was parsed).
        :param d: A dictionary with relevant meta-information
        :return: An instantiated object
        """
        object_id = d['object_id']
        grasp_pose = ToleratedPose.from_json_data(d['grasp_pose'])
        collision_geometry = Geometry.from_json_data(d['collision'])
        visual_geometry = Geometry.from_json_data(d['visual']) if 'visual' in d else None
        connectors = [Connector.from_json_data(con) for con in d['connectors']] if 'connectors' in d else None
        inertia = pin.Inertia(float(d.pop('mass')),
                              np.array(d.pop('r_com'), dtype=float),
                              np.asarray(d.pop('inertia'), dtype=float))

        obj = cls(object_id=object_id, grasp_pose=grasp_pose, collision=collision_geometry,
                  visual=visual_geometry, connectors=connectors, inertia=inertia)

        if d["state"] == "placed":
            obj.place()
        else:
            obj.pick()
        obj._obstacle = Obstacle.from_json_data(d['obstacle'])
        obj._module = AtomicModule.from_json_data(d['module'])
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
        cpy = self.__class__(object_id=deepcopy(self._object_id), grasp_pose=deepcopy(self.grasp_pose),
                             collision=deepcopy(self.collision))
        cpy.visual = deepcopy(self.visual)
        cpy.connectors = [deepcopy(c) for c in self.connectors]
        cpy.inertia = deepcopy(self.inertia)
        # further variables
        cpy.object_state = deepcopy(self.object_state)
        cpy.state = deepcopy(self.state)
        cpy._obstacle = deepcopy(self.obstacle)
        cpy._module = deepcopy(self.module)
        return cpy

    def __eq__(self, other):
        """Compare two objects by their ID, geometry, module, connectors, grasppose and state."""
        if not isinstance(other, Object):
            return NotImplemented
        return (self.object_id == other.object_id and self.collision == other.collision
                and self.visual == other.visual and self.connectors == other.connectors
                and self.grasp_pose == other.grasp_pose and self.module == other.module
                and self.state == other.state)

    def __hash__(self):
        """The ID is sufficient to hash an object"""
        return hash(self.object_id)
