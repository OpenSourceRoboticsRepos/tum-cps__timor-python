#!/usr/bin/env python3
# Author: Jonathan Külz
# Date: 17.05.22
from abc import ABC, abstractmethod
from collections.abc import Iterator
import numpy as np
import random
import time
from typing import Optional

from timor.Module import ModuleAssembly, ModulesDB
from timor.utilities.module_classification import ModuleType, get_module_type
from timor.utilities.prebuilt_robots import random_assembly


class AssemblyIterator(ABC, Iterator):
    """Abstract base class for a set of iterators that yield module assemblies.

    This is a base class for assembly iterators. An assembly iterator offers an iterator behavior that returns
    valid module assemblies (=robots) based on a set of rules (generator-specific + global rules) and the database.
    """

    def __init__(self, db: ModulesDB):
        """
        :param db: Module assemblies returned by __next__ will be based on this DB instance.
        """
        self._db: ModulesDB = db
        self.reset()

    def __iter__(self):
        """Iterators are self-iterable: https://peps.python.org/pep-0234/"""
        return self

    def __len__(self):
        """Subclasses that can determine the length without iterating through every element of self should do so"""
        return sum(1 for _ in self)  # Fastest method if there is no easy way of calculating the elements in self

    @abstractmethod
    def __next__(self) -> ModuleAssembly:
        """Implementing next defines how assemblies are built by the iterator"""

    @property
    def db(self) -> ModulesDB:
        """Wrapper property to avoid resetting the db"""
        return self._db

    @property
    @abstractmethod
    def state(self) -> any:
        """The state should suffice to deterministically determine the next element returned by self.__next__"""

    @abstractmethod
    def reset(self) -> None:
        """Should reset the iterator to the initial state"""


class RandomIterator(AssemblyIterator):
    """
    Iterator that returns random assemblies that are in the specified range of DOF.

    The assemblies start with a base module and end with an end-effector module. In between they alternate beween
    link and joint modules.
    """

    def __init__(self, db: ModulesDB, min_dof: int = 0, max_dof: int = 6, seed: Optional[int] = None, \
                 *, timeout: float = 2.0):
        """
        Instantiate iterator

        Initialized to a specific seed, the iterator will produce the exact same sequence of assemblies
        every time.

        :param db: Module assemblies returned by __next__ will be based on this DB instance
        :param dof: range of degrees of freedom for assemblies to be in
        :param timeout: max time to give the iterator to produce an assembly
        """
        module_types = {get_module_type(module) for module in db}
        if not all(x in module_types for x in [ModuleType.BASE, ModuleType.END_EFFECTOR,
                                               ModuleType.LINK, ModuleType.JOINT]):
            raise ValueError("Database does not contain at least one base, joint, link and end-effektor module")
        if seed is None:
            self._state = random.randint(0, 1000000)
        else:
            self._state = seed
        self.min_dof = min_dof
        self.max_dof = max_dof
        self.timeout = timeout
        self.n_produced = 0
        super().__init__(db)

    def __next__(self) -> ModuleAssembly:
        """Defines how assemblies are built."""
        dof = self.rng.integers(self.min_dof, self.max_dof, endpoint=True)
        t0 = time.time()
        while time.time() - t0 < self.timeout:
            assembly = random_assembly(dof, self._db, gen=self.rng)
            if get_module_type(assembly.module_instances[-1]) != ModuleType.END_EFFECTOR:
                # some assemblies are missing an end-effector -> redo
                continue
            if not assembly.nJoints == dof:
                raise RuntimeError
            self.n_produced += 1
            self.rng = np.random.default_rng(seed=self._state + self.n_produced)
            return assembly
        raise TimeoutError("Iterator could not create assembly before timeout.")

    @property
    def state(self) -> int:
        """
        Returns the current state.
        
        The seed initially set gets incremented by one after every successfully produced assembly and the random
        generator is reinstantiated with it. This enables returning to a state for debugging by knowing the initial
        seed and the number of times the generator has been used so far.
        """
        return self._state

    def reset(self) -> None:
        """
        Create a numpy generator using the current state as seed.

        The sequence of assemblies produced by the iterator after calling reset() will always be the same.
        """
        self.rng = np.random.default_rng(seed=self._state)
        self.n_produced = 0