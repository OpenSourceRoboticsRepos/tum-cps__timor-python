from itertools import islice
import random
import time
import unittest

import numpy as np
from timor.Module import ModulesDB
from timor.utilities import logging
from timor.configuration_search.AssemblyIterator import RandomIterator
from timor.configuration_search.LiuIterator import Science2019


class AssemblyIteratorTest(unittest.TestCase):
    """Test assembly iterators."""
    def setUp(self) -> None:
        self.modrob_db = ModulesDB.from_name('PROMODULAR')
        self.modrobgen2_db = ModulesDB.from_name('modrob-gen2')

    def test_liu_iterator(self):
        modrob_iterator = Science2019(self.modrob_db, min_dof=1, max_dof=3, max_links_between_joints=1)
        lots_of_assemblies = tuple(modrob_iterator)
        assembly_modules = tuple(assembly.internal_module_ids for assembly in lots_of_assemblies)
        self.assertEqual(len(modrob_iterator), 100548)
        self.assertEqual(len(lots_of_assemblies), len(modrob_iterator))  # custom len is correct
        self.assertEqual(len(lots_of_assemblies), len(set(assembly_modules)))

        # Check validity by converting the assemblies to a robot. Take a subsample only due to time constraints
        for assembly in lots_of_assemblies[::2000]:
            robot = assembly.to_pin_robot()

        j = 0
        stop_at = 20
        modrob_iterator.reset()
        # Another way to check there are valid robots
        for j, assembly in enumerate(modrob_iterator):
            robot = assembly.to_pin_robot()
            if j >= stop_at:
                break
        self.assertEqual(j, stop_at)  # Make sure we actually tested 100 samples

        with self.assertRaises(ValueError):
            # Make sure to prevent instantiating iterators where the preparations alone already take too long
            iterator = Science2019(self.modrob_db, max_dof=10, max_links_between_joints=5)

    def test_science_paper_liu(self):
        """
        Tests that this iterator really yields the same combinations as the ones in the science paper.
        Applies some fixes not really intended to do with this iterator, but necessary to get to the same combinations.
        This is mostly due to the domain knowledge applied by liu et al. which is specific to the schunk robot...
        """
        schunk_db = ModulesDB.from_name('IMPROV')
        not_in_paper = ('L7', 'L10', 'PB22', 'PB24')
        for module_name in not_in_paper:
            schunk_db.remove(schunk_db.by_name[module_name])
        iterator = Science2019(schunk_db, max_dof=6, max_links_after_last_joint=1)

        # The possible combination of powerballs is actually hard coded in the paper
        iterator.joint_combinations = (('21', '21', '23'), ('21', '21', '21'))
        real_links = {'4', '5', '14', '15'}  # No extensions

        def paper_compliant_combo(links: tuple[str]) -> bool:
            is_link = tuple(link for link in links if link in real_links)
            if len(is_link) != 1:
                return False
            if len(links) == 3:
                if links[1] not in real_links:
                    return False
            return True

        link_combinations_in_paper = tuple(link_combination for link_combination in iterator.link_combinations
                                           if paper_compliant_combo(link_combination))
        iterator.link_combinations = link_combinations_in_paper

        # Make the fixes from above work
        iterator.links_between_joints = iterator._identify_links_between_joints()
        iterator.augmented_end_effectors = tuple(aeef for aeef in iterator.augmented_end_effectors if not any(
            real_link in aeef for real_link in real_links))  # Only extensions are allowed before the end effector
        iterator.joint_combinations_for_base_eef = iterator._identify_base_chain_eef()
        iterator._current_joint_combination = iterator.joint_combinations[iterator.state.joints]
        iterator._current_num_joint_combinations = len(iterator.valid_joint_combinations)
        iterator._current_num_joint_modules = len(iterator.joint_combinations[iterator.state.joints])

        expected_num_assemblies = 32768  # Number taken from published MATLAB implementation
        self.assertEqual(len(iterator), expected_num_assemblies)

        i = 0
        for _ in iterator:
            i += 1
        self.assertEqual(i, expected_num_assemblies)  # Iterator really yields __len__ combinations

    def test_random_iterator_deterministic(self):
            """
            Test if produced assemblies from a RandomIterator are deterministic
            
            * after using reset()
            * after reinstantiating RandomIterator with the same seed
            * when returning to a previous state n assemblies after initialization
            """
            test_count_deterministic = 5
            test_seed = 123

            # test if two instances with same seed deterministic
            modrob_iterator_1 = RandomIterator(self.modrobgen2_db, min_dof=6, max_dof=8, seed=test_seed)
            modrob_iterator_2 = RandomIterator(self.modrobgen2_db, min_dof=6, max_dof=8, seed=test_seed)
            id_set_1 = []
            id_set_2 = []
            for _ in range(test_count_deterministic):
                assembly3 = next(modrob_iterator_1)
                assembly4 = next(modrob_iterator_2)
                id_set_1.append([inst.id for inst in assembly3.module_instances])
                id_set_2.append([inst.id for inst in assembly4.module_instances])

            self.assertListEqual(id_set_1, id_set_2)

            # test deterministic after reset()
            modrob_iterator_1.reset()

            # check if usage of random and np.random affects state of iterator
            _ = np.random.random()
            _ = random.randint(0, 1)

            id_set_3 = []
            for _ in range(test_count_deterministic):
                assembly = next(modrob_iterator_1)
                id_set_3.append([inst.id for inst in assembly.module_instances])
            self.assertListEqual(id_set_1, id_set_3)

            # test starting iterator some assemblies after initialization
            passed_assemblies = 2
            modrob_iterator_3 = RandomIterator(self.modrobgen2_db, min_dof=6, max_dof=8, seed=test_seed + passed_assemblies)
            id_set_4 = []
            for _ in range(test_count_deterministic - passed_assemblies):
                assembly5 = next(modrob_iterator_3)
                id_set_4.append([inst.id for inst in assembly5.module_instances])
            self.assertListEqual(id_set_4, id_set_1[-(test_count_deterministic - passed_assemblies):])

    def test_random_iterator(self):
        """
        Tests:

        * if iterator is as fast as in testing (specifically < 15s for 100 assemblies)
        * if iterator returns mostly unique asseblies when running for a while
        * if created assemblies can be converted to valid robot

            Was tested with the modrob-gen2 database.
        """
        #TODO add testing for all other module databases
        min_percentage_uniques = 0.98
        test_count_speed = 100
        timeout = 15
        timeout_per_assembly = 0.15

        modrob_iterator = RandomIterator(self.modrobgen2_db, min_dof=6, max_dof=8)

        # test total speed
        t0 = time.time()
        some_assemblies = list(islice(modrob_iterator, test_count_speed))
        logging.info(f"Created {test_count_speed} assemblies in {time.time() - t0} seconds.")
        self.assertLess(time.time() - t0, timeout, "Creating assemblies took too long.")

        # test speed per assembly
        modrob_iterator.reset()
        for _ in range(test_count_speed):
            t0 = time.time()
            next(modrob_iterator)
            self.assertLess(time.time() - t0, timeout_per_assembly, "Creating assemblies took too long.")

        # test uniqueness of assemblies and valid assemblies
        uniques = set()
        for assembly in some_assemblies:
            assembly.to_pin_robot()
            uniques.add(assembly.internal_module_ids)
        self.assertGreaterEqual(len(uniques), min_percentage_uniques * test_count_speed,
                                "Iterator produced a high number of duplicates.")


if __name__ == '__main__':
    unittest.main()
