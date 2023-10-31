class Lexicographic:
    """A class for comparing tuples lexicographically."""

    def __init__(self, *args):
        """Create a new Lexicographic object."""
        self.attr = tuple(args)

    def odd_count(self):
        """Return the number of odd numbers in the tuple."""
        return sum(1 for num in self.attr if num % 2 == 1)

    def prime_count(self):
        """Return the number of prime numbers in the tuple."""
        return sum(1 for num in self.attr if num > 1 and all(num % i != 0 for i in range(2, num)))

    def __lt__(self, other):
        """
        Return True if self < other, False otherwise.

        self < other if self has fewer odd numbers than other, or if they have the same number of odd numbers
        and self is lexicographically less than other.
        """
        # First preference: odd_count
        self_odd_count = self.odd_count()
        other_odd_count = other.odd_count()

        if self_odd_count > other_odd_count:
            return False
        elif self_odd_count < other_odd_count:
            return True

        # Second preference: prime_count
        self_prime_count = self.prime_count()
        other_prime_count = other.prime_count()

        if self_prime_count < other_prime_count:
            return True
        elif self_prime_count > other_prime_count:
            return False

        # Third preference: lexicographic order
        for a, b in zip(self.attr, other.attr):
            if a < b:
                return True
            elif a > b:
                return False

        # Fourth preference: length
        return len(self.attr) < len(other.attr)

    def __eq__(self, other):
        """Return True if self == other, False otherwise."""
        return self.attr == other.attr

    def __le__(self, other):
        """Return True if self <= other, False otherwise."""
        return self < other or self == other


if __name__ == '__main__':
    x = Lexicographic(1, 2, 3)
    y = Lexicographic(1, 2, 4)
    z = Lexicographic(1, 2, 3, 4)

    print(x <= y)
    print(x != y)
    print(x > y)
    print(x < z)
    print(y > z)
