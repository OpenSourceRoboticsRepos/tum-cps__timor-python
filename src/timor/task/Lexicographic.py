class Lexicographic:
    """A class for comparing tuples lexicographically."""

    def __init__(self, *args):
        """Create a new Lexicographic object."""
        self.attr = tuple(args)

    def __lt__(self, other):
        """Return True if self < other, False otherwise."""
        for a, b in zip(self.attr, other.attr):
            if a < b:
                return True
            elif a > b:
                return False
        return len(self.attr) < len(other.attr)

    def __le__(self, other):
        """Return True if self <= other, False otherwise."""
        return self < other or self == other

    def __eq__(self, other):
        """Return True if self == other, False otherwise."""
        return self.attr == other.attr


if __name__ == '__main__':
    x = Lexicographic(1, 2, 3)
    y = Lexicographic(1, 2, 4)
    z = Lexicographic(1, 2, 3, 4)

    print(x <= y)
    print(x != y)
    print(x > y)
