# Python Built-in Data Structures

## Lists

A list is an ordered, mutable sequence: elements can be added, removed and changed after the list is created. Appending to the end is fast, amortised O(1), while inserting or deleting at the front is O(n) because all other elements have to shift.

## Tuples

Tuples are ordered but immutable: once created, their elements cannot be reassigned. Because they never change, tuples of hashable values can be used as dictionary keys and set members, and they use slightly less memory than lists.

## Dictionaries

A dictionary maps keys to values using a hash table, so lookups, insertions and deletions take O(1) time on average. Since Python 3.7 dictionaries officially preserve insertion order. Keys must be hashable; lists cannot be keys.

## Sets

A set stores unique hashable elements without order. Membership tests with the in operator are O(1) on average, which makes sets the right tool for removing duplicates and for fast lookups in large collections.

## Comprehensions

List, dict and set comprehensions build a collection from an iterable in one expression, for example squares of the even numbers in a range. They are usually faster and clearer than an equivalent loop with append.

## Choosing a structure

Use a list when order matters and the data changes, a tuple for fixed records, a dict for lookups by key and a set for uniqueness. For a first-in, first-out queue use collections.deque, whose appends and pops at both ends are O(1).
