# Python C++ Bindings Example

This project demonstrates how to create Python bindings for C++ code using pybind11.

## Prerequisites

- Python 3.6 or higher
- C++ compiler with C++11 support
- pybind11

## Installation

1. First, install pybind11:
```bash
pip install pybind11
```

2. Build the extension:
```bash
python setup.py build_ext --inplace
```

## Usage

Here's a simple example of how to use the Animal class:

```python
from animal_module import Animal

# Create a new animal
dog = Animal("Rex", 5)

# Get the animal's age
print(f"Age: {dog.age}")

# Set a new age
dog.age = 6

# Get the animal's name
print(f"Name: {dog.getName()}")

# Get the animal's sound
print(f"Sound: {dog.makeSound()}")

# Get the animal's friends
friends = dog.getFriends()
print(f"Friends: {friends}")

# Get friends including family
friends_and_family = dog.getFriends(includeFamily=True)
print(f"Friends and family: {friends_and_family}")
```

## Development

The main C++ code is in `src/animal.cpp`. The Python binding code is integrated into the same file using pybind11 macros.

## License

This project is open source and available under the MIT License. 