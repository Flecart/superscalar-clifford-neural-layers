#!/usr/bin/env python3

def test_animal():
    try:
        from animal_module import Animal
    except ImportError:
        print("Please build the extension first using: python setup.py build_ext --inplace")
        return

    # Create a new animal
    dog = Animal("Rex", 5)
    
    # Test age property
    assert dog.age == 5
    dog.age = 6
    assert dog.age == 6
    
    # Test name getter
    assert dog.getName() == "Rex"
    
    # Test makeSound
    assert isinstance(dog.makeSound(), str)
    
    # Test getFriends
    friends = dog.getFriends()
    assert isinstance(friends, list)
    assert len(friends) == 2
    
    # Test getFriends with family
    friends_and_family = dog.getFriends(includeFamily=True)
    assert len(friends_and_family) == 3
    
    print("All tests passed!")

if __name__ == "__main__":
    test_animal() 