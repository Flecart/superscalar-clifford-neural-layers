#include <pybind11/pybind11.h>
#include <pybind11/stl.h>  // For automatic STL type conversions
#include <vector>
#include <string>

namespace py = pybind11;

class Animal {
public:
    Animal(const std::string &name, int age) : name(name), age(age) { }
    
    // Virtual method for inheritance
    virtual std::string makeSound() const { return "..."; }
    
    // Property example
    int getAge() const { return age; }
    void setAge(int age_) { age = age_; }
    
    // Method with default argument
    std::vector<std::string> getFriends(bool includeFamily = false) const {
        std::vector<std::string> friends = {"Friend1", "Friend2"};
        if (includeFamily) {
            friends.push_back("Family1");
        }
        return friends;
    }

    // Getter for name
    const std::string& getName() const { return name; }

private:
    std::string name;
    int age;
};

PYBIND11_MODULE(animal_module, m) {
    m.doc() = "pybind11 animal plugin"; // optional module docstring

    py::class_<Animal>(m, "Animal")
        .def(py::init<const std::string &, int>())
        .def("makeSound", &Animal::makeSound)
        .def_property("age", &Animal::getAge, &Animal::setAge)
        .def("getFriends", &Animal::getFriends, 
             py::arg("includeFamily") = false)
        .def("getName", &Animal::getName)
        .def("__repr__",
            [](const Animal &a) {
                return "Animal(name='" + a.getName() + "', age=" + std::to_string(a.getAge()) + ")";
            }
        );
} 