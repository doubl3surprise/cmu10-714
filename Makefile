# NOTE: on MacOS you need to add an addition flag: -undefined dynamic_lookup
PYTHON_INCLUDES := $(shell python3-config --includes)
PYBIND11_INCLUDES := $(shell python3 -m pybind11 --includes 2>/dev/null)

ifeq ($(strip $(PYBIND11_INCLUDES)),)
PYBIND11_DIR := $(shell find "$(HOME)" -path '*/pybind11/pybind11.h' -print 2>/dev/null | head -n 1 | sed 's:/pybind11/pybind11.h$$::')
PYBIND11_INCLUDES := $(if $(PYBIND11_DIR),-I$(PYBIND11_DIR))
endif

default:
	c++ -O3 -Wall -shared -std=c++17 -fPIC $(PYTHON_INCLUDES) $(PYBIND11_INCLUDES) src/simple_ml_ext.cpp -o src/simple_ml_ext.so
