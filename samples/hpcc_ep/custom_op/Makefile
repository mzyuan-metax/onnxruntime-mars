# Build the custom operator sample against a locally built libonnxruntime.
#
# Variables:
#   ORT_SRC   - ONNX Runtime source tree root (contains include/)
#   ORT_BUILD - build directory containing libonnxruntime.so (build/Release)
#
# The sample links the public C/C++ API only; the custom operator kernel runs
# on the CPU execution provider.

CXX ?= g++
ORT_SRC ?= ../../..
ORT_BUILD ?= $(ORT_SRC)/build/Release
INCS = -I$(ORT_SRC)/include -I$(ORT_SRC)/include/onnxruntime/core/session
LIBS = -L$(ORT_BUILD) -lonnxruntime -Wl,-rpath,$(ORT_BUILD) \
       -Wl,-rpath,/opt/hpcc/lib64

custom_op_demo: custom_op_demo.cc
	$(CXX) -std=c++17 -O2 $(INCS) $< -o $@ $(LIBS)

clean:
	rm -f custom_op_demo

.PHONY: clean