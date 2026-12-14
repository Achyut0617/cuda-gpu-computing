CXX = nvcc
CXXFLAGS = -std=c++17

TARGET = signal_processor

SRC = src/main.cu src/signal_processor.cu

all:
	$(CXX) $(CXXFLAGS) $(SRC) -o $(TARGET)

clean:
	rm -f $(TARGET)

run:
	./$(TARGET) data/input data/output 5