CXX = g++
CXXFLAGS = -g -Wall -Weffc++ -std=c++11 -Iinclude
OBJS = bin/Main.o bin/MemoryBlock.o bin/Model.o bin/SchedualingPolicy.o bin/request.o bin/GPU.o bin/Server.o

all: bin/server

bin/server: $(OBJS)
	$(CXX) $(CXXFLAGS) -o bin/server $(OBJS)

bin/Main.o: src/Main.cpp include/Server.h
	$(CXX) $(CXXFLAGS) -c src/Main.cpp -o bin/Main.o

bin/MemoryBlock.o: src/MemoryBlock.cpp include/MemoryBlock.h
	$(CXX) $(CXXFLAGS) -c src/MemoryBlock.cpp -o bin/MemoryBlock.o

bin/Model.o: src/Model.cpp include/Model.h include/GPU.h
	$(CXX) $(CXXFLAGS) -c src/Model.cpp -o bin/Model.o

bin/SchedualingPolicy.o: src/SchedualingPolicy.cpp include/SchedulingPolicy.h include/Request.h include/GPU.h include/Model.h
	$(CXX) $(CXXFLAGS) -c src/SchedualingPolicy.cpp -o bin/SchedualingPolicy.o

bin/request.o: src/request.cpp include/Request.h include/GPU.h include/Model.h
	$(CXX) $(CXXFLAGS) -c src/request.cpp -o bin/request.o

bin/GPU.o: src/GPU.cpp include/GPU.h include/MemoryBlock.h include/Request.h
	$(CXX) $(CXXFLAGS) -c src/GPU.cpp -o bin/GPU.o

bin/Server.o: src/Server.cpp include/Server.h include/Request.h include/GPU.h include/Model.h include/SchedulingPolicy.h
	$(CXX) $(CXXFLAGS) -c src/Server.cpp -o bin/Server.o

clean:
	rm -f bin/*.o bin/server
